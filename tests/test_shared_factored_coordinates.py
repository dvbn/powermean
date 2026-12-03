"""Shared full-coordinate actions use issued facts without expanding witnesses."""

from __future__ import annotations

import gc
import sys
from contextlib import nullcontext
from itertools import product
from types import FrameType
from typing import Any, NamedTuple
from unittest.mock import Mock
from weakref import ref

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.data.numeric_fit import NumericFit, NumericParts
from powermean.data.sample_fe_state import FESample
from powermean.errors import CoverageWarning
from powermean.fe import cancelled_joint_basis as quotient_module
from powermean.fe import certificate_basis as basis_module
from powermean.fe import certificate_coordinates as scalar
from powermean.fe.admission_incidence import quotient_rank
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancel import cancel_structure
from powermean.fe.certificate_basis import CertificateBasis
from powermean.fe.certificate_witness import FactoredRows, PackedHeads
from powermean.fe.groups import encode_blocks
from powermean.model.variance import FloatArray
from powermean.solve import joint_coordinates as shared
from powermean.solve.joint_coordinates import CoordinateMap


class _Live(NamedTuple):
    owner: object
    basis: CertificateBasis


def _quotient() -> _Live:
    pair = np.repeat(np.arange(7), 4)
    a = np.tile([0, 1, 0, 1], 7)
    b = np.tile([0, 0, 1, 1], 7)
    source = encode_blocks((pair, a, b))
    numeric = NumericFit.from_owned_parts(
        NumericParts(
            response=np.ones(pair.size),
            design=np.empty((pair.size, 0)),
            offset=np.zeros(pair.size),
            weights=np.ones(pair.size),
            positions=source.positions,
            active=np.empty(0, dtype=np.intp),
            scale=np.empty(0),
            grouping=source,
            columns=(),
            omega=1.0,
            frequency=False,
        )
    )
    structure = cancel_structure(pair, (a, b))
    basis = quotient_module._basis_from_cancelled_quotient(
        numeric._grouping,
        structure,
        quotient_rank(structure, WorkLog()),
        _owner=numeric,
    )
    assert basis is not None
    assert quotient_module._coordinate_action(basis) is not None
    assert not any(reference.size for reference in basis.references)
    return _Live(numeric, basis)


def _live(kind: str, monkeypatch: pytest.MonkeyPatch) -> _Live:
    if kind == "quotient":
        return _quotient()
    labels = np.asarray(
        [
            (a + 3 * component, b + 4 * component, c + 4 * component)
            for component in range(2)
            for a, b, c in product(range(3), range(4), range(4))
            if b // 2 == c // 2
        ],
        dtype=np.intp,
    )
    owner = object.__new__(FESample)
    object.__setattr__(owner, "grouping", encode_blocks(tuple(labels.T)))
    if kind == "heads":
        return _Live(
            owner, basis_module._prepare_fit_basis(owner, basis_backend="python")
        )
    # The established packed fallback topology is produced by the original
    # builder after optional operational storage fails, then used unmodified.
    operational = basis_module._operational_echelon.__code__
    full = np.full

    def unavailable(*args: Any, **kwargs: Any) -> Any:
        if sys._getframe(1).f_code is operational:
            raise MemoryError("optional operational storage")
        return full(*args, **kwargs)

    with monkeypatch.context() as changed:
        changed.setattr(np, "full", unavailable)
        basis = basis_module._prepare_fit_basis(
            owner, basis_backend="python", _retain_connectivity=True
        )
    proof = basis_module._witness_proof(basis)
    assert proof is not None
    context = proof.blocks[0].context
    assert context is not None
    assert context.factors is not None
    assert type(context.factors.heads) is PackedHeads
    return _Live(owner, basis)


def _effects(basis: CertificateBasis, shift: float) -> tuple[FloatArray, ...]:
    return tuple(
        np.asarray(
            ((-1.0) ** slot) * (np.arange(block.n_levels) + 1.0) / 8.0 + shift,
            dtype=np.float64,
        )
        for slot, block in enumerate(basis.grouping.blocks)
    )


def _dense_oracle(
    basis: CertificateBasis, effects: tuple[FloatArray, ...], found: FloatArray
) -> None:
    blocks = [
        (block.codes[:, None] == np.arange(block.n_levels)).astype(float)
        for block in basis.grouping.blocks
    ]
    original = sum(
        matrix @ effect for matrix, effect in zip(blocks, effects, strict=True)
    )
    kept = np.empty((basis.grouping.n_rows, basis.n_kept))
    for matrix, positions in zip(blocks, basis.positions, strict=True):
        chosen = positions >= 0
        kept[:, positions[chosen]] = matrix[:, chosen]
    expected = np.linalg.lstsq(kept, original, rcond=None)[0]
    np.testing.assert_allclose(found, expected, rtol=1e-11, atol=1e-10)
    np.testing.assert_allclose(kept @ found, original, rtol=0, atol=1e-10)


@pytest.mark.parametrize("kind", ["heads", "packed", "quotient"])
def test_both_full_actions_share_one_plan_and_never_demand_column_witnesses(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = _live(kind, monkeypatch)
    basis = live.basis
    mapping = CoordinateMap(basis)
    inputs = [_effects(basis, shift) for shift in (0.0, 0.125, -0.3)]
    expected = [scalar.coordinates(basis, effects) for effects in inputs]
    forbidden = {
        FactoredRows.dependent.__code__,
        PackedHeads.head.__code__,
        shared._WitnessMemo.dependent.__code__,
        shared._WitnessMemo.references.__code__,
        basis_module._retained_rows.__code__,
    }
    plan_code = shared._factored_plan.__code__
    plans: list[object] = []

    def observe(frame: FrameType, event: str, value: object) -> None:
        if event == "call" and frame.f_code in forbidden:
            pytest.fail("the issued full action expanded a column witness")
        if event == "return" and frame.f_code is plan_code:
            plans.append(value)

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        actual = [
            mapping(basis, inputs[0]),
            mapping.native_offer(basis, inputs[1]),
            mapping(basis, inputs[2]),
        ]
    finally:
        sys.setprofile(previous)
    assert len(plans) == 1
    assert mapping._native_plan is not None
    assert mapping._memo is None
    assert (mapping._native_plan.packed is not None) is (kind != "heads")
    if kind == "quotient":
        assert mapping._native_plan.normalization is None
    for effects, found, old in zip(inputs, actual, expected, strict=True):
        assert found is not None
        np.testing.assert_allclose(found, old, rtol=1e-11, atol=1e-10)
        _dense_oracle(basis, effects, found)


@pytest.mark.parametrize("action", ["required", "native"])
@pytest.mark.parametrize("failure", [MemoryError, FloatingPointError])
def test_numeric_decline_replays_only_required_scalar_action_and_recovers(
    action: str, failure: type[Exception]
) -> None:
    live = _quotient()
    basis, effects = live.basis, _effects(live.basis, 0.2)
    mapping = CoordinateMap(basis)
    expected = scalar.coordinates(basis, effects)
    action_code = shared._factored_coordinates.__code__
    entered: list[bool] = []

    def unavailable(frame: FrameType, event: str, _value: object) -> None:
        if event == "call" and frame.f_code is action_code:
            entered.append(True)
            raise failure("controlled optional action failure")

    previous = sys.getprofile()
    try:
        sys.setprofile(unavailable)
        found = (
            mapping(basis, effects)
            if action == "required"
            else mapping.native_offer(basis, effects)
        )
    finally:
        sys.setprofile(previous)
    assert entered == [True]
    if action == "required":
        np.testing.assert_array_equal(found, expected)
    else:
        assert found is None
    next_values = _effects(basis, -0.1)
    _dense_oracle(basis, next_values, mapping(basis, next_values))


def test_quotient_capability_rejects_foreign_copy_changed_headers_and_dead_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = _quotient()
    basis = live.basis
    foreign = object.__new__(CertificateBasis)
    vars(foreign).update(vars(basis))
    assert quotient_module._coordinate_action(foreign) is None
    first, *later = basis.positions
    with monkeypatch.context() as changed:
        changed.setitem(vars(basis), "positions", (first.view(), *later))
        assert quotient_module._coordinate_action(basis) is None
    assert quotient_module._coordinate_action(basis) is not None
    owner = ref(live.owner)
    del live
    gc.collect()
    assert owner() is None
    assert quotient_module._coordinate_action(basis) is None


@pytest.mark.parametrize("changed", ["_proof_bytes", "headers"])
def test_rebound_producer_never_issues_capability_even_after_hook_restored(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    live = _quotient()
    numeric = live.owner
    assert type(numeric) is NumericFit
    grouping = numeric._grouping
    pair, a, b = (block.codes for block in grouping.blocks)
    structure = cancel_structure(pair, (a, b))
    quotient = quotient_rank(structure, WorkLog())
    with monkeypatch.context() as patch:
        if changed == "headers":
            patch.setattr(
                basis_module,
                "_retained_headers",
                Mock(wraps=basis_module._retained_headers),
            )
        else:
            patch.setattr(
                quotient_module, changed, Mock(wraps=getattr(quotient_module, changed))
            )
        altered = quotient_module._basis_from_cancelled_quotient(
            grouping, structure, quotient, _owner=numeric
        )
    assert altered is not None
    assert quotient_module._coordinate_action(altered) is None
    effects = _effects(altered, 0.1)
    np.testing.assert_array_equal(
        CoordinateMap(altered)(altered, effects), scalar.coordinates(altered, effects)
    )


@pytest.mark.parametrize("cancel", [None, "pair"])
def test_public_gravity_routes_take_shared_factored_actions_without_witness_walks(
    cancel: str | None,
) -> None:
    rng = np.random.default_rng(13)
    labels = np.asarray(
        [(o, d, t) for o, d, t in product(range(8), range(8), range(4)) if o != d]
    )
    o, d, t = labels.T
    pair = o * 100 + d
    x1, x2 = rng.normal(size=(2, o.size))
    eta = 0.3 * x1 - 0.12 * x2 + 0.25 * np.sin(pair) + 0.1 * t
    y = np.exp(eta) * rng.gamma(2.0, 0.5, o.size)
    frame = pd.DataFrame(
        {"y": y, "x1": x1, "x2": x2, "pair": pair, "ot": o * 4 + t, "dt": d * 4 + t}
    )
    action_code = shared._factored_coordinates.__code__
    forbidden = {FactoredRows.dependent.__code__, PackedHeads.head.__code__}
    taken: list[shared._NativePlan] = []

    def observe(active: FrameType, event: str, value: object) -> None:
        if (
            event == "return"
            and active.f_code is action_code
            and type(value) is np.ndarray
        ):
            taken.append(active.f_locals["plan"])
        elif event == "call" and active.f_code in forbidden:
            caller = active.f_back
            while caller is not None:
                if caller.f_code is action_code:
                    pytest.fail("the actual public factored action expanded witnesses")
                caller = caller.f_back

    previous = sys.getprofile()
    expected_warning = (
        pytest.warns(CoverageWarning, match=r"^The HC0 covariance of this fit")
        if cancel is not None
        else nullcontext()
    )
    try:
        sys.setprofile(observe)
        with expected_warning as caught:
            fitted = pm.fit(
                "y ~ x1 + x2 | pair + ot + dt",
                frame,
                omega=1.0,
                tau=1.5 if cancel is None else 1.0,
                cancel=cancel,
                vcov="HC0",
                ssc="none",
            )
    finally:
        sys.setprofile(previous)
    assert fitted.success
    assert fitted.certificate is None
    np.testing.assert_array_equal(fitted.sample.positions, np.arange(o.size))
    if cancel is not None:
        assert caught is not None
        assert len(caught) == 1
        warning = caught[0].message
        assert isinstance(warning, CoverageWarning)
        assert warning.identifier == "coverage.robust_short_groups"
        assert warning.fields == {"method": "HC0", "block": "pair", "size": 4.0}
        taken = [
            plan
            for plan in taken
            if plan.packed is not None and plan.normalization is None
        ]
    assert len(taken) >= 2
    assert any(plan is taken[0] for plan in taken[1:])
