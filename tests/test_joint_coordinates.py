"""Full joint coordinate actions reuse only live, exact witness values."""

from __future__ import annotations

import sys
from itertools import product
from types import FrameType
from typing import Any, Never
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.data.sample_fe_state import FESample
from powermean.fe import certificate_basis as basis_module
from powermean.fe import certificate_coordinates
from powermean.fe.certificate_basis import (
    CertificateBasis,
    _prepare_fit_basis,
    _witness_proof,
    certificate_basis,
)
from powermean.fe.certificate_coordinates import _operational_context, coordinates
from powermean.fe.certificate_witness import (
    FactoredRows,
    PackedHeads,
    Witness,
    WitnessBlock,
    WitnessContext,
)
from powermean.fe.groups import encode_blocks
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray
from powermean.solve import joint_coordinates
from powermean.solve.joint_coordinates import CoordinateMap, _WitnessMemo
from powermean.solve.joint_weighted_metric import GroupedJointAction


@pytest.fixture(autouse=True)
def scalar_coordinate_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep this file's literal memo/order checks on the required scalar route.

    The shared factored route is independently checked against dense incidence
    actions in test_shared_factored_coordinates; R36 permits its new grouping.
    The original 2**54 cancellation and exact-bit assertions below stay intact.
    """
    monkeypatch.setattr(joint_coordinates, "_factored_original", lambda: False)


def _owner(labels: IndexArray) -> FESample:
    owner = object.__new__(FESample)
    object.__setattr__(owner, "grouping", encode_blocks(tuple(labels.T)))
    return owner


def _dependent_owner() -> FESample:
    # A crosses both B-C subgraphs. The combined connected design has one
    # additional dependent column, beyond the two omitted reference levels.
    labels = np.array(
        [
            cell
            for cell in product(range(3), range(4), range(4))
            if cell[1] // 2 == cell[2] // 2
        ]
    )
    return _owner(labels)


def _connectivity_owner() -> FESample:
    labels = np.array(
        [(a, b) for a, b in product(range(4), repeat=2) if a // 2 == b // 2]
    )
    return _owner(labels)


@pytest.fixture
def live_basis() -> tuple[FESample, CertificateBasis]:
    owner = _dependent_owner()
    # Only grouping is read by this genuine exact producer. Keep the owner
    # alive for its existing weak-scoped construction and header validation.
    basis = _prepare_fit_basis(owner)
    assert _operational_context(basis) is not None
    return owner, basis


@pytest.fixture(params=["connectivity", "packed"])
def witness_basis(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> tuple[FESample, CertificateBasis]:
    if request.param == "connectivity":
        owner = _connectivity_owner()
        basis = _prepare_fit_basis(
            owner, basis_backend="python", _retain_connectivity=True
        )
        assert basis.route == "connectivity"
    else:
        owner = _dependent_owner()
        full = np.full
        operational = basis_module._operational_echelon.__code__

        def unavailable(*args: Any, **kwargs: Any) -> Any:
            if sys._getframe(1).f_code is operational:
                raise MemoryError("optional operational layout allocation")
            return full(*args, **kwargs)

        # Exercise a real alternate storage construction without changing the
        # issuer, exact reducers, or live witness callbacks.
        with monkeypatch.context() as patch:
            patch.setattr(np, "full", unavailable)
            basis = _prepare_fit_basis(
                owner, basis_backend="python", _retain_connectivity=True
            )
        assert basis.route == "elimination"
    assert _operational_context(basis) is None
    proof = _witness_proof(basis)
    assert proof is not None
    context = proof.blocks[0].context
    assert type(context) is WitnessContext
    if request.param == "packed":
        assert type(context.factors) is FactoredRows
        assert type(context.factors.heads) is PackedHeads
    else:
        assert context.factors is None
    return owner, basis


def _effects(basis: CertificateBasis) -> tuple[FloatArray, ...]:
    return tuple(np.arange(1.0, places.size + 1) for places in basis.positions)


def _same_bits(actual: FloatArray, expected: FloatArray) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _unexpected(*_args: object, **_kwargs: object) -> Never:
    raise AssertionError("the cached coordinate route should be declined")


def test_joint_coordinate_map_builds_a_dependent_witness_once(
    live_basis: tuple[FESample, CertificateBasis],
) -> None:
    _, basis = live_basis
    first = _effects(basis)
    cancelling = tuple(
        np.resize(np.array([2.0**54, -(2.0**54), -0.0, 1.0]), values.shape)
        for values in first
    )
    zeros = tuple(np.copysign(np.zeros_like(values), -1.0) for values in first)
    designs = (first, cancelling, zeros)
    expected = [coordinates(basis, values) for values in designs]
    omitted = [
        int(column)
        for columns, positions in zip(basis.columns, basis.positions, strict=True)
        for column in columns[(positions < 0) & (columns >= 0)]
    ]
    assert len(omitted) == 1
    witness_calls = Mock()
    producer_code = FactoredRows.dependent.__code__

    def observe(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is producer_code:
            witness_calls(frame.f_locals["column"])

    mapping = CoordinateMap(basis)
    previous = sys.getprofile()
    try:
        # Watch the real exact producer without altering any issuer guard.
        sys.setprofile(observe)
        actual = [mapping(basis, values) for values in designs]
    finally:
        sys.setprofile(previous)

    witness_calls.assert_called_once_with(omitted[0])
    for found, wanted in zip(actual, expected, strict=True):
        _same_bits(found, wanted)
    assert mapping._memo is not None
    assert len(mapping._memo._references) == 2


def test_joint_coordinate_map_builds_issued_context_witnesses_once(
    witness_basis: tuple[FESample, CertificateBasis],
) -> None:
    _, basis = witness_basis
    mapping = CoordinateMap(basis)
    first = _effects(basis)
    second = tuple(value * -2 for value in first)
    cancelling = tuple(
        np.resize(np.array([2.0**54, -(2.0**54), -0.0, 1.0]), value.shape)
        for value in first
    )
    designs = (first, second, cancelling)
    expected = [coordinates(basis, values) for values in designs]
    calls = Mock()
    reference = WitnessContext.references.__code__
    dependent = FactoredRows.dependent.__code__
    opening = certificate_coordinates._opening_context.__code__

    def observe(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code in (reference, dependent, opening):
            calls(frame.f_code)

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        actual = [mapping(basis, values) for values in designs]
    finally:
        sys.setprofile(previous)

    watched = [call.args[0] for call in calls.call_args_list]
    assert watched.count(reference) == sum(
        np.any(column < 0) for column in basis.columns
    )
    assert watched.count(dependent) == (1 if basis.route == "elimination" else 0)
    assert watched.count(opening) == (1 if basis.route == "elimination" else 0)
    assert mapping._memo is not None
    assert mapping._memo.proof is _witness_proof(basis)
    for found, wanted in zip(actual, expected, strict=True):
        _same_bits(found, wanted)


def test_default_positive_gamma_fit_reuses_its_issued_connectivity_witness() -> None:
    rng = np.random.default_rng(714)
    group = np.repeat(np.arange(8), 6)
    period = np.tile(np.arange(6), 8)
    x = rng.normal(size=group.size) + 0.5 * (period == 0)
    z = rng.normal(size=group.size)
    eta = 0.35 * x - 0.2 * z + 0.08 * group - 0.12 * period
    y = np.exp(eta + 0.25 * rng.normal(size=group.size))
    panel = pd.DataFrame({"y": y, "x": x, "z": z, "g": group, "t": period})

    row_action = GroupedJointAction._native_row.__code__
    memo_read = CoordinateMap._context_memo.__code__
    reference = WitnessContext.references.__code__
    rows_using_memo: list[tuple[CertificateBasis, object]] = []
    reference_calls: list[_WitnessMemo] = []
    in_row_action = False

    def observe(frame: FrameType, event: str, value: object) -> None:
        nonlocal in_row_action
        if frame.f_code is row_action and event in ("call", "return"):
            in_row_action = event == "call"
        elif in_row_action and frame.f_code is memo_read and event == "return":
            rows_using_memo.append((frame.f_locals["basis"], value))
        elif frame.f_code is reference and event == "call":
            owner = frame.f_locals["self"]
            if isinstance(owner, _WitnessMemo):
                reference_calls.append(owner)

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        fit = pm.fit("y ~ x + z | g + t", panel, omega=1.0, tau=2.0)
    finally:
        sys.setprofile(previous)

    assert fit.success, fit.provenance.status
    assert fit.certificate is None
    np.testing.assert_array_equal(fit.sample.positions, np.arange(group.size))
    assert len(rows_using_memo) >= 2
    basis, memo = rows_using_memo[0]
    assert basis.route == "connectivity"
    assert isinstance(memo, _WitnessMemo)
    assert memo.proof is _witness_proof(basis)
    assert all(
        current_basis is basis and current_memo is memo
        for current_basis, current_memo in rows_using_memo
    )
    assert reference_calls == [memo]


def test_joint_coordinate_map_requires_current_issued_context(
    witness_basis: tuple[FESample, CertificateBasis], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, basis = witness_basis
    effects = _effects(basis)
    expected = coordinates(basis, effects)
    mapping = CoordinateMap(basis)
    _same_bits(mapping(basis, effects), expected)
    assert mapping._memo is not None
    first, *later = basis.positions
    monkeypatch.setattr(joint_coordinates, "_ordered_coordinates", _unexpected)
    with monkeypatch.context() as changed:
        changed.setitem(vars(basis), "positions", (first.view(), *later))
        _same_bits(mapping(basis, effects), expected)
    with monkeypatch.context() as changed:
        changed.delitem(vars(basis), basis_module._GENERATED_RETAINED)
        _same_bits(mapping(basis, effects), expected)
    witness = WitnessBlock.witness
    calls = Mock()

    def observed(block: WitnessBlock, level: int) -> Witness:
        calls(block.block, level)
        return witness(block, level)

    with monkeypatch.context() as changed:
        changed.setattr(WitnessBlock, "witness", observed)
        _same_bits(mapping(basis, effects), expected)
    assert calls.call_count > 0


def test_joint_coordinate_map_uses_original_action_on_foreign_basis(
    live_basis: tuple[FESample, CertificateBasis], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, basis = live_basis
    foreign = certificate_basis(basis.grouping)
    effects = _effects(foreign)
    expected = coordinates(foreign, effects)
    mapping = CoordinateMap(basis)
    assert _operational_context(foreign) is None
    monkeypatch.setattr(joint_coordinates, "_ordered_coordinates", _unexpected)

    _same_bits(mapping(foreign, effects), expected)
    _same_bits(CoordinateMap(foreign)(foreign, effects), expected)


def test_joint_coordinate_map_checks_current_headers_after_caching(
    live_basis: tuple[FESample, CertificateBasis], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, basis = live_basis
    effects = _effects(basis)
    expected = coordinates(basis, effects)
    mapping = CoordinateMap(basis)
    _same_bits(mapping(basis, effects), expected)
    assert mapping._memo is not None
    first, *later = basis.positions
    monkeypatch.setitem(vars(basis), "positions", (first.view(), *later))
    monkeypatch.setattr(joint_coordinates, "_ordered_coordinates", _unexpected)

    _same_bits(mapping(basis, effects), expected)


def test_joint_coordinate_map_checks_live_witness_methods_after_caching(
    live_basis: tuple[FESample, CertificateBasis], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, basis = live_basis
    effects = _effects(basis)
    expected = coordinates(basis, effects)
    mapping = CoordinateMap(basis)
    _same_bits(mapping(basis, effects), expected)
    assert mapping._memo is not None
    producer = FactoredRows.dependent

    def replacement(self: FactoredRows, column: int, minimum: int = 0) -> Witness:
        return producer(self, column, minimum)

    monkeypatch.setattr(FactoredRows, "dependent", replacement)
    monkeypatch.setattr(joint_coordinates, "_ordered_coordinates", _unexpected)

    _same_bits(mapping(basis, effects), expected)


@pytest.mark.parametrize("changed", ["_WitnessMemo", "_ordered_coordinates"])
def test_joint_coordinate_map_releases_optional_storage_on_allocation_failure(
    live_basis: tuple[FESample, CertificateBasis],
    monkeypatch: pytest.MonkeyPatch,
    changed: str,
) -> None:
    _, basis = live_basis
    effects = _effects(basis)
    expected = coordinates(basis, effects)
    mapping = CoordinateMap(basis)
    unavailable = Mock(side_effect=MemoryError("optional witness allocation"))
    with monkeypatch.context() as edited:
        edited.setattr(joint_coordinates, changed, unavailable)
        _same_bits(mapping(basis, effects), expected)
    unavailable.assert_called_once()
    assert mapping._memo is None
    _same_bits(mapping(basis, effects), expected)
    assert mapping._memo is not None


def test_joint_coordinate_map_still_checks_fresh_effect_shapes_and_values(
    live_basis: tuple[FESample, CertificateBasis],
) -> None:
    _, basis = live_basis
    effects = _effects(basis)
    mapping = CoordinateMap(basis)
    _same_bits(mapping(basis, effects), coordinates(basis, effects))
    first, *later = effects
    with pytest.raises(ValueError, match="another grouping"):
        mapping(basis, (first[:-1], *later))
    with pytest.raises(FloatingPointError, match="representable"):
        mapping(basis, (np.full_like(first, np.nan), *later))
