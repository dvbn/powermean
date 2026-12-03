"""The compiled public opening reuses its authenticated final FE grouping."""

import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from importlib.util import find_spec
from types import FrameType
from typing import cast

import numpy as np
import pytest

import powermean as pm
from powermean.fe import certificate_basis as cb
from powermean.fe import certificate_coordinates as cc
from powermean.fe import retained_live
from powermean.fe.groups import Grouping
from powermean.fe.profile import ProfileState
from powermean.interface.fe_dispatch import _owned_convention_count
from powermean.interface.numeric_execution import (
    NumericExecution,
    bind_numeric_execution,
)
from powermean.model.variance import FloatArray
from powermean.results.fe_sample import FESampleView
from powermean.solve.reduced_nonlinear import ConditionalSpace
from powermean.solve.reduced_nonlinear_loss import ReducedEvaluator
from powermean.testing import threeway_data


@dataclass
class _OpeningTrace:
    bindings: list[tuple[NumericExecution, bool]] = field(default_factory=list)
    probe: tuple[ConditionalSpace, FloatArray, ProfileState, FloatArray] | None = None
    count_results: list[object] = field(default_factory=list)
    natural_openings: int = 0
    probe_direct_returns: int = 0
    probe_outward_audits: int = 0


@contextmanager
def _trace_opening() -> Iterator[_OpeningTrace]:
    trace = _OpeningTrace()
    probing = False
    opening = ConditionalSpace.coordinates.__code__
    started = ReducedEvaluator.started.__code__
    direct = cc._direct_retained_coordinates.__code__
    deferred = cb._deferred_rows.__code__
    audit = cb._audit_echelon.__code__
    binding = bind_numeric_execution.__code__
    count = _owned_convention_count.__code__

    def observe(frame: FrameType, event: str, value: object) -> None:
        nonlocal probing
        code = frame.f_code
        if probing:
            if code in (deferred, audit) and event == "call":
                trace.probe_outward_audits += 1
            elif code is direct and event == "return" and type(value) is np.ndarray:
                trace.probe_direct_returns += 1
        elif code is opening and event == "call":
            trace.natural_openings += 1
        elif (
            code is binding
            and event == "return"
            and isinstance(value, NumericExecution)
        ):
            trace.bindings.append((value, value._sample is not None))
        elif code is count and event == "return":
            trace.count_results.append(value)
        elif code is started and event == "return" and value is not None:
            if trace.probe is not None:
                return
            evaluator = cast("ReducedEvaluator", frame.f_locals["self"])
            space, point = evaluator.space, evaluator._opened()
            read = retained_live._direct_retained_action
            assert read(space.basis, space.problem) is not None
            assert read(space.basis, copy(space.problem)) is None
            # Probe the real opening while its rebound owner is live. Attempt zero
            # already has coordinates. Count any natural retry transfer separately.
            probing = True
            try:
                packed = sys.call_tracing(space.coordinates, (point.theta, point.state))
            finally:
                probing = False
            trace.probe = space, point.theta, point.state, packed

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        yield trace
    finally:
        sys.setprofile(previous)


@pytest.mark.skipif(
    find_spec(cb.NATIVE_ECHELON_MODULE_NAME) is None,
    reason="requires compiled basis",
)
def test_implicit_intercept_rich_admission_reuses_live_opening() -> None:
    data = threeway_data("wz2", countries=12, years=4)
    formula = "y ~ x | exporter^year + importer^year + pair"
    with (
        warnings.catch_warnings(record=True) as compiled_warnings,
        _trace_opening() as trace,
    ):
        warnings.simplefilter("always")
        compiled = pm.fit(
            formula,
            data.frame,
            omega=1.0,
            tau=1.0,
            bread="expected",
            vcov="robust",
            ssc="stata",
            solver_options={"absorbed_options": {"basis_backend": "cpp"}},
        )

    assert compiled.success
    assert compiled.certificate is None
    assert compiled.provenance.status == "converged"
    assert len(trace.bindings) == 1
    execution, had_sample = trace.bindings[0]
    assert had_sample
    assert execution._sample is None
    assert trace.count_results
    assert all(found is None for found in trace.count_results)
    assert trace.probe is not None
    assert trace.probe_direct_returns == 1
    assert trace.probe_outward_audits == 0
    sample = compiled.sample
    assert isinstance(sample, FESampleView)
    assert "Intercept" in sample.dropped_collinear
    np.testing.assert_array_equal(sample.positions, np.arange(len(data.frame)))

    space, theta, state, packed = trace.probe
    assert vars(space.basis)["_basis_backend"][0] == "cpp"
    assert retained_live._direct_retained_action(space.basis, space.problem) is None
    grouping = space.problem.grouping
    independent = Grouping(grouping.blocks, grouping.positions)
    np.testing.assert_array_equal(independent.positions, grouping.positions)
    assert retained_live._same_group_storage(grouping, execution.numeric._grouping)
    assert not retained_live._same_group_storage(grouping, independent)
    full = cc.coordinates(space.basis, state.coefficients)
    np.testing.assert_array_equal(
        packed, np.concatenate((theta, full))[space.remaining]
    )

    with warnings.catch_warnings(record=True) as reference_warnings:
        warnings.simplefilter("always")
        reference = pm.fit(
            formula,
            data.frame,
            omega=1.0,
            tau=1.0,
            bread="expected",
            vcov="robust",
            ssc="stata",
            solver_options={"absorbed_options": {"basis_backend": "python"}},
        )

    assert reference.success
    assert reference.certificate is None
    assert reference.provenance.status == compiled.provenance.status
    assert sample.fingerprint == reference.sample.fingerprint
    assert [(item.category, str(item.message)) for item in compiled_warnings] == [
        (item.category, str(item.message)) for item in reference_warnings
    ]
    for quantity in ("coef", "vcov", "se"):
        np.testing.assert_allclose(
            getattr(compiled, quantity)(),
            getattr(reference, quantity)(),
            rtol=0,
            atol=1e-7,
        )
    for kind in ("power_mean", "residual"):
        np.testing.assert_allclose(
            compiled.predict(type=kind),
            reference.predict(type=kind),
            rtol=1e-5,
            atol=1e-5,
        )
    actual_effects, expected_effects = compiled.fixef(), reference.fixef()
    assert actual_effects.keys() == expected_effects.keys()
    for name, expected in expected_effects.items():
        np.testing.assert_array_equal(actual_effects[name].index, expected.index)
        np.testing.assert_allclose(actual_effects[name], expected, rtol=1e-7, atol=1e-7)
