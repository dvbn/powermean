"""R41: ordinary root starts converge natively; only target points certify."""

import sys
from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.reductions import immutable_array
from powermean.interface import dispatch
from powermean.results import handoff as handoff_module
from powermean.solve import certificate, joint_root
from powermean.solve.newton_trace import NewtonCandidate
from powermean.solve.status import compose_status


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("omega", [0.5, 1.0])
@pytest.mark.parametrize("tau", [0.85, 2.1])
@pytest.mark.parametrize("gradient_tol", [1e-10, 1e-4, 1e-12])
def test_ordinary_start_uses_native_convergence_without_a_certificate(
    positive, omega, tau, gradient_tol, monkeypatch
):
    starts = []
    original = joint_root._initializer

    def capture(*args, **kwargs):
        start = original(*args, **kwargs)
        starts.append(start)
        return start

    monkeypatch.setattr(joint_root, "_initializer", capture)
    certified = []
    monitor, tool = sys.monitoring, sys.monitoring.PROFILER_ID
    monitor.use_tool_id(tool, "ordinary-root-start")

    def returned(_code, _offset, found):
        certified.append(found.require_positive_definite)

    monitor.register_callback(tool, monitor.events.PY_RETURN, returned)
    monitor.set_local_events(
        tool, certificate.certify.__code__, monitor.events.PY_RETURN
    )
    try:
        result = pm.fit(
            "y ~ x1 + x2 + d",
            positive,
            omega=omega,
            tau=tau,
            certification="full", cluster="firm",
            ssc="none",
            solver_options={"gradient_tol": gradient_tol},
        )
    finally:
        monitor.set_local_events(tool, certificate.certify.__code__, 0)
        monitor.free_tool_id(tool)
    assert result.provenance.certified
    (start,) = starts
    assert start.converged
    assert not start.certified
    assert start.certificate is None
    assert start.status == "converged"
    assert start.newton.options.retry == 0
    assert start.newton.options.gradient_tol == min(1e-10, gradient_tol)
    assert start.newton.assessments == 0
    assert start.newton.initial_assessment is None
    assert start.newton.native_opening
    assert np.array_equal(start.point, start.newton.coefficients)
    assert certified
    # Convex-start certificates require PD; target roots waive that gate.
    assert not any(certified)
    assert result.provenance.to_dict()["trace"]["initializer"]["converged"]


def test_an_already_converged_opening_needs_no_line_search(monkeypatch):
    seen = []
    original = joint_root._initializer

    def capture(*args, **kwargs):
        start = original(*args, **kwargs)
        seen.append(start)
        return start

    monkeypatch.setattr(joint_root, "_initializer", capture)
    data = pd.DataFrame({"y": np.array([1.0, 2.0, 7.0]) * 1e12})
    result = pm.fit("y ~ 1", data, omega=1, tau=2.1, vcov="robust", ssc="none")
    assert result.success
    (start,) = seen
    assert start.converged
    assert start.newton.native_opening
    assert start.newton.iterations == 0
    (attempt,) = start.newton.attempts
    assert attempt.reason == "native_stop"
    assert attempt.line_searches == 0


@pytest.mark.parametrize("limit", [{"max_iter": 1}, {"max_evaluations": 2}])
def test_stopped_ordinary_start_opens_no_root_stage(positive, limit):
    result = pm.fit(
        "y ~ x1 + x2 + d",
        positive,
        omega=1,
        tau=2.1,
        solver_options=limit,
        on_failure="return",
    )
    trace = result.provenance.to_dict()["trace"]
    assert result.provenance.status == "iteration_limit"
    assert not trace["initializer"]["converged"]
    assert trace["initializer"]["certificate"] is None
    assert not trace["stages"]
    with pytest.raises(pm.ConvergenceError):
        result.predict()


def test_foreign_ordinary_initializer_binds_the_native_point_under_gram(
    positive, monkeypatch
):
    seen = []
    original = dispatch.bind

    def capture(record):
        seen.append(record)
        return original(record)

    monkeypatch.setattr(dispatch, "bind", capture)
    result = pm.fit(
        "y ~ x1 + x2 + d",
        positive,
        omega=1,
        tau=2.1,
        certification="full", solver_options={"merit_metric": "gram"},
    )
    assert result.provenance.certified
    (record,) = seen
    root = record.conclusion.candidate
    start = root.initializer
    newton = start.newton
    moved = immutable_array(start.point + 0.5)
    attempts = list(newton.attempts)
    attempts[newton.retained] = replace(
        attempts[newton.retained],
        state=replace(newton.state, coefficients=moved),
    )
    initializer = replace(
        start,
        newton=replace(newton, attempts=tuple(attempts)),
        _point=FloatStorage.store(moved),
    )
    stages = list(root.stages)
    first = list(stages[0].attempts)
    first[0] = replace(first[0], _opening=FloatStorage.store(moved))
    stages[0] = replace(stages[0], attempts=tuple(first))
    changed = replace(root, initializer=initializer, stages=tuple(stages))
    damaged = replace(record, conclusion=replace(record.conclusion, candidate=changed))
    with pytest.raises(ValueError, match="native gradient"):
        handoff_module.bind(damaged)

    # The native record cannot simply flip its convergence flag or controls.
    for initializer in (
        replace(start, converged=False),
        replace(
            start, newton=replace(newton, options=replace(newton.options, retry=1))
        ),
    ):
        changed = replace(root, initializer=initializer)
        with pytest.raises(ValueError, match="initializer"):
            handoff_module.bind(
                replace(
                    record, conclusion=replace(record.conclusion, candidate=changed)
                )
            )


def _captured_handoff(data, monkeypatch, *, tau, retry=0, formula="y ~ x1 + x2 + d"):
    seen = []
    original = dispatch.bind

    def capture(record):
        seen.append(record)
        return original(record)

    with monkeypatch.context() as patch:
        patch.setattr(dispatch, "bind", capture)
        fit = pm.fit(formula, data, omega=1, tau=tau, certification="full", solver_options={"retry": retry})
    assert fit.provenance.certified
    (record,) = seen
    return record


@pytest.mark.parametrize("retry", [0, 1])
def test_top_level_convex_admission_rejects_the_initializer_purpose(
    positive, monkeypatch, retry
):
    record = _captured_handoff(positive, monkeypatch, tau=2.0, retry=retry)
    candidate = replace(
        record.conclusion.candidate,
        native_opening=True,
        assessments=0,
        initial_assessment=None,
    )
    damaged = replace(
        record, conclusion=replace(record.conclusion, candidate=candidate)
    )
    with pytest.raises(ValueError, match="purpose"):
        handoff_module.bind(damaged)


def test_top_level_convex_admission_rejects_a_real_root_initializer(monkeypatch):
    data = pd.DataFrame({"y": np.array([1.0, 2.0, 7.0]) * 1e12})
    root = _captured_handoff(data, monkeypatch, tau=2.1, formula="y ~ 1")
    record = _captured_handoff(data, monkeypatch, tau=2.0, formula="y ~ 1")
    candidate = root.conclusion.candidate.initializer.newton
    assert candidate.native_opening
    assert np.array_equal(candidate.coefficients, record.conclusion.certificate.gamma)
    reason = candidate.attempts[0].reason
    conclusion = replace(
        record.conclusion,
        candidate=candidate,
        reason=reason,
        status=compose_status(record.conclusion.certificate, reason),
    )
    with pytest.raises(ValueError, match="purpose"):
        handoff_module.bind(replace(record, conclusion=conclusion))


def test_top_level_convex_admission_rejects_a_candidate_subclass(positive, monkeypatch):
    record = _captured_handoff(positive, monkeypatch, tau=2.0)
    candidate = record.conclusion.candidate

    class ForeignCandidate(NewtonCandidate):
        pass

    foreign = ForeignCandidate(
        **{f.name: getattr(candidate, f.name) for f in fields(candidate)}
    )
    with pytest.raises(ValueError, match="candidate"):
        handoff_module.bind(
            replace(record, conclusion=replace(record.conclusion, candidate=foreign))
        )


@pytest.mark.parametrize("damage", ["empty", "outside", "boolean", "float"])
@pytest.mark.parametrize("initializer", [True, False])
def test_admission_checks_newton_attempt_bounds_before_reading_the_point(
    positive, monkeypatch, damage, initializer
):
    record = _captured_handoff(positive, monkeypatch, tau=2.1 if initializer else 2.0)
    candidate = record.conclusion.candidate
    newton = candidate.initializer.newton if initializer else candidate
    changed = (
        replace(newton, attempts=())
        if damage == "empty"
        else replace(
            newton, retained={"outside": 99, "boolean": True, "float": 0.0}[damage]
        )
    )
    if initializer:
        changed = replace(
            candidate, initializer=replace(candidate.initializer, newton=changed)
        )
    with pytest.raises(ValueError, match="attempt"):
        handoff_module.bind(
            replace(record, conclusion=replace(record.conclusion, candidate=changed))
        )


@pytest.mark.parametrize("damage", ["provider", "opening"])
def test_initializer_admission_binds_provider_and_attempt_opening(
    positive, monkeypatch, damage
):
    record = _captured_handoff(positive, monkeypatch, tau=2.1)
    candidate = record.conclusion.candidate
    newton = candidate.initializer.newton
    changed = (
        replace(newton, provider="other-provider")
        if damage == "provider"
        else replace(
            newton,
            attempts=(
                replace(
                    newton.attempts[0],
                    start=immutable_array(newton.start.coefficients + 0.5),
                ),
            ),
        )
    )
    changed = replace(
        candidate, initializer=replace(candidate.initializer, newton=changed)
    )
    with pytest.raises(ValueError, match="initializer"):
        handoff_module.bind(
            replace(record, conclusion=replace(record.conclusion, candidate=changed))
        )
