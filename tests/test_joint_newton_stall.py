"""The joint target can stop on its same-point FE equations and Newton index."""

from dataclasses import replace

import numpy as np
import pytest
from test_joint_convergence_mode import _panel

import powermean as pm
from powermean.inference import absorbed_convergence as inference
from powermean.interface import fe_dispatch
from powermean.results.absorbed_binding import admit_absorbed_graph
from powermean.solve import absorbed_convergence, absorbed_root, root_kernel


def _exercise(monkeypatch, mode):
    # Keep the existing panel, solver, accepted point and numerical products.
    # Inject the native exit at the attempt/stage seam. The larger frozen R197
    # and R199 controls reach this seam without an injected reason.
    events = {"stalls": [], "fresh": [], "actions": [], "inference": [], "stages": [], "audit": []}
    target = 2.1
    forced = False
    inside = False
    attempt = root_kernel.run_root_attempt
    stall = absorbed_root._StageCertifier.stall
    replay = absorbed_convergence.replay_joint_point
    action = inference.joint_check
    covariance = inference.apply_inference
    stage = root_kernel.run_root_stage
    joint_audit = fe_dispatch._joint_audit

    def end_at_stall(kernel, variance, *args, **kwargs):
        nonlocal forced
        record = attempt(kernel, variance, *args, **kwargs)
        if kernel.require_native_stop and variance.tau == target and (not forced or mode != "pass"):
            assert record.native in ("native_stop", "line_search_failure")
            forced = True
            return replace(record, native="line_search_failure", message="controlled line-search stall")
        return record

    def inspect_stall(certifier, variance, point):
        nonlocal inside
        if variance.tau != target:
            return stall(certifier, variance, point)
        first = not events["stalls"]
        inside = first
        try:
            checked = stall(certifier, variance, point)
            events["stalls"].append((variance, point, checked))
            return checked
        finally:
            inside = False

    def fresh(*args, **kwargs):
        record = replay(*args, **kwargs)
        if record.point.selected_root and record.point.variance.tau == target and record.rows is not None:
            events["fresh"].append((args, kwargs, record))
            if inside and mode == "fe_failed":
                equations = tuple(
                    replace(eq, residual=2*eq.bound)
                    if eq.name == "all original fixed-effect levels" else eq
                    for eq in record.check.equations
                )
                return replace(record, check=replace(record.check, equations=equations))
        return record

    def measured(point, basis, rows, tolerance, **kwargs):
        found = action(point, basis, rows, tolerance, **kwargs)
        if point.selected_root and point.variance.tau == target:
            events["actions"].append((point, rows, kwargs, found))
        if inside and mode != "pass":
            if mode == "unavailable":
                raise FloatingPointError("controlled optional stall action unavailable")
            return replace(found, equation=replace(found.equation, residual=2*tolerance))
        return found

    def infer(record, scale, **kwargs):
        if record.point.selected_root and record.point.variance.tau == target:
            events["inference"].append(record)
        return covariance(record, scale, **kwargs)

    def observe_stage(run, variance, start):
        found = stage(run, variance, start)
        events["stages"].append(found)
        return found

    def audit(*args, **kwargs):
        found = joint_audit(*args, **kwargs)
        events["audit"].append(found)
        return found

    monkeypatch.setattr(root_kernel, "run_root_attempt", end_at_stall)
    monkeypatch.setattr(absorbed_root._StageCertifier, "stall", inspect_stall)
    monkeypatch.setattr(absorbed_convergence, "replay_joint_point", fresh)
    monkeypatch.setattr(inference, "joint_check", measured)
    monkeypatch.setattr(inference, "apply_inference", infer)
    monkeypatch.setattr(root_kernel, "run_root_stage", observe_stage)
    monkeypatch.setattr(absorbed_root, "run_root_stage", observe_stage)
    monkeypatch.setattr(fe_dispatch, "_joint_audit", audit)
    result = pm.fit(
        "y ~ x1 + x2 | a + b", _panel(), tau=2.1, bread="expected",
        vcov="HC0", ssc="none", on_failure="return",
        solver_options={"root_options": {"continuation_step": .05}},
    )
    assert forced
    return result, events, replay


def test_stall_winner_owns_one_replay_action_and_inference(monkeypatch):
    result, events, replay = _exercise(monkeypatch, "pass")
    assert result.success and np.isfinite(np.asarray(result.vcov())).all()
    (_, point, winner), = events["stalls"]
    (args, kwargs, fresh), = events["fresh"]
    (action_point, action_rows, inputs, action), = events["actions"]
    stage = events["stages"][-1]
    attempt, = stage.attempts
    assert attempt.newton_stall and attempt.native == "native_stop"
    assert "original-index Newton stop" in attempt.message
    assert stage.certified is winner is events["inference"][0]
    assert len(events["inference"]) == 1
    assert winner.point is fresh.point is action_point and winner.rows is action_rows
    assert inputs["score"] is fresh._score and inputs["layout"] is fresh._layout
    assert winner.newton is action and action.equation.passed
    np.testing.assert_array_equal(point, winner.point.record.gamma)
    raw = next(eq for eq in winner.check.equations if eq.name == "joint root score at line-search stall")
    assert raw.bound is None and "ordinary native bound" in raw.reason
    audit, = events["audit"]
    admit_absorbed_graph(audit)

    # Use the very same selected point and raw score to isolate which replay
    # threshold applies. The actual R197/R199 points exceed their native bound.
    whole, options, absorbed = args
    assert raw.residual > 0
    stricter = replace(options, gradient_tol=np.finfo(float).tiny)
    ordinary = replay(whole, stricter, absorbed, **kwargs)
    same_stall = absorbed_convergence.at_newton_stall(ordinary)
    required = next(eq for eq in ordinary.check.equations if eq.name == "joint root score")
    assert required.residual == raw.residual and not required.passed
    assert same_stall.check.accepted and not ordinary.check.accepted


@pytest.mark.parametrize("mode", ["large", "unavailable", "fe_failed"])
def test_declined_stall_keeps_native_failure_and_target_fallback(monkeypatch, mode):
    _, events, _ = _exercise(monkeypatch, mode)
    first = next(stage for stage in events["stages"] if stage.variance.tau == 2.1)
    assert events["stalls"][0][2] is None
    assert first.status == "line_search_failure"
    assert first.attempts[0].native == "line_search_failure"
    assert not first.attempts[0].newton_stall
    assert not first.certified.check.native_converged
    assert len(events["stages"]) >= 2
    assert events["stages"][-1].attempts[0].newton_stall


def test_explicit_full_keeps_certificate_stop(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("full certification entered the default stall action")

    monkeypatch.setattr(absorbed_root._StageCertifier, "stall", unexpected)
    result = pm.fit("y ~ x1 + x2 | a + b", _panel(), tau=2.1, certification="full",
                    bread="expected", vcov="HC0", ssc="none")
    assert result.success and result.provenance.certified
    assert result.certificate is not None


def test_expected_bread_carrier_allocation_keeps_the_completed_action(monkeypatch):
    from typing import cast

    from powermean.solve import joint_newton_check as newton
    from powermean.solve.convergence import EquationCheck

    weights = np.ones(3)
    factor = cast("newton.NewtonFactor", object())
    action = newton.JointNewtonCheck(
        EquationCheck("one more Newton step", 0.0, "index", 1e-8),
        weights,
        factor=factor,
    )
    original = newton.replace
    attempts = []

    def allocation(value, **changes):
        if value is action and "expected_curvature" in changes:
            attempts.append(changes)
            raise MemoryError("controlled expected-bread carrier decline")
        return original(value, **changes)

    monkeypatch.setattr(newton, "replace", allocation)
    found = newton._with_expected_bread(action, lambda: (weights, False))

    assert len(attempts) == 1
    assert found is action and found.factor is factor
    assert found.equation.passed and found.expected_curvature is None
