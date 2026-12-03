"""Required endpoint failures remain terminal across zero-row finalization."""

from dataclasses import replace
import sys

import numpy as np
import pytest

import powermean as pm
from test_r39_solve_first import FORMULA, KW, _panel


def _zero_panel():
    data = _panel(12, 4, 0.16, 7)
    return data.assign(o=np.where(data.y.to_numpy() == 0, -9.5, 0.0))


def test_failed_performed_replay_does_not_resume_a_zero_row_solve(monkeypatch):
    from powermean.solve import absorbed_convergence, newton_profiled

    performed = []
    resumed = []
    original = newton_profiled._resume_zero_row_alarm

    def resume(*args, **kwargs):
        assert not performed, "a performed failed endpoint replay is terminal"
        resumed.append(True)
        return original(*args, **kwargs)

    def failed_equation(*args, **kwargs):
        performed.append(True)
        return np.ones(1)

    monkeypatch.setattr(newton_profiled, "_resume_zero_row_alarm", resume)
    monkeypatch.setattr(absorbed_convergence, "_native_gradient", failed_equation)
    result = pm.fit(FORMULA, _zero_panel(), offset="o", **KW)
    assert resumed == [True]
    assert performed
    assert result.provenance.status == "equation_check_failed"
    assert not result.success and result.certificate is None
    assert result.provenance.trace["n_attempts"] == 2
    with pytest.raises(pm.ConvergenceError) as error:
        result.se()
    assert error.value.identifier == "convergence.equation_check_failed"


@pytest.mark.parametrize("on_failure", ["return", "raise"])
def test_inference_failure_after_zero_row_finalization_keeps_its_reason(monkeypatch, on_failure):
    from powermean.inference import absorbed_convergence
    from powermean.interface import fe_dispatch

    finalized = []
    original_note = fe_dispatch._with_zero_row_warning

    def note(audit, result, **kwargs):
        finalized.append(audit.history.candidate.polished_alarm is not None)
        return original_note(audit, result, **kwargs)

    def refused(record, scale, **kwargs):
        assert record.check.accepted
        return replace(record, inference=None, inference_error="controlled requested-inference refusal")

    monkeypatch.setattr(fe_dispatch, "_with_zero_row_warning", note)
    monkeypatch.setattr(absorbed_convergence, "apply_inference", refused)
    options = {**KW, "on_failure": on_failure, "sample_analysis": "exact", "offset": "o"}
    if on_failure == "raise":
        with pytest.raises(pm.ConvergenceError) as error:
            pm.fit(FORMULA, _zero_panel(), **options)
    else:
        result = pm.fit(FORMULA, _zero_panel(), **options)
        assert not result.success
        with pytest.raises(pm.ConvergenceError) as error:
            result.vcov()
    assert finalized == [True]
    assert error.value.identifier == "convergence.inference_failed"
    assert "controlled requested-inference refusal" in str(error.value)


def test_exterior_expected_inference_uses_one_fresh_row_evaluation():
    """Observe original code objects; callback replacement must not alter dispatch."""
    from powermean.inference.absorbed_convergence import apply_inference
    from powermean.model.rows import evaluate_rows
    from powermean.solve.absorbed_root import _StageCertifier
    from test_joint_convergence_mode import _panel as positive_panel

    monitor = sys.monitoring
    tool = next(i for i in range(5, -1, -1) if monitor.get_tool(i) is None)
    monitor.use_tool_id(tool, "joint-fresh-rows-test")
    scope_codes = {_StageCertifier.replay.__code__, apply_inference.__code__}
    row_code = evaluate_rows.__code__
    depth, count = 0, 0

    def entered(code, _offset):
        nonlocal depth, count
        if code in scope_codes:
            depth += 1
        elif code is row_code and depth:
            count += 1

    def returned(code, _offset, _value):
        nonlocal depth
        if code in scope_codes:
            depth -= 1

    try:
        monitor.register_callback(tool, monitor.events.PY_START, entered)
        monitor.register_callback(tool, monitor.events.PY_RETURN, returned)
        for code in scope_codes:
            monitor.set_local_events(tool, code, monitor.events.PY_START | monitor.events.PY_RETURN)
        monitor.set_local_events(tool, row_code, monitor.events.PY_START)
        with pytest.warns(pm.CoverageWarning):
            result = pm.fit("y ~ x1 + x2 | a + b", positive_panel(), tau=0.5, bread="expected")
        assert result.success
        assert count == 1
    finally:
        for code in (*scope_codes, row_code):
            monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, monitor.events.PY_START, None)
        monitor.register_callback(tool, monitor.events.PY_RETURN, None)
        monitor.free_tool_id(tool)
