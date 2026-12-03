"""A failed exterior return-point normalization retains its native stop."""

from __future__ import annotations

import math

import pytest
from test_joint_convergence_mode import _panel

import powermean as pm
import powermean.solve.absorbed_root as root
from powermean.solve.convergence import ConvergenceCheck


@pytest.mark.parametrize("on_failure", ["return", "raise"])
def test_native_stopped_root_normalization_failure_is_terminal(monkeypatch, on_failure):
    cause = "injected component-normalization overflow"
    normalizations = 0
    stages = []
    original_stage = root._stage

    def refuse_normalization(*args):
        nonlocal normalizations
        normalizations += 1
        raise FloatingPointError(cause)

    def observe_stage(outcome):
        stage = original_stage(outcome)
        stages.append(stage)
        return stage

    monkeypatch.setattr(root, "normalize", refuse_normalization)
    monkeypatch.setattr(root, "_stage", observe_stage)
    options = {"tau": 2.1, "on_failure": on_failure}
    if on_failure == "return":
        result = pm.fit("y ~ x1 + x2 | a + b", _panel(), **options)
        assert not result.success
        assert result.certificate is None
        assert result.provenance.status == "equation_check_failed"
        assert result.provenance.trace["stages"] == (2.1,)
        assert not result.provenance.trace["continuation_used"]
        evidence = result.provenance.convergence
        assert evidence["native_reason"] == "native_stop"
        assert evidence["native_converged"]
        assert evidence["accepted"] is False
        assert cause in evidence["message"]
        with pytest.raises(pm.ConvergenceError, match=cause):
            result.coef()
        with pytest.raises(pm.ConvergenceError) as failure:
            result.vcov()
    else:
        with pytest.raises(pm.ConvergenceError) as failure:
            pm.fit("y ~ x1 + x2 | a + b", _panel(), **options)

    assert normalizations == len(stages) == 1
    stage = stages[0]
    assert stage.status == "equation_check_failed"
    assert len(stage.attempts) == 1
    assert stage.attempts[stage.retained].native == "native_stop"
    _check_error(failure.value, cause)


def _check_error(error, cause):
    assert error.identifier == "convergence.equation_check_failed"
    assert error.status == "equation_check_failed"
    assert error.certificate is None
    check = error.last_state
    assert isinstance(check, ConvergenceCheck)
    assert check.native_converged
    assert check.native_reason == "native_stop"
    assert check.status == error.status
    assert not check.accepted
    (equation,) = check.equations
    assert equation.name == "normalized joint root return point"
    assert equation.units == "transformed linear-predictor units"
    assert equation.bound is None
    assert math.isnan(equation.residual)
    assert cause in equation.reason
    assert "must be finite" in equation.reason
    assert error.fields["reason"] == check.message
