"""A terminal root refusal can omit the unneeded reporting covariance."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.fe.admission_records import WorkLog
from powermean.fe.certificate_basis import owned_basis
from powermean.interface import fe_root
from powermean.solve.absorbed_certificate import _certify_runaway_point, certify_point
from powermean.solve.absorbed_root import merit_factor, point_at, stage_status
from powermean.solve.assessment import certificate_controls
from powermean.solve.profiled_trigger import WholePoint


@pytest.fixture
def certificate_at(monkeypatch):
    results = []

    class CapturedError(Exception):
        pass

    def capture(sample, variance, options, root_options, absorbed, *, scale, **kwargs):
        basis = owned_basis(sample)
        origin = point_at(sample, basis, np.zeros(1 + basis.n_kept), normalized=True)
        merit = merit_factor(sample, origin, root_options.merit_metric, work=WorkLog())
        controls = certificate_controls(options)

        def certificate(
            theta, effects, *, terminal=False, minimum=None, provider=scale
        ):
            coordinates = np.r_[theta, np.broadcast_to(effects, (basis.n_kept,))]
            point = point_at(sample, basis, coordinates, normalized=True)
            limits = (
                controls if minimum is None else replace(controls, rcond_min=minimum)
            )
            evaluate = _certify_runaway_point if terminal else certify_point
            return evaluate(
                WholePoint(sample, variance, point),
                limits,
                absorbed=absorbed,
                scale=provider,
                merit=merit,
            )

        results.append((certificate, scale.request))
        raise CapturedError

    monkeypatch.setattr(fe_root, "solve_absorbed_root", capture)
    frame = pd.DataFrame(
        {
            "y": [1.0, 2.0, 1.0, 1.0],
            "x": [-1.0, -1.0, -1.0, 3.0],
            "g": ["a", "a", "b", "b"],
        }
    )
    with pytest.raises(CapturedError):
        pm.fit("y ~ x | g", frame, tau=3, omega=1, ssc="none")
    (found,) = results
    return found


def test_terminal_effect_failure_preserves_conditioning(certificate_at):
    evaluate, _ = certificate_at
    ordinary = evaluate(0, -math.log(2))
    short = evaluate(0, -math.log(2), terminal=True)
    assert ordinary.coefficients is not None
    assert short.coefficients is None
    assert short.scale is None
    assert short.coefficient_unreached
    assert not short.accepted
    assert short.strict[0] == short.secondary[0] == "effects"
    assert short.strict == tuple(g for g in ordinary.strict if g != "coefficient")
    assert stage_status(short, "numerical_breakdown") == "solver_error"
    assert short.measures.rcond == ordinary.measures.rcond
    assert short.index_correction == ordinary.index_correction
    assert short.scaled_score == ordinary.scaled_score
    assert short.work[-1].name == "coefficient"
    assert short.work[-1].status == "unreached"

    threshold = ordinary.measures.rcond
    unconditioned = evaluate(0, -math.log(2), terminal=True, minimum=threshold)
    assert not unconditioned.coefficient_unreached
    assert unconditioned.strict[:2] == ("effects", "conditioning")
    assert stage_status(unconditioned, "numerical_breakdown") == "singular_system"


def test_terminal_effect_failure_keeps_prior_evaluation_failure(certificate_at):
    evaluate, _ = certificate_at
    low_index = -511 * math.log(2)
    cert = evaluate(low_index / 2, low_index / 4, terminal=True)
    assert not cert.coefficient_unreached
    assert cert.strict[:2] == ("evaluation", "effects")
    assert stage_status(cert, "numerical_breakdown") == "nonfinite"


def test_checked_provider_still_runs_after_failed_effects(certificate_at):
    evaluate, request = certificate_at

    class InvalidProvider:
        def __call__(self, _scale_input):
            return None

    provider = InvalidProvider()
    provider.request = request
    with pytest.raises(TypeError, match="FEScaleResult"):
        evaluate(0, -math.log(2), provider=provider)
