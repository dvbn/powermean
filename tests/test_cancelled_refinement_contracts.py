"""Cancelled refinement must retain the other adapters' public history contracts."""

import warnings
from typing import cast

import numpy as np
import pandas as pd
import pytest
from fe_route_panels import arithmetic_effect_mean
from test_cancelled_root_continuation import _data, _reference

import powermean as pm
from powermean.interface.fe_cancelled_result import CancelledResultBackend
from powermean.solve import continuation_path


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [-3.0, -1.0, 1.0, 3.0, -2.0, 0.0, 2.0, 4.0],
            "y": [1e-4, 1.0, 10.0, 1e4, 0.1, 1.0, 50.0, 1e5],
            "g": [0] * 4 + [1] * 4,
        }
    )


# The root of the 8-row fit at tau 3.5 on the path from the Gamma fit: followed by
# the verifier's arclength continuation from the Gamma fit, which reaches tau 3.5
# with no fold, and back from this point to the Gamma fit (VERIFY-C97,
# repro/T1_eight_rows; own scaled score 3e-16, smallest scaled curvature 0.026, a
# strict minimum).  gppmlhdfe returns r(9003) on this fit (STATA_DEFECTS.md, S8):
# Stata reports no estimate where one exists.
EIGHT_ROW_ROOT = (-6.8425295943318645, 1.4131920777379334)


def test_ordinary_failed_continuation_keeps_a_valid_public_handoff() -> None:
    # The base refused this fit (singular_system); the path in the power now
    # returns the root on the Gamma branch, certified at the secondary level.
    data = pd.DataFrame(
        {
            "x": [-5.0, -2.0, 0.0, 2.0, 5.0, -4.0, 4.0, 1.0],
            "y": [1e-6, 0.0, 1.0, 0.0, 1e6, 0.0, 1e4, 0.5],
        }
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit("y ~ x", data, tau=3.5, ssc="none", on_failure="return", certification="full")
    assert fit.provenance.certified
    assert fit.provenance.status == "verified_secondary"
    root = np.array(EIGHT_ROW_ROOT)
    found = fit.coef().to_numpy()
    assert np.max(np.abs(found - root) / (1 + np.abs(root))) <= 1e-7
    assert np.isfinite(fit.se().to_numpy()).all()


def test_joint_failed_continuation_keeps_a_valid_public_handoff() -> None:
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x | g", _panel(), tau=3.5, ssc="none", on_failure="return"
        )
    assert not fit.provenance.certified


def test_tight_stage_cap_does_not_walk_tiny_refinement_intervals() -> None:
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x | g",
            _panel(),
            tau=2.25,
            cancel="g",
            cluster="g",
            ssc="none",
            on_failure="return",
            solver_options={"root_options": {"root_max_iter": 1}},
        )
    record = cast("CancelledResultBackend", fit._fe).envelope
    assert len(record.root_stages) == 1


@pytest.mark.parametrize("retry", [0, 1])
def test_controlled_deep_tight_gradient_keeps_the_independent_root(
    retry: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # This weak-root accuracy diagnostic retains the old deep path only inside
    # the test. The production R27 bound is covered by the default refusal tests.
    monkeypatch.setattr(continuation_path, "MAX_REFINEMENTS", 20)
    data = _data(18)
    beta, covariance, means = _reference(18)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x | g",
            data,
            tau=0.5,
            certification="full",
            cancel="g",
            cluster="g",
            ssc="none",
            on_failure="return",
            solver_options={"gradient_tol": 1e-25, "max_iter": 120, "retry": retry},
        )
    assert fit.provenance.certified
    np.testing.assert_allclose(fit.coef(), [beta], rtol=0.0, atol=1e-7)
    np.testing.assert_allclose(fit.vcov(), [[covariance]], rtol=1e-7, atol=0.0)
    np.testing.assert_allclose(arithmetic_effect_mean(fit, data), means, rtol=1e-7, atol=1e-7)
