"""R25 warning diagnostics on controlled deep paths; default R27 cap is separate."""

import warnings

import numpy as np
import pytest
from fe_route_panels import arithmetic_effect_mean
from test_cancelled_root_continuation import _data, _reference

import powermean as pm
from powermean.solve import continuation_path


@pytest.mark.parametrize("exponent", [38, 42, 46])
@pytest.mark.parametrize("retry", [0, 1])
def test_controlled_deep_precision_diagnostic_keeps_reference_and_warning(
    exponent: int, retry: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # These deliberately weak targets do not certify under R27's default cap.
    # Override only this test's private search bound to keep testing the R25
    # diagnostic against its exact reference. No production option is added.
    monkeypatch.setattr(continuation_path, "MAX_REFINEMENTS", 20)
    beta, covariance, means = _reference(exponent)
    data = _data(exponent)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x | g",
            data,
            tau=0.5,
            certification="full",
            cancel="g",
            cluster="g",
            ssc="none",
            solver_options={"retry": retry},
        )
    assert fit.provenance.certified
    precision = [
        note.message
        for note in caught
        if getattr(note.message, "identifier", None)
        == "numerical.recovered_se_precision"
    ]
    if exponent == 38:
        # The local estimate straddles 1e-4 across BLAS/platforms, although the
        # independently measured SE error is below that bar on both. Require
        # the scientific result here, not a platform-specific warning decision.
        assert len(precision) <= 1
        assert abs(np.asarray(fit.se())[0] / np.sqrt(covariance) - 1) < 1e-4
    else:
        assert len(precision) == 1
    np.testing.assert_allclose(fit.coef(), [beta], rtol=0.0, atol=1e-7)
    assert (
        np.max(np.abs(arithmetic_effect_mean(fit, data) - means) / (1 + np.abs(means))) < 1e-5
    )
    assert np.isfinite(np.asarray(fit.vcov())).all()
    # Independent SEs, from the exact scalar root and group sandwich, demonstrate
    # material precision loss at k46; the estimate is deliberately conservative
    # at the smaller exponents. No covariance is replaced or withheld.
    if exponent == 46:
        assert abs(np.asarray(fit.se())[0] / np.sqrt(covariance) - 1) > 1e-4
