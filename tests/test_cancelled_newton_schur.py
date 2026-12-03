"""The frozen mixed weak direction must be judged in original index units."""

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.solve import cancelled_newton_check
from test_endpoint_newton_witnesses import _refused_by_step


def _weak_frame():
    rows = []
    t, u = 2.**-50, 2.**-40
    for group in range(8):
        for level in (0, 1):
            sign = 2*level - 1
            perturbation = sign*u*(1 + group % 3)
            for x, y in zip(
                [1., -1., 0., 0., 0., t],
                [.5, .5, .25, 1.75, 2. + perturbation, 1.], strict=True,
            ):
                rows.append((group, level, sign*x, y))
    return pd.DataFrame(rows, columns=["g", "h", "x", "y"])


@pytest.mark.parametrize("effects", ["g + h", "h + g"])
@pytest.mark.parametrize("rcond", [None, 1e-18])
def test_mixed_schur_recovers_the_large_weak_original_step(monkeypatch, effects, rcond):
    def unexpected(*_args, **_kwargs):
        pytest.fail("the measured mixed action fell back to an FE-square producer")

    monkeypatch.setattr(cancelled_newton_check, "materialize_hessian", unexpected)
    monkeypatch.setattr(cancelled_newton_check, "sparse_hessian", unexpected)
    options = {} if rcond is None else {"solver_options": {"rcond_min": rcond}}
    fit = pm.fit(
        "y ~ 0 + x | " + effects, _weak_frame(), tau=3., omega=1.,
        start=[0.], cancel="g", cluster="g", ssc="none", bread="observed",
        on_failure="return", **options,
    )
    step = _refused_by_step(fit)
    assert step["residual"] == pytest.approx(221.702353017184, rel=1e-10, abs=0.)
    np.testing.assert_array_equal(fit.coef(), [0.])


def test_pure_cancelled_encoding_keeps_its_original_matrix_and_refusal():
    fit = pm.fit(
        "y ~ 0 + x + h | g", _weak_frame(), tau=3., omega=1.,
        start=[0., 0.], cancel="g", cluster="g", ssc="none",
        solver_options={"rcond_min": 1e-18}, on_failure="return",
    )
    step = _refused_by_step(fit)
    assert np.isfinite(step["residual"]) and step["residual"] > 200.
    np.testing.assert_array_equal(fit.coef(), [0., 0.])

