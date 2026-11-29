"""R70: cancelled fits drop singleton groups of the cancelled block, as joint fits."""

import warnings

import numpy as np
import pandas as pd
import pytest

import powermean as pm


def _panel():
    rng = np.random.default_rng(7)
    pair = np.repeat(np.arange(60), 5)
    x1 = rng.normal(size=pair.size)
    x2 = rng.normal(size=pair.size)
    y = rng.gamma(3.0, np.exp(0.2 + 0.3 * x1 - 0.2 * x2) / 3.0)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "pair": pair})
    # pairs 0 and 1 keep one row each: two singleton groups
    return df[~((df.pair < 2) & (df.groupby("pair").cumcount() > 0))].reset_index(
        drop=True
    )


@pytest.mark.parametrize("tau", [1.0, 2.0])
def test_cancelled_fit_drops_singleton_groups(tau):
    df = _panel()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pm.fit("y ~ x1 + x2 | pair", df, tau=tau, cancel="pair")
        reduced = pm.fit("y ~ x1 + x2 | pair", df[df.pair >= 2], tau=tau, cancel="pair")
    counts = fit.provenance.to_dict()["sample"]["counts"]
    assert counts["singleton"] == 2
    assert counts["retained"] == len(df) - 2
    assert np.allclose(fit.coef(), reduced.coef(), rtol=1e-12, atol=0)
    assert np.allclose(fit.se(), reduced.se(), rtol=1e-12, atol=0)


@pytest.mark.parametrize("cancel", [None, "pair"])
def test_keep_singletons_keeps_them(cancel):
    df = _panel()
    extra = {} if cancel is None else {"cancel": cancel}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pm.fit("y ~ x1 + x2 | pair", df, keep_singletons=True, **extra)
    counts = fit.provenance.to_dict()["sample"]["counts"]
    assert counts.get("singleton", 0) == 0
    assert counts["retained"] == len(df)


def test_no_fixed_effect_route_matches_the_exact_analysis(counts):
    light = pm.fit("y ~ x1 + x2 + d", counts)
    exact = pm.fit("y ~ x1 + x2 + d", counts, sample_analysis="exact")
    assert np.array_equal(light.coef().to_numpy(), exact.coef().to_numpy())
    assert np.array_equal(light.se().to_numpy(), exact.se().to_numpy())
