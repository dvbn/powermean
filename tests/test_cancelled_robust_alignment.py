"""``vcov="robust"`` of a cancelled or mixed fit is the joint fit's robust covariance.

Owner's ruling of 27 November 2026 (issue #53): robust is the observation-level
covariance on joint and cancelled fits alike, with the joint fit's small-sample
convention; the group-level sandwich is an explicit cluster request.  At
``tau = 1`` the joint and cancelled estimators coincide, so every covariance must
agree there; away from it robust is the cancelled fit's own HC0 times the robust
factor of the convention.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import powermean as pm

RTOL = 1e-7


def _panel(
    units: int, periods: int, *, seed: int, zeros: bool, unbalanced: bool
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(units), periods)
    time = np.tile(np.arange(periods), units)
    effect = rng.normal(0.0, 0.5, units)
    x1 = rng.normal(size=unit.size) + 0.5 * effect[unit]
    x2 = rng.normal(size=unit.size)
    mean = np.exp(0.2 * x1 - 0.1 * x2 + effect[unit] + 0.1 * time)
    if zeros:
        y = rng.poisson(mean).astype(np.float64)
    else:
        y = mean * rng.gamma(2.0, 0.5, unit.size)
    frame = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit, "t": time})
    if unbalanced:
        # Singleton units (kept by the positive cancelled fit, dropped by the
        # joint fit) and units with a gap.
        keep = np.ones(unit.size, dtype=bool)
        keep[(unit % 7 == 0) & (time > 0)] = False
        keep[(unit % 5 == 1) & (time == 1)] = False
        frame = frame.loc[keep].reset_index(drop=True)
    return frame


def _gravity(*, seed: int, zeros: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries, dates = 8, 4
    rows = [
        (o, d, t)
        for o in range(countries)
        for d in range(countries)
        if o != d
        for t in range(dates)
    ]
    frame = pd.DataFrame(rows, columns=["o", "d", "t"])
    frame["pair"] = frame["o"] * 100 + frame["d"]
    frame["x1"] = rng.normal(size=len(frame))
    pair = rng.normal(0.0, 0.5, (countries, countries))
    mean = np.exp(
        0.3 * frame["x1"].to_numpy() + pair[frame["o"], frame["d"]] + 0.1 * frame["t"]
    )
    if zeros:
        frame["y"] = rng.poisson(2.0 * mean).astype(np.float64)
    else:
        frame["y"] = mean * rng.gamma(2.0, 0.5, len(frame))
    return frame


Layout = tuple[str, str, str, Callable[..., pd.DataFrame]]

LAYOUTS: dict[str, Layout] = {
    "one_way": (
        "y ~ 0 + x1 + x2 | unit",
        "unit",
        "unit",
        lambda **kw: _panel(120, 4, seed=11, **kw),
    ),
    "two_way": (
        "y ~ x1 + x2 | unit + t",
        "unit",
        "unit",
        lambda **kw: _panel(150, 4, seed=12, **kw),
    ),
    "three_way": (
        "y ~ x1 | pair + o^t + d^t",
        "pair",
        "pair",
        lambda zeros, **_: _gravity(seed=13, zeros=zeros),
    ),
}


def _fit(frame: pd.DataFrame, formula: str, **kwargs: Any) -> Any:
    # The notes of a sample (singletons excluded, separated rows) are not under
    # test here; the covariances are.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pm.fit(formula, frame, **kwargs)


def _vcov(fit: Any, spec: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit.vcov(spec)


def _se(matrix: Any) -> np.ndarray:
    return np.sqrt(np.diag(np.asarray(matrix, dtype=np.float64)))


def _cases() -> list[Any]:
    cases = []
    for name in LAYOUTS:
        for omega in (1.0, 0.5):
            for zeros, unbalanced in ((False, False), (True, False), (False, True)):
                if name == "three_way" and unbalanced:
                    continue
                label = f"{name}-omega{omega}-{'zeros' if zeros else 'pos'}"
                label += "-unbal" if unbalanced else ""
                cases.append(pytest.param(name, omega, zeros, unbalanced, id=label))
    return cases


@pytest.mark.parametrize(("layout", "omega", "zeros", "unbalanced"), _cases())
def test_tau1_joint_and_cancelled_agree_on_every_covariance(
    layout: str, omega: float, zeros: bool, unbalanced: bool
) -> None:
    formula, cancel, cluster, make = LAYOUTS[layout]
    frame = make(zeros=zeros, unbalanced=unbalanced)
    joint = _fit(frame, formula, omega=omega, tau=1.0)
    cancelled = _fit(frame, formula, omega=omega, tau=1.0, cancel=cancel)
    np.testing.assert_allclose(
        cancelled.coef().to_numpy(), joint.coef().to_numpy(), rtol=1e-9, atol=1e-12
    )
    specs: list[Any] = [
        "robust",
        {"vcov": "robust", "ssc": "regression"},
        {"vcov": "robust", "ssc": "none"},
        "HC0",
        "HC1",
        {"cluster": cluster},
    ]
    for spec in specs:
        left, right = _vcov(joint, spec), _vcov(cancelled, spec)
        expected = _se(left)
        if spec == {"cluster": cluster}:
            # Documented (docs/methods/cancellation.md): a positive singleton
            # group stays in the cancelled sample and counts in G of G/(G-1),
            # where the joint fit drops it; the meat is the same.
            g_joint, g_cancelled = left.attrs["G"], right.attrs["G"]
            assert g_cancelled >= g_joint
            ratio = g_cancelled / (g_cancelled - 1) / (g_joint / (g_joint - 1))
            expected = expected * np.sqrt(ratio)
        np.testing.assert_allclose(_se(right), expected, rtol=RTOL, err_msg=str(spec))
        assert right.attrs["method"] == left.attrs["method"], spec
        assert right.attrs["cluster"] == left.attrs["cluster"], spec
        if spec != {"cluster": cluster}:
            # A cluster request on a cancelled fit counts its groups as N (the
            # number does not enter the "stata" factor G/(G-1)).
            assert right.attrs["N"] == left.attrs["N"], spec
    robust = _vcov(cancelled, "robust")
    assert robust.attrs["method"] == "robust"
    assert robust.attrs["cluster"] is None
    assert robust.attrs["G"] is None


@pytest.mark.parametrize("layout", ["one_way", "two_way", "three_way"])
@pytest.mark.parametrize("tau", [1.5, 2.0])
def test_away_from_tau1_robust_is_hc0_times_the_joint_factor(
    layout: str, tau: float
) -> None:
    formula, cancel, cluster, make = LAYOUTS[layout]
    frame = make(zeros=False, unbalanced=layout != "three_way")
    fit = _fit(frame, formula, omega=1.0, tau=tau, cancel=cancel)
    robust = _vcov(fit, "robust")
    hc0 = _vcov(fit, "HC0")
    n = robust.attrs["N"]
    assert n == hc0.attrs["N"]
    assert robust.attrs["method"] == "robust"
    assert robust.attrs["cluster"] is None
    np.testing.assert_allclose(
        np.asarray(robust), np.asarray(hc0) * n / (n - 1), rtol=RTOL, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(_vcov(fit, {"vcov": "robust", "ssc": "none"})),
        np.asarray(hc0),
        rtol=RTOL,
        atol=0.0,
    )
    # The group-level sandwich stays reachable as an explicit cluster request.
    grouped = _vcov(fit, {"cluster": cluster})
    assert grouped.attrs["method"] == "cluster"
    assert grouped.attrs["cluster"] == cluster
    assert not np.allclose(np.asarray(grouped), np.asarray(robust), rtol=1e-3)


@pytest.mark.parametrize("tau", [1.0, 1.5])
def test_fit_time_post_fit_and_with_vcov_robust_are_identical(tau: float) -> None:
    formula, cancel, _, make = LAYOUTS["two_way"]
    frame = make(zeros=False, unbalanced=True)
    at_fit = _fit(frame, formula, omega=1.0, tau=tau, cancel=cancel, vcov="robust")
    plain = _fit(frame, formula, omega=1.0, tau=tau, cancel=cancel)
    post = _vcov(plain, "robust")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the short-group note, tested on its own
        view = plain.with_vcov("robust")
    first = at_fit.vcov()
    np.testing.assert_allclose(np.asarray(first), np.asarray(post), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(view.vcov()), np.asarray(post), rtol=1e-12)
    np.testing.assert_allclose(at_fit.se().to_numpy(), _se(post), rtol=1e-12)
    for matrix in (first, view.vcov()):
        assert matrix.attrs["method"] == "robust"
        assert matrix.attrs["cluster"] is None
        assert matrix.attrs["N"] == post.attrs["N"]
