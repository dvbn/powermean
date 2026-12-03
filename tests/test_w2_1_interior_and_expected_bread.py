"""Regression tests for PR-W2.1: #44 expected bread and #28 PSD notes."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

import powermean as pm
from powermean.data.inference_conventions import PsdTreatment
from powermean.data.inference_requests import ClusterRequest, Multiway
from powermean.data.specs import Inference
from powermean.inference.psd import fixest_fix
from powermean.interface.fe_cancelled_result import CancelledResultBackend
from powermean.model.variance import NB2Variance, PowerVariance
from powermean.results.cancelled_retained import RetainedCancelledEnvelope
from powermean.results.result import Result
from powermean.systems.joint import JointEvaluation, JointReplay


def _cancelled_envelope(fit: Result) -> RetainedCancelledEnvelope:
    assert isinstance(fit._fe, CancelledResultBackend)
    return fit._fe.envelope


def _fe_panel(*, with_zeros: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(20261126)
    firms = np.repeat(np.arange(14), 6)
    years = np.tile(np.arange(6), 14)
    region = firms % 4
    x1 = rng.normal(size=firms.size)
    x2 = 0.5 * rng.uniform(-1.0, 1.0, size=firms.size)
    eta = 0.4 + 0.35 * x1 - 0.25 * x2 + 0.15 * (firms % 5) - 0.1 * (years % 3)
    mu = np.exp(eta)
    y = rng.gamma(shape=3.0, scale=mu / 3.0)
    if with_zeros:
        y[0] = 0.0
        y[7] = 0.0
        y[14] = 0.0
        y[firms == 13] = 0.0
        years = years.copy()
        years[-2:] = 99
        y[-2:] = 0.0
    return pd.DataFrame(
        {"y": y, "x1": x1, "x2": x2, "firm": firms, "year": years, "region": region}
    )


def _ordinary_panel() -> pd.DataFrame:
    rng = np.random.default_rng(44010)
    n = 72
    cl1 = np.repeat(np.arange(12), 6)
    cl2 = np.tile(np.arange(6), 12)
    x1 = rng.normal(size=n)
    x2 = rng.uniform(-1.0, 1.0, size=n)
    w_a = rng.uniform(0.5, 2.5, size=n)
    w_f = rng.integers(1, 4, size=n).astype(float)
    mu = np.exp(0.5 + 0.4 * x1 - 0.3 * x2)
    y = rng.gamma(shape=2.5, scale=mu / 2.5)
    return pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "cl1": cl1,
            "cl2": cl2,
            "w_a": w_a,
            "w_f": w_f,
            "const_fe": np.zeros(n, dtype=int),
        }
    )


def _explicit_expected_sandwich(
    fit: Result,
    *,
    factor: float = 1.0,
    cluster: npt.NDArray[Any] | None = None,
    frequency: bool = False,
) -> npt.NDArray[np.float64]:
    """Compute exact BBP expected bread ``factor * H_exp^-1 Omega H_exp^-1``."""
    retained = fit._retained
    evaluation = retained.evaluation
    assert isinstance(evaluation, (JointEvaluation, JointReplay))
    scale = retained.sample.order_scale
    h_theta = evaluation.information
    a_theta = np.linalg.inv(h_theta)
    scores = evaluation.contributions
    if cluster is None:
        if frequency:
            scores = scores / np.sqrt(evaluation.weights)[:, None]
        meat = scores.T @ scores
    else:
        codes = pd.factorize(cluster, sort=False)[0]
        g = int(codes.max()) + 1
        totals = np.zeros((g, scores.shape[1]), dtype=np.float64)
        np.add.at(totals, codes, scores)
        meat = totals.T @ totals
    v_theta = factor * (a_theta @ meat @ a_theta.T)
    return np.asarray(scale.covariance(v_theta), dtype=np.float64)


def test_cancelled_interior_power_keeps_gamma_initializer_root() -> None:
    """#23 routing is held: tau=1.5 keeps the 72c77f3 Gamma-initialized root.

    Codex's 20-row multiple-root witness: the zero start selects another
    certified root (x = 0.6077), so the default route must stay unchanged until
    the root-selection policy is decided.
    """
    x = np.array([-3.0, 1.0, 2.0, -0.1, 0.1] * 4)
    y = np.array([1e-8, 100.0, 1e-8, 0.1, 50.0] * 4)
    g = np.repeat(np.arange(8), [3, 2] * 4)
    df = pd.DataFrame({"y": y, "x": x, "g": g})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pm.fit(
            "y ~ x | g",
            df,
            omega=1.0,
            tau=1.5,
            cancel="g",
            cluster="g",
            ssc="none",
        )
    assert fit.provenance.status == "converged"
    np.testing.assert_allclose(fit.coef().to_numpy(), [7.64206651], rtol=0, atol=1e-7)
    env = _cancelled_envelope(fit)
    assert env.initializer is not None
    assert env.initializer.kind == "gamma_tau2"


@pytest.mark.parametrize(
    ("var_obj", "omega"),
    [
        (PowerVariance(1.0), 1.0),
        (PowerVariance(1.5), 1.0),
        (PowerVariance(2.0), 1.0),
        (PowerVariance(2.0), 0.5),
        (NB2Variance(0.5), 1.0),
        (PowerVariance(2.2), 1.0),
    ],
)
def test_ordinary_expected_bread_matches_explicit_fisher_and_joint_fe(
    var_obj: NB2Variance | PowerVariance, omega: float
) -> None:
    df = _ordinary_panel()
    n = len(df)
    g1 = df["cl1"].nunique()

    # Retain cl1 + cl2 via prepare so post-fit cluster/multiway calls can bind them.
    prep = pm.prepare("y ~ 1 + x1 + x2", df, cluster="cl1 + cl2")
    fit_rob = prep.fit(omega=omega, variance=var_obj, vcov="robust", bread="expected")
    expected_rob = _explicit_expected_sandwich(fit_rob, factor=n / (n - 1))
    np.testing.assert_allclose(fit_rob.vcov(), expected_rob, rtol=1e-12, atol=1e-14)
    assert fit_rob.provenance.covariance is not None
    assert fit_rob.provenance.covariance["bread"] == "expected"

    # Direct pm.fit with robust + bread="expected" agrees bit-for-bit.
    direct_rob = pm.fit(
        "y ~ 1 + x1 + x2",
        df,
        omega=omega,
        variance=var_obj,
        vcov="robust",
        bread="expected",
    )
    np.testing.assert_allclose(direct_rob.vcov(), fit_rob.vcov(), rtol=0, atol=1e-15)

    # Direct pm.fit with HC0 + bread="expected" at fit time binds cleanly and matches
    # robust + ssc="none" + bread="expected" across tau != 1 and NB2.
    fit_hc0 = pm.fit(
        "y ~ 1 + x1 + x2",
        df,
        omega=omega,
        variance=var_obj,
        vcov="HC0",
        bread="expected",
    )
    assert fit_hc0.success
    assert fit_hc0.certificate is None
    assert fit_hc0.provenance.covariance is not None
    assert fit_hc0.provenance.covariance["method"] == "HC0"
    assert fit_hc0.provenance.covariance["bread"] == "expected"
    np.testing.assert_allclose(
        fit_hc0.vcov(),
        fit_rob.vcov("robust", ssc="none", bread="expected"),
        rtol=1e-13,
        atol=1e-15,
    )

    # Fit-time 1-way cluster and post-fit 1-way / 2-way cluster with expected bread.
    fit_cl = pm.fit(
        "y ~ 1 + x1 + x2",
        df,
        omega=omega,
        variance=var_obj,
        cluster="cl1",
        bread="expected",
    )
    expected_cl = _explicit_expected_sandwich(
        fit_cl, factor=g1 / (g1 - 1), cluster=df["cl1"].to_numpy()
    )
    np.testing.assert_allclose(fit_cl.vcov(), expected_cl, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        fit_rob.vcov({"cluster": "cl1"}, bread="expected"),
        expected_cl,
        rtol=1e-12,
        atol=1e-14,
    )

    # Parity on slopes against single-constant-group joint FE expected bread.
    fe_fit = pm.fit(
        "y ~ 0 + x1 + x2 | const_fe",
        df,
        omega=omega,
        variance=var_obj,
        vcov="robust",
        bread="expected",
        retain=("cl1", "cl2"),
    )
    np.testing.assert_allclose(
        fit_rob.vcov().loc[["x1", "x2"], ["x1", "x2"]],
        fe_fit.vcov(),
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        fit_rob.vcov({"cluster": "cl1"}, bread="expected").loc[
            ["x1", "x2"], ["x1", "x2"]
        ],
        fe_fit.vcov({"cluster": "cl1", "bread": "expected"}),
        rtol=1e-10,
        atol=1e-12,
    )
    mw_specs: tuple[dict[str, Multiway | PsdTreatment | str], ...] = (
        {"cluster": "cl1 + cl2", "multiway": "ddg"},
        {"cluster": "cl1 + cl2", "psd": "none"},
    )
    for mw_spec in mw_specs:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            ord_mw = fit_rob.vcov(mw_spec, ssc="none", bread="expected").loc[
                ["x1", "x2"], ["x1", "x2"]
            ]
            fe_mw = fe_fit.vcov({**mw_spec, "ssc": "none", "bread": "expected"})
        np.testing.assert_allclose(ord_mw, fe_mw, rtol=1e-10, atol=1e-12)

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        raw_mw = fit_rob.vcov(
            {"cluster": "cl1 + cl2", "psd": "none"}, ssc="none", bread="expected"
        ).to_numpy()
        fix_mw = fit_rob.vcov(
            {"cluster": "cl1 + cl2", "psd": "fixest"}, ssc="none", bread="expected"
        ).to_numpy()
    np.testing.assert_allclose(fix_mw, fixest_fix(raw_mw)[0], rtol=1e-13, atol=1e-15)


def test_ordinary_expected_bread_iols_logols_weights_views_and_cache() -> None:
    df = _ordinary_panel()

    # IOLS at tau=2 supports fit-time and post-fit expected bread and matches Newton.
    fit_iols = pm.fit(
        "y ~ 1 + x1 + x2",
        df,
        tau=2.0,
        solver="iols",
        cluster="cl1",
        bread="expected",
    )
    fit_newton = pm.gpml("y ~ 1 + x1 + x2", df, cluster="cl1", bread="expected")
    np.testing.assert_allclose(
        fit_iols.vcov(), fit_newton.vcov(), rtol=1e-9, atol=1e-11
    )

    # Analytic and frequency weights match explicit Fisher sandwich.
    fit_wa = pm.gpml(
        "y ~ 1 + x1 + x2",
        df,
        weights="w_a",
        vcov="robust",
        ssc="none",
        bread="expected",
    )
    np.testing.assert_allclose(
        fit_wa.vcov(), _explicit_expected_sandwich(fit_wa), rtol=1e-12, atol=1e-14
    )
    fit_wf = pm.gpml(
        "y ~ 1 + x1 + x2",
        df,
        weights="w_f",
        weight_type="frequency",
        vcov="robust",
        ssc="none",
        bread="expected",
    )
    np.testing.assert_allclose(
        fit_wf.vcov(),
        _explicit_expected_sandwich(fit_wf, frequency=True),
        rtol=1e-12,
        atol=1e-14,
    )

    # Fit-time NB2(0.7) and log-OLS with named HC and expected bread bind cleanly.
    fit_nb2_hc0 = pm.fit(
        "y ~ 1 + x1 + x2",
        df,
        variance=NB2Variance(0.7),
        vcov="HC0",
        bread="expected",
    )
    assert fit_nb2_hc0.success
    assert fit_nb2_hc0.certificate is None
    np.testing.assert_allclose(
        fit_nb2_hc0.vcov(), _explicit_expected_sandwich(fit_nb2_hc0), rtol=1e-12, atol=0
    )
    fit_lin_hc1 = pm.logols("y ~ 1 + x1 + x2", df, vcov="HC1", bread="expected")
    assert fit_lin_hc1.success
    assert fit_lin_hc1.certificate is None

    # Log-OLS (omega=0): observed and expected breads coincide.
    fit_lin = pm.logols("y ~ 1 + x1 + x2", df, vcov="robust", bread="expected")
    np.testing.assert_allclose(
        fit_lin.vcov(), fit_lin.vcov("robust", bread="observed"), rtol=1e-13, atol=1e-15
    )

    # fit.influence() stays observed bread even when fit requested bread="expected",
    # and observed vs expected breads differ on GPML (tau=2).
    fit_obs = pm.prepare("y ~ 1 + x1 + x2", df, cluster="cl1").fit(
        tau=2.0, vcov="robust"
    )
    fit_exp = pm.gpml("y ~ 1 + x1 + x2", df, vcov="robust", bread="expected")
    np.testing.assert_allclose(fit_exp.influence(), fit_obs.influence(), rtol=0, atol=0)
    assert not np.allclose(fit_exp.vcov(), fit_obs.vcov())
    np.testing.assert_allclose(
        fit_obs.vcov("robust", bread="expected"), fit_exp.vcov(), rtol=0, atol=1e-15
    )

    # Views and downstream targets (se, tidy, effect, contrast, lincom, wald).
    view = fit_obs.with_vcov({"cluster": "cl1"}, ssc="regression", bread="expected")
    direct = pm.gpml(
        "y ~ 1 + x1 + x2", df, cluster="cl1", ssc="regression", bread="expected"
    )
    np.testing.assert_allclose(view.se(), direct.se(), rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(
        view.tidy()["std_error"], direct.tidy()["std_error"], rtol=1e-13, atol=1e-15
    )
    assert np.isclose(view.effect("x1").std_error, direct.effect("x1").std_error)
    assert np.isclose(
        view.contrast({"x1": 0.0, "x2": 0.0}, {"x1": 1.0, "x2": 0.5}).std_error,
        direct.contrast({"x1": 0.0, "x2": 0.0}, {"x1": 1.0, "x2": 0.5}).std_error,
    )
    assert np.isclose(
        view.lincom("x1 - x2").std_error, direct.lincom("x1 - x2").std_error
    )
    assert np.isclose(
        view.wald(np.array([[0.0, 1.0, 0.0]]), np.array([0.0])).statistic,
        direct.wald(np.array([[0.0, 1.0, 0.0]]), np.array([0.0])).statistic,
    )

    # Prepared inheritance and overrides, plus keep_influence=False cache hit/miss.
    prep = pm.prepare("y ~ 1 + x1 + x2", df, cluster="cl1", bread="expected")
    from_prep = prep.fit(tau=2.0, ssc="regression")
    np.testing.assert_allclose(from_prep.vcov(), direct.vcov(), rtol=0, atol=1e-15)

    discarded = pm.gpml(
        "y ~ 1 + x1 + x2", df, vcov="robust", bread="expected", keep_influence=False
    )
    np.testing.assert_allclose(discarded.vcov(), fit_exp.vcov(), rtol=0, atol=0)
    np.testing.assert_allclose(
        discarded.vcov("robust", bread="expected"), fit_exp.vcov(), rtol=0, atol=0
    )
    with pytest.raises(pm.SpecificationError) as exc_info:
        discarded.vcov("robust", bread="observed")
    assert exc_info.value.identifier == "specification.influence_discarded"


def test_inference_round_trip_conditioned_qr_and_route_boundaries() -> None:
    # Serialization preserves legacy dict when observed and round-trips expected bread.
    obs_default = Inference()
    assert "bread" not in obs_default.to_dict()
    assert Inference.from_dict(obs_default.to_dict()) == obs_default

    for spec in (
        Inference(covariance="robust", bread="expected"),
        Inference(covariance="robust", ssc="regression", bread="expected"),
        Inference(covariance="cluster", cluster="cl1", bread="expected"),
        Inference(
            covariance="cluster",
            clusters=ClusterRequest(("cl1", "cl2"), psd="fixest"),
            ssc="none",
            bread="expected",
        ),
    ):
        rebuilt = Inference.from_dict(spec.to_dict())
        assert rebuilt == spec

    # Conditioned QR action (#32) on nearly collinear weighted group equations.
    z = np.array([0.5, 1.0, 1.5] * 3 + [0.25, 1.0, 1.75] * 4)
    group = np.array([0.0] * 9 + [1.0] * 12)
    weight = np.where(group == 0, 1.0, float(2**40))
    pair = np.r_[np.arange(9) % 4, np.tile([0, 1, 2], 4)]
    cond_df = pd.DataFrame({"z": z, "t": group, "w": weight, "pair": pair})
    score = np.where(group == 0, (z - 1.0) / 9.0, (z - 1.0) / 12.0)
    inf_ref = np.column_stack([score * (group == 0), score * (2.0 * group - 1.0)])
    fit_qr = pm.gpml(
        "z ~ t",
        cond_df,
        weights="w",
        start=np.zeros(2), certification="full",
        vcov="robust",
        ssc="none",
        bread="expected",
    )
    assert fit_qr.provenance.certified
    np.testing.assert_allclose(fit_qr.vcov(), inf_ref.T @ inf_ref, rtol=1e-8, atol=0)
    obs_qr = pm.gpml(
        "z ~ t", cond_df, weights="w", start=np.zeros(2), certification="full", vcov="robust", ssc="none"
    )
    np.testing.assert_allclose(
        obs_qr.vcov("robust", ssc="none", bread="expected"),
        inf_ref.T @ inf_ref,
        rtol=1e-8,
        atol=0,
    )
    totals = np.zeros((4, 2))
    np.add.at(totals, pair, inf_ref)
    fit_cl_qr = pm.gpml(
        "z ~ t",
        cond_df,
        weights="w",
        start=np.zeros(2), certification="full",
        cluster="pair",
        ssc="none",
        bread="expected",
    )
    np.testing.assert_allclose(fit_cl_qr.vcov(), totals.T @ totals, rtol=1e-8, atol=0)

    # Outer rank refusal (#32) at exponent 42 still returns singular_system cleanly.
    cond_df_42 = cond_df.assign(w=np.where(group == 0, 1.0, float(2**42)))
    singular = pm.fit(
        "z ~ t",
        cond_df_42,
        weights="w",
        start=np.zeros(2), certification="full",
        vcov="robust",
        bread="expected",
        tau=1.0,
        on_failure="return",
    )
    assert singular.provenance.status == "singular_system"

    # Cancelled, mixed, and WZ covariance routes refuse bread="expected".
    fe_df = _fe_panel(with_zeros=False)
    for formula in ("y ~ x1 + x2 | firm", "y ~ x1 + x2 | firm + year"):
        with pytest.raises(pm.SpecificationError):
            pm.fit(formula, fe_df, tau=2.0, cancel="firm", bread="expected")
        c_fit = pm.fit(formula, fe_df, tau=2.0, cancel="firm")
        with pytest.raises(pm.SpecificationError):
            c_fit.vcov({"method": "robust", "bread": "expected"})

    origins = np.repeat(np.arange(4), 12)
    dests = np.tile(np.repeat(np.arange(4), 3), 4)
    times = np.tile(np.arange(3), 16)
    mask = origins != dests
    grav = pd.DataFrame(
        {
            "o": origins[mask],
            "d": dests[mask],
            "t": times[mask],
            "pair": origins[mask] * 10 + dests[mask],
            "ot": origins[mask] * 10 + times[mask],
            "dt": dests[mask] * 10 + times[mask],
            "x": np.sin(np.arange(mask.sum(), dtype=float)),
            "y": np.exp(0.5 + 0.2 * np.sin(np.arange(mask.sum(), dtype=float))),
        }
    )
    with pytest.raises(pm.SpecificationError):
        pm.ppml(
            "y ~ x | pair + ot + dt",
            grav,
            vcov={"cluster": "pair", "adjustment": "wz"},
            bread="expected",
        )


def _overflow_panel(rows: int) -> pd.DataFrame:
    x = np.array([2.0**530, -(2.0**530), 2.0**529, -(2.0**529)])[:rows]
    return pd.DataFrame(
        {
            "y": np.full(rows, 2.0**30),
            "x": x,
            "o": np.full(rows, -1000.0 * np.log(2.0)),
            "g": np.array([0, 1, 0, 1])[:rows],
            "h": np.array([0, 0, 1, 1])[:rows],
        }
    )


@pytest.mark.parametrize("vcov", ["robust", "HC0"])
def test_expected_bread_replays_overflowing_working_influence(vcov: str) -> None:
    """Codex P2 witness: r/H ~ 2^1029 in working units, reported variance 2^999."""
    df = _overflow_panel(2)
    options: dict[str, Any] = {"omega": 1.0, "tau": 1.5, "offset": "o", "ssc": "none"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pm.fit("y ~ 0 + x", df, vcov=vcov, bread="expected", **options)
        base = pm.fit("y ~ 0 + x", df, **options)
        retained = base.vcov(vcov, bread="expected", ssc="none")
    assert fit.success
    assert fit.certificate is None
    np.testing.assert_array_equal(fit.coef().to_numpy(), [0.0])
    np.testing.assert_allclose(
        fit.vcov().to_numpy()[0, 0], 2.0**999, rtol=1e-12, atol=0.0
    )
    np.testing.assert_allclose(fit.se().to_numpy()[0], 2.0**499.5, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        retained.to_numpy()[0, 0], 2.0**999, rtol=1e-12, atol=0.0
    )
    assert fit.vcov().to_numpy()[0, 0] == retained.to_numpy()[0, 0]
    # The observed bread and its public influence rows are unchanged.
    assert base.success
    assert base.certificate is None
    assert np.isfinite(base.influence().to_numpy()).all()


@pytest.mark.parametrize(
    ("spec", "ratio"),
    [({"cluster": "g"}, 1.44), ({"cluster": "g + h", "psd": "none"}, 0.64)],
)
def test_expected_bread_cluster_replays_overflowing_influence(
    spec: dict[str, str], ratio: float
) -> None:
    df = _overflow_panel(4)
    options: dict[str, Any] = {"omega": 1.0, "tau": 1.5, "offset": "o", "ssc": "none"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pm.fit("y ~ 0 + x", df, vcov=spec, bread="expected", **options)
        base = pm.fit("y ~ 0 + x", df, vcov=spec, **options)
        retained = base.vcov(spec, bread="expected", ssc="none")
    assert fit.success
    assert fit.certificate is None
    np.testing.assert_allclose(
        fit.vcov().to_numpy()[0, 0], ratio * 2.0**999, rtol=1e-12, atol=0.0
    )
    assert fit.vcov().to_numpy()[0, 0] == retained.to_numpy()[0, 0]
