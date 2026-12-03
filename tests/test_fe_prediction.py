"""Public predictions reuse the fitted slopes and estimation sample."""

from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from formulaic.errors import FactorEvaluationError

import powermean as pm
from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.groups import Block, encode_blocks
from powermean.fe.profile_nb2 import prepare_profile_nb2, profile_nb2
from powermean.interface import fe_cancelled_result, fe_joint_result
from powermean.model.variance import NB2Variance, PowerVariance
from powermean.results import prediction
from powermean.results.cancelled_bias import BiasPoint, CancelledBias
from powermean.results.outcome_recovery import (
    CalibratedIndex,
    RecoveredIndex,
    RecoveryAudit,
)
from powermean.results.prediction import _adjust_index
from powermean.results.two_way_prediction import TwoWayPrediction
from powermean.solve.group_mean_start import prepared_group_mean_state
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.prediction_profile import recover_profile


def _panel(*, directed=False):
    rng = np.random.default_rng(82)
    rows, cols = (20, 20) if directed else (14, 20)
    cells = [
        (i, j) for i, j in product(range(rows), range(cols)) if not directed or i != j
    ]
    i, j = np.asarray(cells).T
    x = rng.normal(size=len(i))
    d = rng.binomial(1, 0.4, size=len(i))
    a, b = rng.normal(0, 0.3, rows), rng.normal(0, 0.3, cols)
    y = rng.poisson(np.exp(0.85 - 0.27 * x + 0.18 * d + a[i] + b[j]))
    return pd.DataFrame({"y": y, "x": x, "d": d, "i": i, "j": j})


@pytest.mark.parametrize("method", ["gmm1", "gmm2"])
@pytest.mark.parametrize("directed", [False, True], ids=["panel", "dyads"])
def test_gmm_recovery_matches_both_observed_margins(method, directed):
    data = _panel(directed=directed)
    formula = "y ~ 0 + center(x) + d | i + j"
    indices = np.arange(len(data)) // 2
    data.index = pd.Index(indices, name="original")
    if not directed:
        data.loc[data.i == 0, "y"] = 0
    layout = "directed" if directed else "rectangular"
    fit = pm.fit(formula, data, estimator=method, fe_layout=layout)
    beta = fit.coef()
    covariance = fit.vcov()
    y = data.y.to_numpy().copy()
    yhat = fit.predict()
    effects = fit.predict(type="fixed_effects")
    for key in ("i", "j"):
        pd.testing.assert_series_equal(effects[key], fit.fixef()[key])
    assert yhat.index.equals(data.index)
    np.testing.assert_allclose(fit.predict(type="residual"), y - yhat)
    for key in ("i", "j"):
        totals = pd.Series(np.asarray(yhat)).groupby(data[key].to_numpy()).sum()
        np.testing.assert_allclose(
            totals, data.groupby(key).y.sum(), rtol=1e-10, atol=1e-9
        )
    zero = (data.i.to_numpy() == 0) & (not directed)
    assert tuple(np.flatnonzero(zero)) == yhat.attrs["zero_boundary_rows"]
    if not directed:
        assert np.isnan(effects["i"].loc[0])
    offset = (data.x - data.x.mean()) * beta["center(x)"] + data.d * beta["d"]
    mu = np.exp(offset + data.i.map(effects["i"]) + data.j.map(effects["j"]))
    np.testing.assert_allclose(yhat[~zero], mu[~zero], rtol=1e-12)

    covariates = data[["x", "d"]].assign(x=data.x + 0.4)
    counterfactual = fit.predict(covariates)
    np.testing.assert_allclose(counterfactual, yhat * np.exp(0.4 * beta["center(x)"]))
    data["y"] = 1
    pd.testing.assert_series_equal(fit.predict(), yhat)
    pd.testing.assert_frame_equal(fit.vcov(), covariance)
    pd.testing.assert_series_equal(fit.with_vcov("stata").predict(), yhat)


@pytest.mark.parametrize(
    ("variance", "omega"),
    [
        ({"tau": 1}, 1.0),
        ({"tau": 1.5}, 0.7),
        ({"tau": 2}, 1.0),
        ({"variance": pm.NB2(0.3)}, 1.0),
        ({"tau": 2.3}, 1.0),
    ],
    ids=["ppml", "interior", "gpml", "nb2", "signed"],
)
def test_cancelled_predict_uses_fitted_variance_and_retains_offsets(
    variance, omega, monkeypatch,
):
    rng = np.random.default_rng(260)
    data = pd.DataFrame(
        [(i, j) for i, j in product(range(40), range(4))], columns=["i", "j"]
    )
    data["x"] = rng.normal(size=len(data))
    data["offset"] = rng.normal(0.0, 0.2, len(data))
    offset = (data.offset + 0.05 * data.x).to_numpy()
    index = 0.2 * data.x + offset + rng.normal(0, 0.4, 40)[data.i]
    data["y"] = np.exp(index) * rng.gamma(8, 1 / 8, len(data))
    data.index = pd.Index(np.arange(len(data)) + 1000, name="original")
    model = pm.fit(
        "y ~ 0 + x | i + j",
        data,
        omega=omega,
        cancel="i",
        offset="I(offset + 0.05 * x)",
        cluster="i",
        ssc="none",
        **variance,
    )
    yhat = model.predict()
    effects = model.predict(type="fixed_effects")
    for key in ("i", "j"):
        pd.testing.assert_series_equal(effects[key], model.fixef()[key])
    assert yhat.index.equals(data.index)
    expected = np.exp(
        data.x * model.coef()["x"]
        + offset
        + data.i.map(effects["i"])
        + data.j.map(effects["j"])
    )
    assert np.max(np.abs(yhat - expected)) > 1e-5
    if omega == 1.0:
        np.testing.assert_array_equal(yhat, model.predict(type="raw_outcome"))
    if variance.get("tau") == 1:
        assert effects["i"].attrs["prediction_point"] == "separate PPML calibration"
    else:
        assert effects["i"].attrs["prediction_point"] == (
            "separate fitted-variance calibration"
        )
    residual = model.predict(type="residual")
    np.testing.assert_allclose(residual, data.y**omega - yhat**omega, atol=1e-12)
    if "tau" in variance:
        score = residual * yhat ** (omega * (1 - variance["tau"]))
    else:
        score = residual / (1 + variance["variance"].kappa * yhat**omega)
    for block in ("i", "j"):
        np.testing.assert_allclose(
            np.bincount(data[block], weights=score), 0.0, rtol=0, atol=5e-8,
        )
    log_effects = (np.log(yhat) - data.x * model.coef()["x"] - offset).to_numpy()
    grid = log_effects.reshape(40, 4)
    np.testing.assert_allclose(
        grid - grid[:, :1], np.broadcast_to(grid[0] - grid[0, 0], grid.shape),
        atol=1e-12,
    )
    view = model.with_vcov({"cluster": "i"})
    changed = data[["x"]].assign(x=data.x + 0.5)

    def unexpected(_block):
        pytest.fail("counterfactual covariates did not supply any FE identifiers")

    with monkeypatch.context() as patch:
        patch.setattr(Block, "levels", property(unexpected))
        cf = view.predict(changed)
    np.testing.assert_allclose(cf, yhat * np.exp(0.5 * model.coef()["x"]), rtol=5e-13)
    with pytest.raises(pm.SpecificationError, match="fitted identifiers"):
        model.predict(data.assign(j=-1))


def test_joint_counterfactual_uses_fitted_rows_and_frozen_formula():
    data = _panel()
    data["y"] += 1
    data.loc[data.i == 0, "y"] = 0
    data.loc[0, "y"] = np.nan
    data.loc[data.index[-1], "i"] = 99
    fit = pm.fit("y ~ 0 + center(x) + d | i + j", data, tau=1, ssc="none")
    kept = data.iloc[fit.sample.positions]
    assert 0 not in kept.i.to_numpy()
    assert 99 not in kept.i.to_numpy()
    yhat = fit.predict()
    changed = kept.assign(x=kept.x + 0.25)
    np.testing.assert_allclose(
        fit.predict(changed), yhat * np.exp(0.25 * fit.coef()["center(x)"])
    )
    np.testing.assert_allclose(fit.predict(type="residual"), kept.y - yhat)
    with pytest.raises(pm.SpecificationError, match="retained index"):
        fit.predict(changed.iloc[::-1])
    with pytest.raises(pm.SpecificationError, match="None for residual"):
        fit.predict(changed, type="residual")


@pytest.mark.parametrize("with_fe", [False, True])
def test_log_ols_residual_uses_log_outcome(with_fe):
    data = _panel()
    data["y"] += 1
    formula = "y ~ x + d" + (" | i + j" if with_fe else "")
    fit = pm.logols(formula, data)
    np.testing.assert_allclose(
        fit.predict(type="residual"), np.log(data.y) - np.log(fit.predict()), atol=1e-14
    )


@pytest.mark.parametrize("certification", ["convergence", "full"])
def test_raw_outcome_log_ols_reuses_light_index(certification):
    data = _panel()
    data["y"] += 1
    data.loc[0, "x"] = np.nan
    fit = pm.fit("y ~ x + d | i + j", data, omega=0, certification=certification)
    assert type(fit._fe).__name__ == "LightLogBackend"
    keep = data.iloc[fit.sample.positions]
    raw = fit.predict(type="expected_outcome")
    assert raw.name == "expected_outcome"
    pd.testing.assert_series_equal(fit.predict(type="raw_outcome"), raw)
    assert raw.index.equals(keep.index)
    np.testing.assert_array_equal(raw, fit.predict())
    changed = keep.assign(x=keep.x + 0.25)
    np.testing.assert_allclose(
        fit.predict(changed, type="raw_outcome"),
        raw * np.exp(0.25 * fit.coef()["x"]),
    )
    with pytest.raises(pm.SpecificationError, match="fitted identifiers"):
        fit.predict(changed.assign(j=-1), type="raw_outcome")
    assert not fit._fe._exact_box


@pytest.mark.parametrize("cancel", [None, "i"])
def test_raw_outcome_reuses_order_one_poisson_point(cancel, monkeypatch):
    data = _panel()
    data["y"] += 1
    fit = pm.fit("y ~ 0 + x + d | i + j", data, tau=1, cancel=cancel)

    def unexpected(*_args, **_kwargs):
        pytest.fail("matching fitted points need no raw-outcome profile")

    monkeypatch.setattr(fe_joint_result, "calibrate_index", unexpected)
    monkeypatch.setattr(fe_cancelled_result, "calibrate_index", unexpected)
    raw = fit.predict(type="raw_outcome")
    np.testing.assert_array_equal(fit.predict(), raw)
    for block in ("i", "j"):
        residual = np.bincount(data[block], weights=raw - data.y)
        np.testing.assert_allclose(residual, 0.0, rtol=0, atol=5e-8)


@pytest.mark.parametrize("cancel", [None, "i"])
def test_raw_calibration_freezes_effects_after_covariance_view(cancel):
    data = _panel()
    data["y"] += 1
    data.loc[0, "x"] = np.nan
    fit = pm.fit(
        "y ~ 0 + x + d | i + j", data, omega=0.75, tau=2, cancel=cancel,
        vcov={"cluster": "i"},
    )
    keep = data.iloc[fit.sample.positions]
    view = fit.with_vcov({"cluster": "i"})
    raw = fit.predict(type="raw_outcome")
    residual = (raw - keep.y) / raw
    for block in ("i", "j"):
        np.testing.assert_allclose(
            np.bincount(keep[block], weights=residual), 0.0, rtol=0, atol=5e-8
        )
    changed = keep.assign(x=keep.x + 0.25)
    np.testing.assert_array_equal(view.predict(type="raw_outcome"), raw)
    assert view._fe._raw_index.index is fit._fe._raw_index.index
    np.testing.assert_allclose(
        view.predict(changed, type="raw_outcome"),
        raw * np.exp(0.25 * fit.coef()["x"]),
    )
    with pytest.raises(pm.SpecificationError, match="retained index"):
        view.predict(changed.iloc[::-1], type="raw_outcome")


@pytest.mark.parametrize("working", [False, True])
def test_cancelled_calibration_starts_at_complete_index_from_other_target(
    monkeypatch, working,
):
    backend = object.__new__(fe_cancelled_result.CancelledResultBackend)
    groups = encode_blocks({"i": [0, 0, 1], "j": [0, 1, 1]})
    backend.grouping = groups
    backend.order_sample = SimpleNamespace(omega=0.75, positions=groups.positions)
    backend._sample_view = SimpleNamespace(positions=groups.positions)
    backend.estimator = SimpleNamespace(variance=PowerVariance(0.5))
    backend.requested_absorbed_options = AbsorbedOptions(absorbed="profiled")
    backend._bias = None
    backend._working_index, backend._raw_index = CalibratedIndex(), CalibratedIndex()
    backend._poisson_bridge_index = lambda: None

    def unexpected(*_args, **_kwargs):
        pytest.fail("a complete saved predictor needs no slope or grouped start")

    backend.coef = unexpected
    backend._prediction_seed_effects = unexpected
    raw = np.array([0.2, 2., -0.6])
    scaled = 0.75 * raw
    target_cache = backend._working_index if working else backend._raw_index
    other_cache = backend._raw_index if working else backend._working_index
    audit = RecoveryAudit("retained_index", "converged", 0., 2e-11, 20_000, 1, 2)
    other_cache.get(lambda: RecoveredIndex(raw if working else scaled, audit))
    expected = scaled if working else raw
    hits = []

    def calibrate(sample, grouping, rows, base, **kwargs):
        assert sample is backend.order_sample
        assert grouping is groups
        assert kwargs["variance"] is backend.estimator.variance
        assert kwargs["start"] == "retained_index"
        assert kwargs["retained_effects"] is None
        assert kwargs["working"] == working
        np.testing.assert_allclose(base, expected, rtol=0., atol=1e-15)
        hits.append(rows)
        return RecoveredIndex(base.copy(), audit)

    monkeypatch.setattr(fe_cancelled_result, "calibrate_index", calibrate)
    first = backend._prediction_index(
        target_cache, slice(None), working=working, counterfactual=None,
    )
    second = backend._prediction_index(
        target_cache, slice(None), working=working, counterfactual=None,
    )
    assert second is first
    assert len(hits) == 1


@pytest.mark.parametrize("working", [False, True])
@pytest.mark.parametrize("corrected", [False, True])
def test_cancelled_partial_start_uses_saved_spectral_or_corrected_effects(
    working, corrected,
):
    backend = object.__new__(fe_cancelled_result.CancelledResultBackend)
    groups = encode_blocks({"i": [0, 0, 1], "j": [0, 1, 1]})
    backend.grouping = groups
    backend.order_sample = SimpleNamespace(omega=0.75)
    held = np.array([2., -3.])
    structure = SimpleNamespace(
        positions=groups.positions, retained_levels=(groups.blocks[0].levels,),
        block_sizes=(2,),
    )
    geometry = SimpleNamespace(
        structure=structure, selected_columns=None, n_slopes_full=1,
        expand=lambda _point: np.r_[17., 0.75 * held],
    )
    backend.envelope = SimpleNamespace(
        geometry=geometry, retained_names=("i",), identified_point=np.zeros(2),
    )
    backend._bias = (
        CancelledBias(
            "cell", "cell", "i", 2, BiasPoint(
                *(FloatStorage.store(np.zeros(1)) for _ in range(3)),
                FloatStorage.store(held), "reporting",
            ),
        )
        if corrected else None
    )
    seeds = backend._prediction_seed_effects(working=working)
    assert seeds is not None
    np.testing.assert_array_equal(seeds[0], 0.75 * held if working else held)
    assert seeds[1] is None


def test_prediction_recovery_distinguishes_inner_work_limits():
    groups = encode_blocks({"i": [0, 0, 0, 1, 1, 1], "j": [0, 1, 2, 0, 1, 2]})
    problem = prepare_profile_nb2(
        groups, [1, 3, 4, 2, 5, 1], [0., .1, .2, -.15, 0., .03], np.ones(6),
        variance=NB2Variance(.3),
    )
    state = prepared_group_mean_state(problem)
    one = AbsorbedOptions(absorbed="profiled", absorb_max_sweeps=1)
    two = AbsorbedOptions(absorbed="profiled", absorb_max_sweeps=2)
    original = profile_nb2(
        problem, tolerance=one.profile_tol, max_sweeps=one.profile_max_sweeps,
        state=state,
    ).profile
    ordered = recover_profile(problem, state=state, controls=one)
    assert ordered.converged
    assert ordered.work == original.work
    np.testing.assert_array_equal(ordered.index, original.index)
    exhausted = recover_profile(problem, state=state, controls=two)
    assert exhausted.status == "budget"
    assert exhausted.work.sweeps_completed == 0
    assert "the recovery RHS ended budget" in exhausted.reason


@pytest.mark.parametrize(
    ("tau", "omega", "first"),
    [(1, 1, "power_mean"), (2, 1, "power_mean"),
     (2, 0.75, "power_mean"), (2, 0.75, "raw_outcome")],
)
def test_corrected_joint_predictions_share_one_calibration(
    monkeypatch, tau, omega, first,
):
    data = _panel()
    data["y"] += 1
    data["offset"] = 0.08 * np.sin(np.arange(len(data)))
    fit = pm.fit(
        "y ~ x + d | i + j", data, tau=tau, omega=omega,
        offset="offset", bias_correction="cell",
    )
    assert fit.success
    assert not np.array_equal(fit.coef(), fit.tidy()["uncorrected"])

    observed = []
    original = fe_joint_result.calibrate_index
    sample = fit._fe.retained_result.sample
    stored = sample.partition._final_view

    def record(*args, **kwargs):
        groups = args[1]
        assert np.shares_memory(groups.positions, stored._positions)
        for block, held in zip(groups.blocks, stored.blocks, strict=True):
            assert np.shares_memory(block.codes, held._codes)
            assert np.shares_memory(block.counts, held._counts)
        observed.append((kwargs["working"], args[3].copy()))
        return original(*args, **kwargs)

    monkeypatch.setattr(fe_joint_result, "calibrate_index", record)
    summary = fit.summary()
    assert "Predictions use the reported slopes." in summary
    assert "fixef() reports the uncorrected effects." in summary
    assert not observed
    view = fit.with_vcov({"cluster": "i"})
    with pytest.raises(FactorEvaluationError, match="Unable to evaluate factor `x`"):
        view.predict(data.drop(columns="x"), type=first)
    assert not observed
    assert fit._fe._working_index.index is None
    assert fit._fe._raw_index.index is None
    second = "raw_outcome" if first == "power_mean" else "power_mean"
    outputs = {first: fit.predict(type=first), second: view.predict(type=second)}
    fitted, raw = outputs["power_mean"], outputs["raw_outcome"]
    if omega == 1:
        np.testing.assert_array_equal(fitted, raw)
        assert fit._fe._working_index is fit._fe._raw_index
    else:
        assert np.max(np.abs(fitted - raw)) > 1e-6
        assert fit._fe._working_index is not fit._fe._raw_index
    assert view._fe._working_index is fit._fe._working_index
    assert view._fe._raw_index is fit._fe._raw_index

    q = fit._fe.retained_result.selected_point.q
    beta = fit.coef()
    delta = beta.to_numpy() - fit.tidy()["uncorrected"].to_numpy()
    slope_change = data.loc[:, beta.index].to_numpy() @ delta
    expected_working = (
        [False] if omega == 1 else [first == "power_mean", second == "power_mean"]
    )
    assert [working for working, _ in observed] == expected_working
    for working, base in observed:
        expected = q + omega * slope_change if working else q / omega + slope_change
        np.testing.assert_allclose(base, expected, rtol=0, atol=5e-15)

    np.testing.assert_allclose(
        view.predict(type="residual"), data.y**omega - fitted**omega,
    )
    changed = data.assign(x=data.x + 0.25)
    for kind, response, mean in (
        ("power_mean", data.y**omega, fitted**omega), ("raw_outcome", data.y, raw),
    ):
        np.testing.assert_array_equal(view.predict(type=kind), outputs[kind])
        np.testing.assert_allclose(
            view.predict(changed, type=kind),
            outputs[kind] * np.exp(0.25 * fit.coef()["x"]),
        )
        score = (mean - response) * mean ** (1 - tau)
        for block in ("i", "j"):
            np.testing.assert_allclose(
                np.bincount(data[block], weights=score), 0.0, rtol=0, atol=5e-8,
            )
    assert len(observed) == len(expected_working)


@pytest.mark.parametrize(
    ("cancel", "start"), [(None, "retained_index"), ("i", "retained_effects")],
)
def test_exterior_recovery_records_its_single_stationary_solve(cancel, start):
    data = _panel()
    data["y"] += 1
    options = {"omega": 0.75, "tau": 0.5, "cancel": cancel}
    if cancel is None:
        with pytest.warns(pm.CoverageWarning):
            fit = pm.fit("y ~ x + d | i + j", data, **options)
    else:
        fit = pm.fit("y ~ x + d | i + j", data, **options)
    raw = fit.predict(type="raw_outcome")
    audit = raw.attrs["calibration"]
    assert audit["start"] == start
    assert audit["status"] == "converged"
    assert audit["maximum_equation"] <= audit["tolerance"] == 2e-11
    assert audit["checks"] == audit["sweeps"] + 1
    assert 0 < audit["sweeps"] <= audit["max_sweeps"] == 20_000
    score = raw**0.5 * (data.y - raw)
    for block in ("i", "j"):
        np.testing.assert_allclose(
            np.bincount(data[block], weights=score), 0.0, rtol=0, atol=5e-8,
        )
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(data)))


def test_uncertified_cancelled_fit_withholds_all_prediction_types():
    data = _panel()
    fit = pm.fit(
        "y ~ 0 + x + d | i + j",
        data,
        tau=2,
        cancel="i",
        cluster="i",
        solver_options={"max_iter": 1, "retry": 0},
        on_failure="return",
    )
    assert not fit.provenance.certified
    for kind in ("power_mean", "raw_outcome", "fixed_effects", "residual"):
        with pytest.raises(pm.ConvergenceError):
            fit.predict(type=kind)


def test_counterfactual_differences_covariates_before_summing():
    original = np.array([[2.0**54, 0.0]])
    changed = np.array([[2.0**54, 1.0]])
    np.testing.assert_array_equal(
        _adjust_index(np.zeros(1), changed, original, np.ones(2), 1.0), [1.0]
    )
    np.testing.assert_allclose(
        _adjust_index(
            np.zeros(1),
            np.array([[1e308]]),
            np.array([[-1e308]]),
            np.array([1e-308]),
            1.0,
        ),
        [2.0],
        rtol=1e-15,
    )


@pytest.mark.parametrize(
    ("q", "original", "changed", "beta", "expected"),
    [
        (-1.0, [0.0, 1.0], [2.0**54, 2.0**54], [1.0, -1.0], 0.0),
        (0.0, [-8e307, 8e307], [8e307, -8e307], [2.0, 2.0], 0.0),
        (-(2.0**54), [0.0, 0.0], [2.0**54, 1.0], [1.0, 1.0], 1.0),
    ],
)
def test_counterfactual_accounts_for_cancellation_and_intermediate_overflow(
    q, original, changed, beta, expected
):
    np.testing.assert_array_equal(
        _adjust_index(
            np.array([q]),
            np.array([changed]),
            np.array([original]),
            np.array(beta),
            1.0,
        ),
        [expected],
    )


def test_wide_counterfactual_uses_vectorized_arithmetic(monkeypatch):
    def unexpected_fallback(*_args):
        pytest.fail("a well-conditioned wide design should use the vectorized path")

    monkeypatch.setattr(prediction, "Fraction", unexpected_fallback)
    original = np.zeros((32, 253))
    changed = original.copy()
    changed[:, 0] = 0.5
    q = np.full(len(original), 2.0)
    beta = np.ones(original.shape[1])
    np.testing.assert_array_equal(_adjust_index(q, original, original, beta, 1.0), q)
    np.testing.assert_array_equal(
        _adjust_index(q, changed, original, beta, 1.0), q + 0.5
    )


def test_counterfactual_scales_subnormal_order_before_rounding():
    tiny = np.nextafter(0.0, 1.0)
    np.testing.assert_array_equal(
        _adjust_index(
            np.array([17 * tiny]),
            np.array([[1 / 32]]),
            np.zeros((1, 1)),
            np.ones(1),
            16 * tiny,
        ),
        [18 * tiny],
    )


def test_counterfactual_detects_overflow_hidden_by_rounding():
    limit = np.finfo(np.float64).max
    with pytest.raises(FloatingPointError, match="not representable"):
        _adjust_index(
            np.zeros(1),
            np.ones((1, 1)),
            np.array([[-(2.0**-53)]]),
            np.array([limit]),
            1.0,
        )


def test_two_way_zero_boundary_ignores_an_overflowing_slope_index():
    data = _panel()
    data["x"] *= 2.0**-20
    zero = data.i == 0
    data.loc[zero, "y"] = 0
    model = pm.fit("y ~ 0 + x + d | i + j", data, estimator="gmm2")
    changed = data.copy()
    changed.loc[zero, "x"] = 1e308
    np.testing.assert_array_equal(model.predict(changed), model.predict())


def test_gmm_fixed_effect_labels_keep_subnanosecond_identifiers():
    data = _panel()
    data["i"] = pd.Series(
        [np.datetime64(int(code) + 1, "ps") for code in data.i],
        dtype=object,
    )
    model = pm.fit("y ~ 0 + x + d | i + j", data, estimator="gmm1")
    labels = model.fixef()["i"].index
    assert labels.is_unique
    assert labels.dtype == object
    assert list(labels) == data.i.drop_duplicates().tolist()
    np.testing.assert_array_equal(model.predict(data), model.predict())


def test_invalid_gmm_counterfactual_is_rejected_before_recovery(monkeypatch):
    def fail(_):
        raise AssertionError("invalid counterfactual triggered FE recovery")

    data = _panel()
    model = pm.fit("y ~ 0 + x + d | i + j", data, estimator="gmm1")
    monkeypatch.setattr(TwoWayPrediction, "recovered", property(fail))
    with pytest.raises(pm.SpecificationError, match="retained index"):
        model.predict(data.iloc[::-1])
    with pytest.raises(pm.SpecificationError, match="fitted identifiers"):
        model.predict(data.assign(j=-1))


def test_gmm_predictions_are_invariant_to_a_large_common_regressor_level():
    data = _panel(directed=True)
    data["x"] = np.round(data.x * 32) / 32
    formula = "y ~ 0 + x + d | i + j"
    options = {"estimator": "gmm2", "fe_layout": "directed"}
    fitted = pm.fit(formula, data, **options)
    shifted = data.assign(x=data.x + 2**40)
    same_fit = pm.fit(formula, shifted, **options)
    np.testing.assert_allclose(same_fit.predict(), fitted.predict(), rtol=1e-12)
    np.testing.assert_allclose(
        same_fit.predict(shifted.assign(x=shifted.x + 0.5)),
        fitted.predict(data.assign(x=data.x + 0.5)),
        rtol=1e-12,
    )
