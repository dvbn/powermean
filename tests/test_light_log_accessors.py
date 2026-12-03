"""Light log-OLS accessors keep the accepted point instead of fitting again."""

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.interface import fe_light


def _frame():
    rng = np.random.default_rng(290180)
    n = 480
    a = np.tile(np.arange(12), 40)
    b = np.repeat(np.arange(10), 48)
    x, z = rng.normal(size=(2, n))
    frame = pd.DataFrame({
        "a": a, "b": b, "c": (a + b) % 3,
        "h": np.where((np.arange(n) // 12) % 2, "right", "left"),
        "x": x, "z": z,
        "y": np.exp(.1*x - .08*z + .12*np.sin(a) + .07*np.cos(b)
                    + rng.normal(scale=.05, size=n)),
    })
    # Removing the original first level changes the surviving code map.
    first = frame.iloc[[0]].assign(a=999, b=999, c=999, h="singleton")
    frame = pd.concat([first, frame], ignore_index=True)
    frame.index = pd.Index(np.arange(len(frame)) // 2, name="original")
    return frame


def _no_refit(*_args, **_kwargs):
    pytest.fail("an accessor started another fit or normalization")


@pytest.mark.parametrize("certification", ["full", "convergence"])
def test_retained_log_index_and_discarded_inference(monkeypatch, certification):
    frame = _frame()
    fit = pm.logols(
        "y ~ x + z | a^h + b", frame, vcov={"cluster": ["a^h", "b"], "multiway": "ddg"},
        keep_influence=False, certification=certification,
    )
    assert fit.success
    assert isinstance(fit._fe, fe_light.LightLogBackend)
    monkeypatch.setattr(fit._fe, "_exact_call", _no_refit)
    kept = frame.iloc[fit.sample.positions]
    changed = kept.assign(x=kept.x + .25)
    index = fit._fe._core.fitted_index
    estimate = fit.coef()["x"]
    predicted = fit.predict(changed)
    np.testing.assert_allclose(predicted, np.exp(index + .25 * estimate), rtol=1e-13)
    np.testing.assert_allclose(fit.predict(type="residual"), np.log(kept.y) - index)
    assert predicted.index.equals(kept.index)
    assert predicted.attrs["counterfactual"]

    # The explicit preset has the same values as the omitted fit-time convention.
    equivalent = {"cluster": ["a^h", "b"], "multiway": "ddg", "ssc": "stata"}
    pd.testing.assert_frame_equal(fit.vcov(equivalent), fit.vcov())
    pd.testing.assert_frame_equal(fit.with_vcov(equivalent).vcov(), fit.vcov())
    with pytest.raises(pm.SpecificationError) as error:
        fit.vcov({"cluster": "b"})
    assert error.value.identifier == "specification.influence_discarded"
    assert not fit._fe._exact_box


def test_retained_influence_answers_explicit_cluster_adjustments(monkeypatch):
    frame = _frame().assign(single_cluster=0)
    fit = pm.logols(
        "y ~ x + z | a^h + b", frame, vcov="HC0", ssc="none",
        retain="single_cluster", keep_influence=True,
    )
    assert fit.success
    assert isinstance(fit._fe, fe_light.LightLogBackend)
    assert fit._fe._core.rows is not None
    monkeypatch.setattr(fit._fe, "_exact", _no_refit)
    monkeypatch.setattr(fit._fe, "_exact_call", _no_refit)

    reference = fit.vcov({"cluster": "b"})
    request = {"cluster": "b", "adjustment": "none"}
    for actual in (fit.vcov(request), fit.with_vcov(request).vcov()):
        pd.testing.assert_frame_equal(actual, reference, check_exact=True)
        assert actual.attrs == reference.attrs

    for bread, refusal in (
        ("observed", "the current retained joint point and rank are unavailable"),
        ("expected", "observed PPML bread required"),
    ):
        with pytest.raises(pm.SpecificationError, match=refusal) as error:
            fit.vcov({"cluster": "b", "adjustment": "wz", "bread": bread})
        assert error.value.identifier == "specification.unsupported_inference"
    with pytest.raises(pm.SpecificationError) as error:
        fit.vcov({"cluster": "missing", "adjustment": "wz", "bread": "expected"})
    assert error.value.identifier == "specification.cluster_not_retained"
    with pytest.raises(pm.SpecificationError, match="at least two clusters") as error:
        fit.vcov({"cluster": "single_cluster", "adjustment": "none"})
    assert error.value.identifier == "specification.invalid_value"
    assert not fit._fe._exact_box


@pytest.mark.parametrize("terms", ["a + b", "b + a", "a + b + c", "a^h + b"])
@pytest.mark.parametrize("keep", [False, True])
def test_accessors_reuse_the_selected_point_and_original_level_map(monkeypatch, terms, keep):
    frame = _frame()
    formula = "y ~ x + z | " + terms
    options = {"vcov": "HC0", "ssc": "none", "keep_influence": keep}
    reference = pm.logols(
        formula, frame.assign(zero=0.), offset="zero", certification="full", **options,
    )
    fit = pm.logols(formula, frame, **options)
    assert fit.success and reference.success
    assert isinstance(fit._fe, fe_light.LightLogBackend)
    assert not fit._fe._exact_box
    fitted = fit.predict()
    covariance = fit.vcov()
    kept = frame.iloc[fit.sample.positions].copy()
    assert 999 not in kept.a.to_numpy()
    monkeypatch.setattr(fit._fe, "_exact_call", _no_refit)
    monkeypatch.setattr(fe_light, "_normalize_with_plan", _no_refit)

    effects = fit.fixef()
    for name, expected in reference.fixef().items():
        pd.testing.assert_index_equal(effects[name].index, expected.index)
        np.testing.assert_allclose(effects[name], expected, rtol=1e-7, atol=1e-7)
    rebuilt = kept[["x", "z"]].to_numpy() @ fit.coef().to_numpy()
    for name, values in effects.items():
        keys = (kept[name] if "^" not in name else
                pd.Series(list(zip(*(kept[c] for c in name.split("^")), strict=True))))
        rebuilt += keys.map(values).to_numpy()
    np.testing.assert_allclose(rebuilt, np.log(fitted), rtol=0., atol=1e-10)
    replayed = fit.predict(kept)
    np.testing.assert_array_equal(replayed, fitted)
    assert replayed.index.equals(fitted.index) and replayed.attrs["counterfactual"]
    changed = kept[["x", "z"]].assign(x=kept.x + .3)
    np.testing.assert_allclose(fit.predict(changed), fitted*np.exp(.3*fit.coef()["x"]), rtol=1e-13)
    residual = fit.predict(type="residual")
    np.testing.assert_allclose(residual, np.log(kept.y.to_numpy()) - np.log(fitted.to_numpy()),
                               rtol=0., atol=1e-14)
    residual.iloc[:] = 123.
    next(iter(effects.values())).iloc[:] = 456.
    np.testing.assert_allclose(fit.predict(type="residual"), np.log(kept.y) - np.log(fitted), atol=1e-14)
    for name, value in fit.predict(type="fixed_effects").items():
        pd.testing.assert_series_equal(value, fit.fixef()[name])
    pd.testing.assert_frame_equal(fit.vcov(), covariance)
    assert not fit._fe._exact_box
    with pytest.raises(pm.SpecificationError, match="fitted identifiers"):
        fit.predict(kept.assign(b=-1))
    with pytest.raises(pm.SpecificationError, match="retained index"):
        fit.predict(changed.iloc[::-1])


def test_interaction_labels_keep_each_components_first_surviving_representative(monkeypatch):
    rng = np.random.default_rng(180)
    frame = pd.DataFrame({
        "a": pd.Series([1, True, 2, 2]*50, dtype=object),
        "h": ["A", "B", "A", "B"]*50,
        "b": np.repeat(np.arange(10), 20),
        "x": rng.normal(size=200),
        "y": np.exp(rng.normal(scale=.1, size=200)),
    })
    fit = pm.logols("y ~ x | a^h + b", frame, ssc="none")
    assert fit.success and isinstance(fit._fe, fe_light.LightLogBackend)
    monkeypatch.setattr(fit._fe, "_exact_call", _no_refit)
    frame["a"] = "changed after fitting"
    values = fit.fixef()["a^h"]
    assert list(values.index) == [(1, "A"), (1, "B"), (2, "A"), (2, "B")]
    assert all(type(key[0]) is int for key in values.index)


def test_prediction_binds_only_supplied_groups_after_validating_the_frame(monkeypatch):
    frame = _frame()
    fit = pm.logols("y ~ x + z | a + b + c", frame, vcov="HC0", ssc="none")
    assert fit.success and isinstance(fit._fe, fe_light.LightLogBackend)
    kept = frame.iloc[fit.sample.positions]
    monkeypatch.setattr(fit._fe, "_exact_call", _no_refit)
    original = fe_light.first_rows
    calls = []

    def heads(codes):
        calls.append(codes)
        return original(codes)

    monkeypatch.setattr(fe_light, "first_rows", heads)
    fit.predict(kept[["x", "z"]])
    assert not calls
    invalid = kept.copy()
    invalid.index = np.arange(len(kept)) + 1000
    with pytest.raises(pm.SpecificationError, match="retained index"):
        fit.predict(invalid)
    assert not calls
    fit.predict(kept[["x", "z", "b"]])
    assert len(calls) == 1
    assert calls[0] is fit._fe._core.effects.grouping.blocks[1].codes
    fit.predict(kept[["x", "z", "b"]])
    assert len(calls) == 1


def test_counterfactual_replays_the_learned_transform_and_omitted_slope(monkeypatch):
    frame = _frame()
    with pytest.warns(pm.CoverageWarning, match="omitted"):
        fit = pm.logols("y ~ center(x) + z + I(2*z) | a + b", frame, ssc="none")
    assert fit.success and isinstance(fit._fe, fe_light.LightLogBackend)
    monkeypatch.setattr(fit._fe, "_exact_call", _no_refit)
    kept = frame.iloc[fit.sample.positions]
    changed = kept[["x", "z"]].assign(x=kept.x + .25)
    np.testing.assert_allclose(
        fit.predict(changed), fit.predict()*np.exp(.25*fit.coef()["center(x)"]), rtol=1e-13,
    )
    pd.testing.assert_series_equal(fit.with_vcov("HC0").predict(), fit.predict())


def test_disconnected_multiway_effects_preserve_the_public_reporting_gauge(monkeypatch):
    frame = _frame()
    component = frame.a >= 6
    frame["b"] += 100*component
    frame["c"] += 100*component
    formula = "y ~ x + z | b + c + a"
    reference = pm.logols(formula, frame.assign(o=0.), offset="o", vcov="HC0", ssc="none")
    fit = pm.logols(formula, frame, vcov="HC0", ssc="none")
    assert fit.success and reference.success
    assert isinstance(fit._fe, fe_light.LightLogBackend)
    monkeypatch.setattr(fit._fe, "_exact_call", _no_refit)
    for name, expected in reference.fixef().items():
        actual = fit.fixef()[name]
        pd.testing.assert_index_equal(actual.index, expected.index)
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)


def test_predictions_near_the_normal_range_use_the_original_checked_index(monkeypatch):
    frame = _frame()
    frame["y"] *= np.exp(-720.)
    fit = pm.logols("y ~ x + z | a + b", frame, ssc="none")
    assert fit.success and isinstance(fit._fe, fe_light.LightLogBackend)
    monkeypatch.setattr(fit._fe, "_exact_call", _no_refit)
    predicted = fit.predict()
    assert (predicted > 0.).all()
    assert (predicted < np.finfo(float).tiny).all()
    np.testing.assert_array_equal(predicted, np.exp(fit._fe._core.fitted_index))
