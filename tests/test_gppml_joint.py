"""Public joint G-PPML routing, stage accounting and fixed-power parity."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.interface import fe_dispatch
from powermean.solve import gppml_variance

PANELS = Path(__file__).with_name("fixtures") / "gppml-stata" / "panels"
JOINT = "y ~ x | oi + dj + pair"
OPTIONS = {"vcov": {"cluster": "pair"}, "bread": "expected", "ssc": "stata"}


def _fit(call, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = call(**options)
    return fit, [(note.category, str(note.message)) for note in caught]


def _parity(adaptive, fixed):
    warm, warm_warnings = adaptive
    cold, cold_warnings = fixed
    assert warm.success
    assert cold.success
    assert warm.provenance.status == cold.provenance.status
    assert warm_warnings == cold_warnings
    np.testing.assert_array_equal(warm.sample.positions, cold.sample.positions)
    np.testing.assert_allclose(warm.coef(), cold.coef(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(warm.se(), cold.se(), rtol=0, atol=1e-5)
    return warm


def test_no_fe_reuses_the_prepared_model():
    frame = pd.read_csv(PANELS / "nofe_1.csv")
    call = pm.prepare("y ~ x1 + x2", frame).fit
    options = {"vcov": "robust", "bread": "expected", "ssc": "stata"}
    adaptive = _fit(call, variance=pm.GPPML(), **options)
    stage = adaptive[0].provenance.gppml
    assert stage["pilot_tau"] == 1.0
    assert stage["tau"] == pytest.approx(1.425036471597229, abs=1e-3)
    assert stage["variance_steps"] == 4
    warm = _parity(adaptive, _fit(call, tau=stage["tau"], **options))
    assert warm.provenance.to_dict()["gppml"]["scale"] > 0.0


@pytest.mark.parametrize("analysis", ["light", "exact"])
def test_real_below_one_uses_admitted_pilot(analysis):
    frame = pd.read_csv(PANELS / "wz1_01.csv")

    def call(**options):
        return pm.fit(JOINT, frame, sample_analysis=analysis, **OPTIONS, **options)

    adaptive = _fit(call, variance=pm.GPPML())
    stage = adaptive[0].provenance.gppml
    assert stage["tau"] == pytest.approx(0.23474696872609821, abs=1e-3)
    warm = _parity(adaptive, _fit(call, tau=stage["tau"]))
    trace = warm.provenance.trace
    assert trace["initializer"] == "variance_pilot"
    assert trace["initializer_variance"] == 1.0
    assert trace["initializer_converged"]


def test_above_two_enters_the_target_from_the_full_pilot(monkeypatch):
    frame = pd.read_csv(PANELS / "wz1_01.csv")
    observed = []
    estimator = fe_dispatch.cvmrtest

    def force_target(*args):
        found = estimator(*args)
        observed.append(found)
        return {**found, "lam": 2.1}

    monkeypatch.setattr(fe_dispatch, "cvmrtest", force_target)
    call = pm.prepare(JOINT, frame).fit
    warm = _parity(
        _fit(call, variance=pm.GPPML(), **OPTIONS),
        _fit(call, tau=2.1, **OPTIONS),
    )
    assert len(observed) == 1
    trace = warm.provenance.trace
    assert trace["initializer"] == "variance_pilot"
    assert trace["initializer_variance"] == 1.0
    assert trace["initializer_gap"] <= 1e-8
    assert trace["stages"] == (2.1,)


def test_index_pilot_with_exposure_and_user_start():
    frame = pd.read_csv(PANELS / "wz4_01.csv")
    frame["xposure"] = 1.0 + 0.01 * np.linspace(0, 1, len(frame))
    call = pm.prepare(JOINT, frame, exposure="xposure").fit
    options = {**OPTIONS, "start": [0.1], "solver_options": {"absorbed": "index"}}
    adaptive = _fit(call, variance=pm.GPPML(pilot_tau=1.5), **options)
    stage = adaptive[0].provenance.gppml
    assert stage["pilot_tau"] == 1.5
    assert stage["tau"] == pytest.approx(2.2672320046373073, abs=1e-7)
    warm = _parity(adaptive, _fit(call, tau=stage["tau"], **options))
    trace = warm.provenance.trace
    assert trace["organization"] == "index"
    assert trace["initializer_variance"] == 1.5
    assert trace["stages"] == (stage["tau"],)


def test_full_final_certificate_matches_fixed_control():
    frame = pd.read_csv(PANELS / "wz4_01.csv")
    call = pm.prepare(JOINT, frame).fit
    options = {**OPTIONS, "certification": "full"}
    adaptive = _fit(call, variance=pm.GPPML(), **options)
    stage = adaptive[0].provenance.gppml
    warm = _parity(adaptive, _fit(call, tau=stage["tau"], **options))
    assert warm.provenance.certified
    assert warm.certificate is not None


def test_pilot_refusal_withholds_the_variance(monkeypatch):
    frame = pd.read_csv(PANELS / "wz1_01.csv")

    def unreachable(*_):
        pytest.fail("the variance stage ran after a refused pilot")

    monkeypatch.setattr(fe_dispatch, "cvmrtest", unreachable)
    fit = pm.fit(
        JOINT,
        frame,
        variance=pm.GPPML(),
        on_failure="return",
        solver_options={"max_iter": 1},
        **OPTIONS,
    )
    assert not fit.success
    assert fit.provenance.gppml["tau"] is None
    assert not fit.provenance.gppml["variance_converged"]


@pytest.mark.parametrize("analysis", ["light", "exact"])
@pytest.mark.parametrize("prepared", [False, True])
def test_gamma_pilot_rebinds_fresh_exterior_sample(analysis, prepared):
    frame = pd.read_csv(PANELS / "wz1_01.csv")

    def direct(**options):
        return pm.fit(JOINT, frame, **options)

    call = pm.prepare(JOINT, frame).fit if prepared else direct
    kwargs = {**OPTIONS, "sample_analysis": analysis}
    adaptive = _fit(call, variance=pm.GPPML(pilot_tau=2), **kwargs)
    stage = adaptive[0].provenance.gppml
    assert stage["tau"] < 1.0
    warm = _parity(adaptive, _fit(call, tau=stage["tau"], **kwargs))
    assert warm.provenance.trace["initializer"] == "variance_pilot"
    assert warm.provenance.trace["initializer_variance"] == 2.0
    assert warm.provenance.trace["stages"] == (stage["tau"],)


@pytest.mark.parametrize("prepared", [False, True])
def test_frequency_counts_match_literal_replication(prepared):
    frame = pd.DataFrame(
        {
            "y": [0.5, 1, 1.5, 1.5, 2, 2.5],
            "x": [0, 0, 0, 1, 1, 1],
            "n": [1, 2, 1, 1, 1, 1],
        }
    )
    expanded = frame.loc[frame.index.repeat(frame.n)].reset_index(drop=True)
    weights = {"weights": "n", "weight_type": "frequency"}
    if prepared:
        fit = pm.prepare("y ~ x", frame, **weights).fit
    else:

        def fit(**options):
            return pm.fit("y ~ x", frame, **weights, **options)

    with pytest.warns(pm.CoverageWarning, match="finite root is not characterized"):
        weighted = fit(variance=pm.GPPML())
    with pytest.warns(pm.CoverageWarning, match="finite root is not characterized"):
        repeated = pm.fit("y ~ x", expanded, variance=pm.GPPML())
    a, b = weighted.provenance.gppml, repeated.provenance.gppml
    assert a["pilot_rows"] == 6
    assert a["pilot_effective_n"] == b["pilot_effective_n"] == 7
    assert a["tau"] == pytest.approx(np.log2(4 / 3), abs=1e-7)
    assert a["tau"] == pytest.approx(b["tau"], abs=1e-9)
    assert a["scale"] == pytest.approx(b["scale"], abs=1e-9)
    assert a["variance_steps"] == b["variance_steps"]
    np.testing.assert_allclose(weighted.coef(), repeated.coef(), atol=1e-5, rtol=0)
    np.testing.assert_allclose(weighted.se(), repeated.se(), atol=1e-5, rtol=0)


@pytest.mark.parametrize("kind", ["analytic", "probability"])
def test_gppml_names_unsupported_weight_kinds(kind):
    frame = pd.DataFrame({"y": [1.0, 2.0], "x": [0, 1], "n": [1, 2]})
    with pytest.raises(
        pm.SpecificationError, match=f"GPPML with {kind} weights"
    ) as caught:
        pm.fit("y ~ x", frame, weights="n", weight_type=kind, variance=pm.GPPML())
    assert caught.value.identifier == "specification.unimplemented"


def test_exterior_handover_reports_genuine_sample_change(monkeypatch):
    frame = pd.read_csv(PANELS / "wz1_01.csv")
    frame["indicator"] = 0.0
    zeros = frame.groupby("pair").head(1).index[:8]
    frame.loc[zeros, "y"] = 0.0
    frame.loc[zeros, "indicator"] = 1.0
    estimator = fe_dispatch.cvmrtest

    def exterior(*args):
        return {**estimator(*args), "lam": 0.5}

    monkeypatch.setattr(fe_dispatch, "cvmrtest", exterior)
    formula = "y ~ x + indicator | oi + dj + pair"
    options = {"variance": pm.GPPML(), "sample_analysis": "exact"}
    fit = pm.fit(formula, frame, on_failure="return", **options)
    assert fit.provenance.status == "pilot_handover_failed"
    assert not fit.success
    stage = fit.provenance.gppml
    assert stage["pilot_rows"] == 784
    assert stage["tau"] == 0.5
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(frame)))
    with pytest.raises(pm.ConvergenceError) as caught:
        pm.fit(formula, frame, **options)
    assert caught.value.status == "pilot_handover_failed"


@pytest.mark.parametrize(
    ("formula", "outcomes"),
    [
        ("y ~ x", [0.0, 1.0, 1.0, 2.0]),
        ("y ~ x | group", [0.25, 0.75, 1.25, 1.75]),
    ],
    ids=["ordinary", "joint-fe"],
)
@pytest.mark.parametrize("prepared", [False, True])
def test_unidentified_power_preserves_completed_pilot(
    formula, outcomes, prepared, monkeypatch
):
    frame = pd.DataFrame(
        {
            "y": outcomes * 2,
            "x": [0] * 4 + [1] * 4,
            "group": [0, 1, 1, 0] * 2,
        }
    )

    def unavailable(*args, **kwargs):
        pytest.fail("GMM must not run for an exactly constant pilot mean")

    def direct(**options):
        return pm.fit(formula, frame, **options)

    monkeypatch.setattr(gppml_variance, "_minimize", unavailable)
    call = pm.prepare(formula, frame).fit if prepared else direct
    fit = call(variance=pm.GPPML(), on_failure="return")
    assert fit.provenance.status == "variance_unidentified"
    assert not fit.success
    assert fit.certificate is None
    np.testing.assert_array_equal(fit.sample.positions, np.arange(8))
    stage = fit.provenance.gppml
    assert stage["pilot_status"] == "native_stop"
    assert stage["pilot_rows"] == stage["pilot_effective_n"] == 8
    assert stage["variance_status"] == "variance_unidentified"
    assert stage["variance_steps"] == 0
    assert stage["tau"] is stage["scale"] is None
    assert not stage["variance_converged"]
    assert "final_seconds" not in stage
    for access in (fit.coef, fit.vcov, fit.predict):
        with pytest.raises(pm.ConvergenceError) as withheld:
            access()
        assert withheld.value.status == "variance_unidentified"
    with pytest.raises(
        pm.ConvergenceError, match="unidentified with constant pilot means"
    ) as caught:
        call(variance=pm.GPPML(), on_failure="raise")
    assert caught.value.status == "variance_unidentified"
    assert caught.value.last_state == stage


def test_distinct_pilot_means_run_gmm_after_float_conversion(monkeypatch):
    means = np.array([2.0, np.nextafter(2.0, np.inf)])
    ran = []

    def minimize(weight, theta, instruments, squared_residual, log_mean, *, count):
        assert log_mean[0] == log_mean[1]
        ran.append(count)
        return theta, 0.0, squared_residual

    monkeypatch.setattr(gppml_variance, "_minimize", minimize)
    gppml_variance.cvmrtest(np.array([1.0, 3.0]), means, [0, 1], gmmtype="onestep")
    assert ran == [2]
