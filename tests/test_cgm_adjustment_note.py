"""Signed multiway covariance adjustment notes and end-to-end PSD rules (#28)."""

from __future__ import annotations

import warnings
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.inference import absorbed_constant, bread
from powermean.inference.absorbed_constant import ConstantRow, constant_influence
from powermean.inference.psd import FIXEST_TOL, Sequence, adjust_psd
from powermean.model.variance import FloatArray
from powermean.results import absorbed_geometry
from powermean.results.retained_inference import psd_note
from powermean.solve.absorbed_certificate_block import BlockFactor, block_factorized
from powermean.solve.absorbed_certificate_geometry import hessian


def _indefinite_multiway_frame() -> pd.DataFrame:
    """Construct a 2x2 cluster panel whose raw CGM covariance is indefinite."""
    # Opposite within-cell residual signs make V_a + V_b - V_{a^b} indefinite.
    rows = [
        (0, 0, -1.0, 8.0),
        (0, 0, 1.0, 2.0),
        (0, 1, -1.0, 2.0),
        (0, 1, 1.0, 8.0),
        (1, 0, -1.0, 2.0),
        (1, 0, 1.0, 8.0),
        (1, 1, -1.0, 8.0),
        (1, 1, 1.0, 2.0),
        (2, 2, -0.5, 4.1),
        (2, 2, 0.5, 3.9),
    ]
    return pd.DataFrame(rows, columns=["a", "b", "x", "y"])


@pytest.mark.parametrize(
    ("sequence", "reference"),
    [("modern", "reghdfe"), ("legacy", "ppmlhdfe"), ("fixest", "fixest")],
)
def test_covariance_adjustment_note_names_the_sequence(
    sequence: Sequence, reference: str
) -> None:
    raw = np.array([[-1.0, 2.0], [2.0, -1.0]])
    adjustment = adjust_psd(raw, intercept=0, scales=np.ones(2), sequence=sequence)

    assert adjustment.active
    assert adjustment.final_indefinite is (sequence == "modern")
    assert psd_note(adjustment, "ppmlhdfe")["reference"] == reference


def test_modern_legacy_fixest_and_raw_multiway_end_to_end() -> None:
    df = _indefinite_multiway_frame()
    base = pm.prepare("y ~ 1 + x", df, cluster="a + b").fit(vcov="robust")

    # Raw signed multiway covariance has a negative slope variance -> NaN SE in view,
    # and convergence.unusable_covariance if requested at fit time.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        raw_view = base.with_vcov({"cluster": "a + b", "psd": "none"}, ssc="none")
    raw_vcov = raw_view.vcov().to_numpy()
    assert np.min(np.linalg.eigvalsh(raw_vcov)) < -1e-4
    np.testing.assert_allclose(base.coef(), raw_view.coef(), rtol=0, atol=0)
    assert bool(np.isnan(raw_view.se()).any())

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with pytest.raises(pm.ConvergenceError) as exc_info:
            pm.ppml(
                "y ~ 1 + x",
                df,
                vcov={"cluster": "a + b", "psd": "none"},
                ssc="none",
            )
    assert exc_info.value.identifier == "convergence.unusable_covariance"
    assert "'x'" in str(exc_info.value)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        refused = pm.ppml(
            "y ~ 1 + x", df, vcov={"cluster": "a + b", "psd": "none"},
            ssc="none", on_failure="return",
        )
    assert not refused.success and refused.certificate is None
    assert refused.provenance.convergence["unusable_coefficients"] == ("x",)
    with pytest.raises(pm.ConvergenceError) as withheld:
        refused.se()
    assert withheld.value.identifier == "convergence.unusable_covariance"


    # Explicit psd="cgm" under ssc="none", ssc="regression", and custom pm.ssc
    # select the modern reghdfe sequence and name reghdfe in covariance.psd_adjusted.
    custom = pm.ssc(
        robust="none",
        cluster="none",
        cluster_count="min",
        reference="normal",
        psd="cgm",
    )
    for ssc_arg in ("none", "regression", custom):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mat = base.vcov({"cluster": "a + b", "psd": "cgm"}, ssc=ssc_arg)
        cov_warns = [
            item.message
            for item in caught
            if isinstance(item.message, pm.CovarianceWarning)
        ]
        adjusted = [w for w in cov_warns if w.identifier == "covariance.psd_adjusted"]
        assert len(adjusted) == 1
        assert "as reghdfe does" in str(adjusted[0])
        assert np.all(np.diag(mat.to_numpy()) >= 0.0)

    # Legacy ssc="stata" clips the full standardized matrix and names ppmlhdfe.
    with warnings.catch_warnings(record=True) as caught_stata:
        warnings.simplefilter("always")
        stata_mat = base.vcov({"cluster": "a + b", "psd": "cgm"}, ssc="stata")
    stata_adj = [
        item.message
        for item in caught_stata
        if isinstance(item.message, pm.CovarianceWarning)
        and item.message.identifier == "covariance.psd_adjusted"
    ]
    assert len(stata_adj) == 1
    assert "as ppmlhdfe does" in str(stata_adj[0])
    assert np.min(np.linalg.eigvalsh(stata_mat.to_numpy())) >= -1e-14

    # psd="fixest" floors eigenvalues below 1e-12 directly on the reported matrix.
    with warnings.catch_warnings(record=True) as caught_fixest:
        warnings.simplefilter("always")
        adjusted_view = base.with_vcov({"cluster": "a + b", "psd": "fixest"}, ssc="none")
        fixest_mat = adjusted_view.vcov()
    fixest_adj = [
        item.message
        for item in caught_fixest
        if isinstance(item.message, pm.CovarianceWarning)
        and item.message.identifier == "covariance.psd_adjusted"
    ]
    assert len(fixest_adj) == 1
    assert "as fixest does" in str(fixest_adj[0])
    assert np.min(np.linalg.eigvalsh(fixest_mat.to_numpy())) >= FIXEST_TOL * 0.999

    table = pm.etable(base, adjusted_view, names=("Base", "Adjusted"))
    assert (
        "Multiway covariance eigenvalues were adjusted under the fixest rule in Adjusted."
        in table.notes
    )


def test_absorbed_fe_multiway_psd_notes_name_sequence() -> None:
    df = _indefinite_multiway_frame()
    df["fe"] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    fit = pm.ppml("y ~ x | fe", df, vcov="robust", retain=("a", "b"))

    with warnings.catch_warnings(record=True) as caught_modern:
        warnings.simplefilter("always")
        fit.vcov({"cluster": "a + b", "psd": "cgm", "ssc": "regression"})
    modern_adj = [
        item.message
        for item in caught_modern
        if isinstance(item.message, pm.CovarianceWarning)
        and item.message.identifier == "covariance.psd_adjusted"
    ]
    assert len(modern_adj) == 1
    assert "as reghdfe does" in str(modern_adj[0])

    with warnings.catch_warnings(record=True) as caught_legacy:
        warnings.simplefilter("always")
        fit.vcov({"cluster": "a + b", "psd": "cgm", "ssc": "stata"})
    legacy_adj = [
        item.message
        for item in caught_legacy
        if isinstance(item.message, pm.CovarianceWarning)
        and item.message.identifier == "covariance.psd_adjusted"
    ]
    assert len(legacy_adj) == 1
    assert "as ppmlhdfe does" in str(legacy_adj[0])


def _independent_constant(*args: Any, **kwargs: Any) -> ConstantRow:
    if kwargs.get("slope_factor") is not None:
        raise FloatingPointError("use the independent constant at the reporting step")
    return constant_influence(*args, **kwargs)


@pytest.mark.parametrize("route", ["shared", "pivoted", "deferred"])
def test_retained_expected_cgm_uses_one_assembly(
    monkeypatch: pytest.MonkeyPatch,
    route: str,
) -> None:
    monkeypatch.setattr(absorbed_constant, "_expected_slope_rows", lambda *_: None)
    df = _indefinite_multiway_frame()
    df["fe"] = np.arange(len(df)) % 2
    fit = pm.fit("y ~ x | fe", df, certification="full", tau=1.5, vcov="robust", retain=("a", "b"))
    request = {"cluster": "a + b", "psd": "cgm", "ssc": "stata", "bread": "expected"}

    if route == "pivoted":
        recover, refine = BlockFactor._recovered, BlockFactor._refined

        def recover_slopes(
            factor: BlockFactor, rhs: FloatArray, trans: str
        ) -> tuple[FloatArray, float]:
            result, ratio = recover(factor, rhs, trans)
            return result, np.inf if rhs.ndim == 2 else ratio

        def decline_refinement(
            factor: BlockFactor, rhs: FloatArray, values: FloatArray, trans: str
        ) -> FloatArray | None:
            return None if rhs.ndim == 2 else refine(factor, rhs, values, trans)

        monkeypatch.setattr(BlockFactor, "_recovered", recover_slopes)
        monkeypatch.setattr(BlockFactor, "_refined", decline_refinement)

    with (
        patch.object(absorbed_constant, "constant_influence", _independent_constant),
        pytest.warns(pm.CovarianceWarning, match="ppmlhdfe"),
    ):
        expected = fit.vcov(request)
    if route == "deferred":
        monkeypatch.setattr(
            absorbed_constant, "constant_influence", _independent_constant
        )

    inputs = absorbed_geometry.ExpectedInformationInputs
    with (
        patch.object(
            inputs,
            "expected_curvature",
            autospec=True,
            side_effect=inputs.expected_curvature,
        ) as curvatures,
        patch.object(
            absorbed_geometry,
            "assemble_hessian",
            wraps=hessian,
        ) as matrices,
        patch.object(bread, "block_factorized", wraps=block_factorized) as slopes,
        patch.object(
            absorbed_constant,
            "block_factorized",
            wraps=block_factorized,
        ) as constants,
        pytest.warns(pm.CovarianceWarning, match="ppmlhdfe"),
    ):
        found = fit.with_vcov(request).vcov()
    np.testing.assert_array_equal(found.to_numpy(), expected.to_numpy())
    assert curvatures.call_count == matrices.call_count == slopes.call_count == 1
    assert constants.call_count == (0 if route == "shared" else 1)


@pytest.mark.parametrize("deferred", [False, True])
def test_initial_expected_cgm_reuses_its_slope_factor(
    monkeypatch: pytest.MonkeyPatch, deferred: bool
) -> None:
    monkeypatch.setattr(absorbed_constant, "_expected_slope_rows", lambda *_: None)
    df = _indefinite_multiway_frame()
    df["fe"] = np.arange(len(df)) % 2

    def fit_covariance() -> FloatArray:
        fit = pm.fit(
            "y ~ x | fe",
            df,
            certification="full",
            tau=1.5,
            bread="expected",
            ssc="stata",
            vcov={"cluster": "a + b", "psd": "cgm"},
        )
        return fit.vcov().to_numpy()

    with (
        patch.object(absorbed_constant, "constant_influence", _independent_constant),
        pytest.warns(pm.CovarianceWarning, match="ppmlhdfe"),
    ):
        expected = fit_covariance()
    if deferred:
        monkeypatch.setattr(
            absorbed_constant, "constant_influence", _independent_constant
        )

    with (
        patch.object(bread, "block_factorized", wraps=block_factorized) as slopes,
        patch.object(
            absorbed_constant, "block_factorized", wraps=block_factorized
        ) as constants,
        pytest.warns(pm.CovarianceWarning, match="ppmlhdfe"),
    ):
        found = fit_covariance()
    np.testing.assert_array_equal(found, expected)
    assert slopes.call_count > 0
    assert constants.call_count == (slopes.call_count if deferred else 0)


def test_expected_cgm_absorbs_slopes_in_fit_and_retained_covariance() -> None:
    data = _indefinite_multiway_frame()
    data["fe"] = np.arange(len(data)) % 2
    request = {"cluster": "a + b", "psd": "cgm", "ssc": "stata", "bread": "expected"}

    def fit() -> pm.FitResult:
        return pm.fit(
            "y ~ x | fe",
            data,
            certification="full",
            tau=1.5,
            bread="expected",
            ssc="stata",
            vcov={"cluster": "a + b", "psd": "cgm"},
            keep_influence=True,
        )

    # An allocation failure in the optional projection enters the original
    # covariance path, with the same reporting constant and PSD convention.
    weights = absorbed_geometry.ExpectedInformationInputs
    with (
        patch.object(bread, "absorb", side_effect=MemoryError),
        pytest.warns(pm.CovarianceWarning, match="ppmlhdfe"),
    ):
        reference = fit()

    with (
        patch.object(
            absorbed_constant,
            "_expected_slope_rows",
            wraps=absorbed_constant._expected_slope_rows,
        ) as within,
        patch.object(bread, "block_factorized", wraps=block_factorized) as factored,
        pytest.warns(pm.CovarianceWarning, match="ppmlhdfe"),
    ):
        fitted = fit()
    assert within.call_count > 0
    assert factored.call_count == 0
    np.testing.assert_array_equal(reference.sample.positions, fitted.sample.positions)
    np.testing.assert_allclose(reference.coef(), fitted.coef(), atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(reference.vcov(), fitted.vcov(), atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(
        reference.predict(), fitted.predict(), atol=1e-12, rtol=1e-10
    )
    assert reference.provenance.status == fitted.provenance.status

    # Start with robust covariance so a retained cluster request performs
    # fresh expected-bread work instead of reusing the initial covariance.
    robust = pm.fit(
        "y ~ x | fe",
        data,
        certification="full",
        tau=1.5,
        vcov="robust",
        retain=("a", "b"),
        keep_influence=True,
    )
    with (
        patch.object(weights, "_assembly", side_effect=AssertionError),
        patch.object(bread, "block_factorized", wraps=block_factorized) as factored,
        pytest.warns(pm.CovarianceWarning, match="ppmlhdfe"),
    ):
        retained = robust.with_vcov(request).vcov()
    assert factored.call_count == 0
    np.testing.assert_allclose(reference.vcov(), retained, atol=1e-12, rtol=1e-10)
