import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.describe import numeric
from powermean.errors import SampleError, SpecificationError


def _direct_contrast(y, d, w, order, level):
    """Independent row scores for the unclustered Stata convention."""
    means = []
    scores = []
    for arm in (0, 1):
        inside = d == arm
        z = np.log(y[inside]) if order == 0 else y[inside] ** order
        q = w[inside] / w[inside].sum()
        mean = q @ z
        means.append(mean)
        scores.append(q * (z - mean) if order == 0 else q * (z - mean) / (order * mean))
    m0, m1 = means
    ratio = m1 - m0 if order == 0 else math.log(m1 / m0) / order
    n = len(y)
    se = math.sqrt(n / (n - 1)) * math.hypot(*scores[0], *scores[1])
    half = NormalDist().inv_cdf((1 + level) / 2) * se
    return means, [
        math.expm1(ratio),
        math.expm1(ratio - half),
        math.expm1(ratio + half),
    ]


def test_two_panels_reuse_transformed_moments_and_export_their_intervals():
    data = pd.DataFrame(
        {
            "y": [0, 1, 4, 9, 0, 4, 9, 16],
            "d": [0, 0, 0, 0, 1, 1, 1, 1],
            "w": [1, 2, 3, 1, 2, 1, 1, 2],
        }
    )
    orders = (1.0, 0.5, 0.0, -1.0)
    table = pm.outcome_table(
        data, "y", "d", orders=orders, positive_only=True, weights="w", level=0.9
    )
    frame = table.to_frame()
    assert frame.index.tolist() == [("y", order) for order in orders]
    for order in orders:
        row = frame.loc[("y", order)]
        for panel in ("all", "positive"):
            means = [f"{panel}_mean[{arm}]" for arm in (0, 1)]
            summary = [
                f"{panel}_{field}[1]" for field in ("estimate", "conf_low", "conf_high")
            ]
            if panel == "all" and order <= 0:
                assert row[means + summary].isna().all()
                continue
            sample = data if panel == "all" else data[data.y > 0]
            expected_means, expected_summary = _direct_contrast(
                sample.y.to_numpy(),
                sample.d.to_numpy(),
                sample.w.to_numpy(),
                order,
                0.9,
            )
            np.testing.assert_allclose(
                row[means].astype(float), expected_means, rtol=2e-14
            )
            np.testing.assert_allclose(
                row[summary].astype(float), expected_summary, rtol=2e-14
            )
        selected = "all" if order > 0 else "positive"
        assert row["rows"] == selected
        assert row["estimate[1]"] == row[f"{selected}_estimate[1]"]
    assert frame.loc[("y", 1), "n_positive[0]"] == 3
    assert frame.loc[("y", 1), "zeros[0]"] == pytest.approx(1 / 7)
    assert frame.loc[("y", 1), "zeros[1]"] == pytest.approx(2 / 6)

    text = table.to_text()
    assert text.count("[90% CI]") == 2
    assert all(
        label in text
        for label in ("mean(y)", "mean(y^0.5)", "mean(log(y))", "mean(y^-1)")
    )
    assert "14.3% zeros" in table.subtitle
    assert "zeros (0)" not in text
    assert text.endswith("Benatia et al. (2026).")
    assert table.to_html().count('scope="colgroup" colspan="4"') == 2
    assert table.to_markdown() == table.to_html()
    assert r"\multicolumn{4}{c}{All observations}" in table.to_latex()
    formatted = table.to_frame(formatted=True)
    assert formatted.columns.is_unique
    assert formatted["All observations (0)"].iloc[2] == "-"


def test_multi_arm_by_support_and_unmodified_header_kind(monkeypatch):
    data = pd.DataFrame(
        {
            "y": [1, 3, 2, 4, 3, 6, 2, 5, 0, 0, 4, np.nan],
            "d": ["b", "b", "a", "a", "c", "c"] * 2,
            "site": ["one"] * 6 + ["two"] * 6,
        }
    )
    original = numeric.log_power_moment
    lengths = []

    def counted(y, order, weights):
        lengths.append(y.size)
        return original(y, order, weights)

    monkeypatch.setattr(numeric, "log_power_moment", counted)
    table = pm.outcome_table(data, "y", "d", by="site", control="b")
    assert lengths == [2, 2, 2, 2, 2, 1, 0]
    frame = table.to_frame()
    assert frame.attrs["control"] == "b"
    assert frame.iloc[0]["all_estimate[c]"] == frame.iloc[0]["positive_estimate[c]"]
    assert frame.iloc[1]["all_estimate[a]"] == -1.0
    assert math.isnan(frame.iloc[1]["positive_estimate[a]"])
    assert frame.iloc[1]["n[c]"] == 1
    assert "site = two" in table.to_text()
    assert "% diff. (c)" in table.to_text()
    assert "(N = 1, 0.0% zeros)" in table.to_text()

    ordinary = pm.summary_statistics(data, vars=["y"])
    assert not ordinary.column_groups
    assert "<thead><tr>" in ordinary.to_html()
    assert '<colgroup span="' not in ordinary.to_html()
    assert "| ---" in ordinary.to_markdown() or "| :---" in ordinary.to_markdown()
    assert r"\multicolumn" not in ordinary.to_latex()


def test_domain_refusal_and_supplemental_range():
    data = pd.DataFrame(
        {"y": [1e-100, 1e-100, 1e250, 0.0], "d": [0, 0, 1, 1], "w": [1, 1, 1, 1e100]}
    )
    with pytest.raises(SampleError, match="zero"):
        pm.outcome_table(data, "y", "d", orders=(0,))
    row = pm.outcome_table(data, "y", "d", weights="w").to_frame().iloc[0]
    assert row["estimate[1]"] == pytest.approx(1e250)
    assert row["positive_mean[1]"] == pytest.approx(1e250)
    assert math.isnan(row["positive_estimate[1]"])


def test_supplemental_interval_overflow_preserves_valid_results():
    data = pd.DataFrame(
        {
            "y": [1, 1, 1e306, 8e307, 0],
            "d": [0, 0, 1, 1, 1],
            "w": [1, 1, 1, 1, 100],
        }
    )
    table = pm.outcome_table(data, "y", "d", weights="w")
    result = table.to_frame().iloc[0]
    point = 4.05e307
    log_ratio = math.log(point)
    se = math.sqrt(4 / 3) * math.hypot((1e306 / point - 1) / 2, (8e307 / point - 1) / 2)
    half_width = NormalDist().inv_cdf(0.975) * se
    assert result["positive_estimate[1]"] == pytest.approx(point, rel=1e-13)
    assert result["positive_log_ratio[1]"] == pytest.approx(log_ratio)
    assert result["positive_std_error[1]"] == pytest.approx(se)
    assert result["positive_conf_low[1]"] == pytest.approx(
        math.expm1(log_ratio - half_width), rel=1e-13
    )
    assert math.isnan(result["positive_conf_high[1]"])
    assert math.isfinite(result["all_conf_high[1]"])
    printed = table.to_frame(formatted=True).iloc[0]
    assert printed["Positive only (Y > 0) % diff."] == "4.05e+309%"
    assert printed["Positive only (Y > 0) [95% CI]"] == "-"
    with pytest.raises(SpecificationError, match="numerical range"):
        pm.outcome_table(data[data.y > 0], "y", "d", weights="w")
