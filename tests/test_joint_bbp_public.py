"""Joint BBP at the accepted root, with correction sampling separate from vcov."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.inference.correction.budget import BiasBounds
from powermean.inference.correction.cell import bbp_cell_correction
from powermean.inference.correction.grouped_pairs import grouped_cell_pairs
from powermean.interface import fe_bias

FORMULA = "y ~ x | a + b"


def _panel():
    rng = np.random.default_rng(301)
    a = np.repeat(np.arange(6), 24)
    b = np.tile(np.repeat(np.arange(8), 3), 6)
    x = rng.normal(size=a.size)
    offset = rng.normal(scale=0.12, size=a.size)
    eta = offset + 0.23 * x + 0.08 * a - 0.025 * b
    y = np.exp(eta + rng.normal(scale=0.3, size=a.size))
    return pd.DataFrame(
        {
            "y": y,
            "x": x,
            "a": a,
            "b": b,
            "history": np.arange(y.size) // 2,
            "offset": offset,
        }
    )


def _dense_bias(frame, fit, *, omega, variance, groups, method):
    """A dense C.5/C.6 reference that differentiates rows by finite differences."""
    a, b = frame.a.to_numpy(), frame.b.to_numpy()
    design = np.column_stack((frame.x, np.eye(6)[a], np.eye(8)[b, 1:]))
    q = omega * np.log(fit.predict().to_numpy())
    z = frame.y.to_numpy() ** omega
    mu = np.exp(q)
    shift = 1e-4

    def lam(index):
        mean = np.exp(index)
        return mean / variance(mean)

    def score(index):
        return lam(index) * (z - np.exp(index))

    def first(fun):
        return (
            fun(q - 2 * shift)
            - 8 * fun(q - shift)
            + 8 * fun(q + shift)
            - fun(q + 2 * shift)
        ) / (12 * shift)

    r = score(q)
    second = (
        -score(q - 2 * shift)
        + 16 * score(q - shift)
        - 30 * r
        + 16 * score(q + shift)
        - score(q + 2 * shift)
    ) / (12 * shift**2)
    jac = design.T @ (first(score)[:, None] * design)
    membership = np.logical_or.reduce(
        [labels[:, None] == labels[None, :] for labels in groups]
    )
    influence = np.linalg.solve(-jac, (r[:, None] * design).T)
    paired_influence = membership @ influence.T
    direction = np.einsum("ij,ij->i", design, paired_influence)
    first_weights = first(lam) * (z - mu) if method == "cell" else first(score)
    first_term = design.T @ (first_weights * direction)
    covariance = influence @ paired_influence
    row_variance = np.einsum("ij,jk,ik->i", design, covariance, design)
    second_term = design.T @ (second * row_variance)
    bias = np.linalg.solve(-jac, first_term + 0.5 * second_term)
    return bias[0] / omega, covariance[0, 0] / omega**2


@pytest.mark.parametrize(
    ("method", "kwargs", "variance", "certification", "prepared"),
    [
        ("cell", {"tau": 1.0}, lambda m: m, "convergence", False),
        ("short_group", {"tau": 1.0}, lambda m: m, "full", True),
        ("cell", {"tau": 2.0}, lambda m: m**2, "full", True),
        ("short_group", {"tau": 2.0}, lambda m: m**2, "convergence", False),
        (
            "cell",
            {"variance": pm.NB2(0.4)},
            lambda m: m * (1 + 0.4 * m),
            "convergence",
            True,
        ),
        ("short_group", {"tau": 2.1}, lambda m: m**2.1, "convergence", False),
    ],
)
def test_joint_bbp_matches_dense_reference(
    method, kwargs, variance, certification, prepared
):
    frame = _panel()
    omega = 0.75
    options = dict(
        omega=omega,
        certification=certification,
        vcov={"cluster": "b"},
        bread="expected",
        **kwargs,
    )
    group_name = "history" if method == "short_group" or prepared else None
    baseline = pm.fit(FORMULA, frame, offset="offset", **options)
    correction = {"bias_correction": method, "bias_group": group_name}
    if prepared:
        fit = pm.prepare(FORMULA, frame, offset="offset", **correction).fit(**options)
    else:
        fit = pm.fit(FORMULA, frame, offset="offset", **options, **correction)
    group = frame[group_name or "b"].to_numpy()
    expected, raw_covariance = _dense_bias(
        frame, baseline, omega=omega, variance=variance, groups=(group,), method=method
    )
    table = fit.tidy()
    assert fit.provenance.status == baseline.provenance.status
    np.testing.assert_array_equal(fit.sample.positions, baseline.sample.positions)
    np.testing.assert_array_equal(table["uncorrected"], baseline.coef())
    np.testing.assert_allclose(table["bias"], [expected], atol=2e-9, rtol=0)
    np.testing.assert_array_equal(table["estimate"], fit.coef())
    np.testing.assert_array_equal(fit.vcov(), baseline.vcov())
    if method == "cell":
        np.testing.assert_allclose(fit.vcov("cell_raw"), [[raw_covariance]], atol=1e-10)
    request = fit.provenance.options["bias_correction"]
    assert request["n_units"] == len(np.unique(group))
    assert request["sampling_name"] == (group_name or "b")
    assert request["workspace"]["identified_dimension"] == 14
    assert request["covariance_point"] == "uncorrected_root"
    assert table.attrs["coefficient_point"] == "BBP corrected reported coefficients"


def test_correction_groups_survive_another_covariance():
    frame = _panel()
    fit = pm.prepare(FORMULA, frame, retain="history").fit(
        bias_correction=True,
        bias_group="history",
    )
    view = fit.with_vcov({"cluster": "a"})
    np.testing.assert_array_equal(view.coef(), fit.coef())
    np.testing.assert_array_equal(view.tidy()["bias"], fit.tidy()["bias"])
    assert (
        view.provenance.options["bias_correction"]
        == fit.provenance.options["bias_correction"]
    )
    summary = fit.summary()
    assert "Bias correction: BBP (short_group)" in summary
    assert "coef.     uncorr." in summary


def test_joint_bbp_refuses_unusable_sampling():
    frame = _panel()
    with pytest.raises(pm.SpecificationError, match="requires bias_group"):
        pm.fit(FORMULA, frame, bias_correction=True)
    unretained = pm.prepare(FORMULA, frame)
    with pytest.raises(pm.SpecificationError, match="was not retained"):
        unretained.fit(bias_correction="cell", bias_group="history")
    frame.loc[4, "history"] = np.nan
    with pytest.raises(
        pm.SpecificationError, match=r"missing value.*on the estimation sample"
    ):
        pm.fit(FORMULA, frame, bias_correction="cell", bias_group="history")
    assert len(pm.fit(FORMULA, frame).sample.positions) == len(frame)


def test_joint_bbp_checks_its_workspace_only_when_requested():
    frame = _panel()
    options = {"solver_options": {"max_dense_bytes": 100_000}}
    plain = pm.fit(FORMULA, frame, **options)
    assert plain.success
    refused = pm.fit(
        FORMULA, frame, bias_correction="cell", on_failure="return", **options
    )
    assert not refused.success
    np.testing.assert_array_equal(refused.sample.positions, plain.sample.positions)
    assert refused.provenance.status == "solver_error"
    with pytest.raises(pm.ConvergenceError, match="joint BBP correction: requires"):
        refused.coef()
    with pytest.raises(pm.ConvergenceError, match="joint BBP correction: requires"):
        pm.fit(FORMULA, frame, bias_correction="cell", **options)


@pytest.mark.filterwarnings(
    "ignore:The signed multiway covariance was not positive semidefinite"
)
@pytest.mark.parametrize("certification", ["full", "convergence"])
def test_joint_cell_two_way_is_the_ordered_union(certification):
    frame = _panel()
    kwargs = dict(omega=0.75, tau=1.4, certification=certification, offset="offset")
    fit = pm.fit(
        FORMULA,
        frame,
        cluster=["a", "b"],
        bias_correction="cell",
        **kwargs,
    )
    baseline = pm.fit(FORMULA, frame, cluster=["a", "b"], **kwargs)
    bias, covariance = _dense_bias(
        frame,
        baseline,
        omega=0.75,
        variance=lambda mu: mu**1.4,
        groups=(frame.a.to_numpy(), frame.b.to_numpy()),
        method="cell",
    )
    np.testing.assert_array_equal(fit.sample.positions, baseline.sample.positions)
    np.testing.assert_array_equal(fit.tidy()["uncorrected"], baseline.coef())
    np.testing.assert_allclose(fit.tidy()["bias"], [bias], atol=2e-9, rtol=0)
    np.testing.assert_allclose(fit.vcov(), [[covariance]], atol=1e-10, rtol=0)
    assert fit.vcov().attrs["sampling_labels"] == ("a", "b")
    raw = fit.with_vcov("cell_raw")
    np.testing.assert_array_equal(fit.vcov(), raw.vcov())
    np.testing.assert_array_equal(fit.coef(), raw.coef())
    np.testing.assert_array_equal(fit.predict(), raw.predict())
    np.testing.assert_array_equal(fit.se(), raw.se())
    ddg = fit.with_vcov({"cluster": ["a", "b"], "multiway": "ddg"})
    ordinary_ddg = baseline.with_vcov({"cluster": ["a", "b"], "multiway": "ddg"})
    np.testing.assert_array_equal(ddg.vcov(), ordinary_ddg.vcov())
    np.testing.assert_array_equal(ddg.vcov("cell_raw"), raw.vcov())


@pytest.mark.filterwarnings(
    "ignore:clustering with no dimension nesting the cancelled groups"
)
@pytest.mark.parametrize("certification", ["full", "convergence"])
@pytest.mark.parametrize("handling", ["cancelled", "mixed"])
def test_cancelled_cell_reuses_equations_and_matches_pairs(certification, handling):
    frame = _panel()
    # These independent sampling dimensions each split the cancelled block.
    frame["left"] = np.arange(len(frame)) % 7
    frame["right"] = np.arange(len(frame)) % 11
    formula = "y ~ x | a" if handling == "cancelled" else FORMULA
    options = dict(
        offset="offset",
        cancel="a",
        omega=0.75,
        tau=1.4,
        cluster=["left", "right"],
        certification=certification,
    )
    records = []
    implementation = fe_bias._cell_correction

    def capture(*args, **kwargs):
        found = implementation(*args, **kwargs)
        records.append((args, kwargs))
        return found

    with patch.object(fe_bias, "_cell_correction", capture):
        fit = pm.fit(formula, frame, bias_correction="cell", **options)
    baseline = pm.fit(formula, frame, **options)
    ((args, kwargs),) = records
    left = frame.left.to_numpy()
    right = frame.right.to_numpy()
    explicit = np.argwhere((left[:, None] == left) | (right[:, None] == right))
    reference = bbp_cell_correction(
        *args,
        pairs=explicit,
        inputs=kwargs["inputs"],
        variance=kwargs["variance"],
        options=kwargs["options"],
    )
    np.testing.assert_array_equal(fit.sample.positions, baseline.sample.positions)
    np.testing.assert_array_equal(fit.tidy()["uncorrected"], baseline.coef())
    np.testing.assert_allclose(fit.tidy()["bias"], reference.bias, atol=2e-10, rtol=0)
    np.testing.assert_allclose(fit.vcov(), reference.vcov, atol=2e-10, rtol=0)
    np.testing.assert_allclose(fit.se(), reference.se, atol=2e-10, rtol=0)
    work = fit.provenance.options["bias_correction"]["workspace"]
    assert work["ordered_pairs"] == len(explicit)
    assert work["reused_equations"] == work["reused_adjoint"] == 1
    np.testing.assert_array_equal(fit.predict(), fit.with_vcov("cell_raw").predict())


@pytest.mark.filterwarnings(
    "ignore:clustering with no dimension nesting the cancelled groups"
)
@pytest.mark.parametrize("cancel", [None, "a"])
def test_cell_sampling_prepared_scalar_and_separate_hc(cancel):
    frame = _panel()
    problem = pm.prepare(FORMULA, frame, cancel=cancel, retain="history")
    raw = problem.fit(bias_correction="cell", bias_group="history")
    named = problem.fit(bias_correction="cell", cluster="history", ssc="stata")
    np.testing.assert_array_equal(raw.coef(), named.coef())
    np.testing.assert_array_equal(raw.vcov(), named.vcov("cell_raw"))
    factor = named.vcov().attrs["factor"]
    np.testing.assert_allclose(named.vcov(), factor * raw.vcov())
    np.testing.assert_allclose(named.se(), np.sqrt(factor) * raw.se())
    hc = problem.fit(bias_correction="cell", bias_group="history", vcov="HC3")
    np.testing.assert_array_equal(hc.vcov(), problem.fit(vcov="HC3").vcov())
    np.testing.assert_array_equal(raw.vcov(), hc.vcov("cell_raw"))
    with pytest.raises(pm.SpecificationError, match="cannot be given together"):
        problem.fit(bias_correction="cell", bias_group="history", cluster="b")


@pytest.mark.filterwarnings(
    "ignore:clustering with no dimension nesting the cancelled groups"
)
@pytest.mark.filterwarnings(
    "ignore:The signed multiway covariance was not positive semidefinite"
)
def test_cell_union_negative_variance_keeps_the_correction():
    frame = pd.DataFrame(
        {
            "y": [0.5, 6.0, 1.5, 2.0],
            "x": [-1.0, 1.0, -1.0, 1.0],
            "g": [0, 0, 1, 1],
            "a": [0, 1, 0, 1],
            "b": [0, 1, 1, 0],
        }
    )
    fit = pm.fit(
        "y ~ x | g",
        frame,
        cancel="g",
        bias_correction="cell",
        cluster=["a", "b"],
        certification="convergence",
    )
    assert np.isfinite(fit.coef().iat[0])
    assert fit.vcov().iat[0, 0] < 0
    assert np.isnan(fit.se().iat[0])


def test_cell_ordered_union_matches_range_and_cancellation_witnesses():
    maximum = np.finfo(np.float64).max
    large = 0.75 * maximum
    bounds = BiasBounds(1_000_000, 1_000_000)
    examples = (
        ([0, 0, 0, 1], [0, 0, 1, 0], [maximum / 2, maximum / 4, 0, 0]),
        ([0, 1, 2, 0], [0, 0, 1, 1], [large, -large, -large, large]),
        ([0, 0, 0, 1], [0, 0, 1, 0], [1e16, 0.0, -1e16, 1.0]),
        ([0, 0, 1, 1], [0, 0, 0, 0], [1e16, -1e16, -0.0, 1.0]),
        ([0, 0, 1, 1], [0, 0, 1, 1], [-0.0, -0.0, 0.0, 1.0]),
    )
    for left, right, rows in examples:
        a, b = np.asarray(left, dtype=np.intp), np.asarray(right, dtype=np.intp)
        values = np.asarray(rows)
        source, partner = np.nonzero((a[:, None] == a) | (b[:, None] == b))
        explicit = np.bincount(source, weights=values[partner], minlength=values.size)
        pairs = grouped_cell_pairs((a, b), values.size, bounds=bounds)
        np.testing.assert_array_equal(
            pairs.apply(values).view(np.uint64), explicit.view(np.uint64)
        )
        assert pairs.n_pairs == len(source)
        assert pairs.visits <= len(source) + 2 * values.size
    assert pairs.union is None


@pytest.mark.parametrize("cancel", [None, "a"])
def test_cell_raw_is_available_without_retaining_influence(cancel):
    fit = pm.fit(
        FORMULA,
        _panel(),
        cancel=cancel,
        bias_correction="cell",
        keep_influence=False,
    )
    assert fit.vcov().attrs["sampling_labels"] == ()
    raw = fit.with_vcov("cell_raw")
    np.testing.assert_array_equal(raw.vcov(), fit.vcov())
    np.testing.assert_array_equal(raw.coef(), fit.coef())
