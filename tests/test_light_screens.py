"""The light pre-solve separation screens against Stata's dropped rows (R60).

Fixtures: review-evidence/r60-stata-prefit/native.do at e655cd2e (rows numbered from 1),
and the 49-row bridge of review-evidence/r54-deferred-support (7a1cf8e1).
"""

import numpy as np
import pandas as pd
import pytest

from powermean.solve import support_light
from powermean.solve.support_light import light_separation


def _simplex():
    n = np.arange(1, 37)
    a = np.ceil(n / 12).astype(int)
    tick = (n - 1) % 12
    x1 = tick % 4 - 1.0
    x2 = np.select([tick == 8, tick == 9, tick == 10], [-1.0, 2.0, -2.0], 0.0)
    x3 = np.select([tick == 8, tick == 9, tick == 10], [3.0, -1.0, 2.0], 0.0)
    one = (tick == 11).astype(float)
    y = np.where(tick < 8, 1.0 + (n + a) % 5, 0.0)
    return pd.DataFrame({"a": a, "x1": x1, "x2": x2, "x3": x3, "one": one, "y": y})


def _relu():
    n = np.arange(1, 56)
    a = np.select([n <= 32, n <= 40, n <= 48, n <= 52], [np.ceil(n / 8), 1, 2, 1], 3)
    b = np.select([n <= 32, n <= 40, n <= 52, n == 53], [a, 2, 3, 1], 4)
    x1 = n % 7 - 3.0
    y = np.where(n <= 32, 1.0 + (n + a + b) % 7, 0.0)
    return pd.DataFrame({"a": a.astype(int), "b": b.astype(int), "x1": x1, "y": y})


def _bridge():
    rows = [
        (y, x, g, g)
        for g in (0, 1)
        for _ in range(6)
        for y in (0.75, 1.25)
        for x in (-1.0, 1.0)
    ]
    rows.append((0.0, -1.0, 0, 1))
    return pd.DataFrame(rows, columns=["y", "x", "sender", "receiver"])


def _dropped(df, xs, blocks):
    found = light_separation(
        df.y.to_numpy(), df[xs].to_numpy(), tuple(df[b].to_numpy() for b in blocks)
    )
    return (np.flatnonzero(found.removed) + 1).tolist(), found


@pytest.mark.parametrize(
    ("xs", "expected", "stage"),
    [
        (["x1", "x2", "x3"], [9, 10, 11, 21, 22, 23, 33, 34, 35], "relu"),
        (["x1", "one"], [12, 24, 36], "simplex"),
    ],
)
def test_simplex_fixture_drops_statas_rows(xs, expected, stage):
    dropped, found = _dropped(_simplex(), xs, ["a"])
    assert dropped == expected
    assert (np.asarray(getattr(found, stage)) + 1).tolist() == expected


def test_two_way_fixture_drops_only_the_separated_bridge():
    # Stata drops 33 to 52 and 54 to 55 (its second ReLU stop); only 54 and 55 are
    # separated: the 20 false positives are not copied (R8).
    dropped, found = _dropped(_relu(), ["x1"], ["a", "b"])
    assert dropped == [54, 55]
    assert found.relu_iterations == 2
    assert found.relu_stop == "verified residual stop"


def test_zero_bridge_between_positive_levels_is_removed():
    dropped, _ = _dropped(_bridge(), ["x"], ["sender", "receiver"])
    assert dropped == [49]


def test_no_zero_rows_runs_nothing():
    df = _simplex().assign(y=1.0)
    dropped, found = _dropped(df, ["x1"], ["a"])
    assert dropped == []
    assert found.relu_stop == "no zeros"


def test_graph_check_removes_the_bridge_before_relu():
    _, found = _dropped(_bridge(), ["x"], ["sender", "receiver"])
    assert (np.asarray(found.graph) + 1).tolist() == [49]
    assert found.relu == ()


@pytest.mark.parametrize(
    ("case", "expected_sizes", "expected_removed"),
    [
        ("unchanged", [36], []),
        ("simplex", [36, 33], [12, 24, 36]),
        ("graph", [50, 49], [49]),
    ],
)
def test_screen_recodes_only_when_the_sample_changes(
    monkeypatch, case, expected_sizes, expected_removed
):
    original = support_light._codes
    sizes = []

    def record(groups):
        sizes.append(groups[0].size)
        return original(groups)

    monkeypatch.setattr(support_light, "_codes", record)
    if case == "graph":
        df = _bridge()
        df.loc[len(df)] = [0.0, 1.0, 0, 0]
        removed, _ = _dropped(df, ["x"], ["sender", "receiver"])
    else:
        design = ["x1", "one"] if case == "simplex" else ["x1"]
        removed, _ = _dropped(_simplex(), design, ["a"])
    assert removed == expected_removed
    assert sizes == expected_sizes


@pytest.mark.parametrize("analysis", ["light", "exact"])
def test_fit_drops_statas_rows_through_the_walk(analysis):
    import powermean as pm  # noqa: PLC0415

    df = _relu()
    fit = pm.fit("y ~ x1 | a + b", df, omega=1.0, tau=1.0, sample_analysis=analysis)
    kept = set(np.asarray(fit.sample.positions).tolist())
    assert sorted(i + 1 for i in range(len(df)) if i not in kept) == [54, 55]
    assert fit.success
    assert fit.certificate is None


@pytest.mark.parametrize(
    ("formula", "regressor"),
    [("y ~ x1 + one | a", "one"), ("y ~ 0 + x1 + Intercept | a", "Intercept")],
)
def test_fit_simplex_omits_only_the_formula_intercept(monkeypatch, formula, regressor):
    import powermean as pm  # noqa: PLC0415
    from powermean.solve import support_light  # noqa: PLC0415

    df = _simplex().rename(columns={"one": regressor})
    original = support_light._simplex
    designs = []

    def record(zero, x, blocks, controls):
        designs.append(x.copy())
        return original(zero, x, blocks, controls)

    monkeypatch.setattr(support_light, "_simplex", record)
    omission = f"The regressor '{regressor}' is omitted"
    with pytest.warns(pm.CoverageWarning, match=omission):
        fit = pm.fit(formula, df, omega=1.0, tau=1.0)
    np.testing.assert_array_equal(designs[0], df[["x1", regressor]].to_numpy())
    kept = set(fit.sample.positions.tolist())
    assert sorted(set(range(len(df))) - kept) == [11, 23, 35]
    assert fit.success
    assert fit.certificate is None


def test_sample_analysis_refuses_another_value():
    import powermean as pm  # noqa: PLC0415
    from powermean.errors import SpecificationError  # noqa: PLC0415

    with pytest.raises(SpecificationError):
        pm.fit("y ~ x1 | a + b", _relu(), sample_analysis="none")


def test_relu_alone_keeps_statas_stop_without_its_false_positives():
    from powermean.solve.support_light import LightControls  # noqa: PLC0415

    df = _relu()
    found = light_separation(
        df.y.to_numpy(),
        df[["x1"]].to_numpy(),
        (df.a.to_numpy(), df.b.to_numpy()),
        controls=LightControls(graph=False),
    )
    assert (np.flatnonzero(found.removed) + 1).tolist() == [54, 55]
    assert (np.asarray(found.relu) + 1).tolist() == [54, 55]
    assert found.relu_iterations == 2
