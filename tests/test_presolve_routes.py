"""PRESOLVE-2C (VERIFY-C89 D3 and the routes): one pre-solve sequence on every route.

Owner's rulings R60, R61, R68 and R70: by default every route runs the sample
closure, the graph check and Stata's light screens (which remove the rows they flag)
and no exact analysis; the exact separation analysis and the ``tau = 2`` existence
programs run only with ``sample_analysis="exact"``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.interface import dispatch, sample
from powermean.results import ordinary_support
from powermean.solve import support_gamma_lp, support_light

EXACT_ENTRIES = ("analyze_support", "analyze_recession", "overlap_first")


def _randfe(seed=1, s=1e-6, n=1200, nsep=6, plain=False):
    """VERIFY-C89 ``randfe 1 1e-06 2 s`` (spy.py): two random effect blocks and
    ``x3`` equal to a level constant of ``g1`` plus ``s`` on six zero rows, which are
    separated (strength ``s``)."""
    rng = np.random.default_rng(seed)
    g1 = rng.integers(0, 40, n)
    g2 = rng.integers(0, 25, n)
    rng.integers(0, 10, n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    eta = 0.3 * x1 - 0.2 * x2
    eta = eta + 0.3 * rng.normal(size=40)[g1]
    eta = eta + 0.3 * rng.normal(size=25)[g2]
    y = rng.poisson(np.exp(eta)).astype(float)
    level = rng.normal(size=40)[g1]
    pick = rng.choice(np.flatnonzero(y == 0), nsep, replace=False)
    u = rng.uniform(0.5, 1.5, n)
    x3 = level.copy()
    x3[pick] += s * u[pick]
    if plain:  # an ordinary regressor: no separation, nothing for a screen to flag
        x3 = rng.normal(size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "g1": g1, "g2": g2})


@pytest.fixture
def entries(monkeypatch):
    """Count the calls of every exact analysis entry point of the walk."""
    calls = dict.fromkeys(EXACT_ENTRIES, 0)
    for name in EXACT_ENTRIES:
        original = getattr(sample, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(sample, name, counted)
    return calls


ROUTES = {
    "cancelled": ("y ~ x1 + x2 + x3 | g1", {"cancel": "g1"}),
    "mixed": ("y ~ x1 + x2 + x3 | g1 + g2", {"cancel": "g1"}),
}


def _fit(route, tau, data=None, **extra):
    formula, kw = ROUTES[route]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pm.fit(
            formula,
            _randfe() if data is None else data,
            tau=tau,
            on_failure="return",
            **kw,
            **extra,
        )


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize("tau", [1.0, 1.5, 2.0])
def test_cancelled_and_mixed_fits_run_nothing_exact_when_nothing_is_flagged(
    entries, route, tau
):
    """D3, R80: on a design the screens do not flag, the cancelled and mixed routes
    run the light sequence only (at 0a235bd: the exact M1.7 analysis at tau != 2)."""
    result = _fit(route, tau, _randfe(plain=True))
    assert result.provenance.status == "converged"
    assert not any(entries.values()), entries
    record = result.provenance.to_dict()
    assert record["options"]["controls"]["sample_analysis"] == "light"


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize("tau", [1.0, 1.5, 2.0])
def test_a_flag_on_cancelled_and_mixed_fits_lets_the_exact_analysis_decide(
    entries, route, tau
):
    """R80: the screens flag the six separated rows; the exact separation analysis
    then decides, and the provenance says so.  The rows are those of
    sample_analysis="exact": the six removed away from tau = 2; at tau = 2 PPML's
    separation sees only the columns the collinearity check keeps, x3 is omitted
    and the 1,200 rows stay, as under "exact" and on the base."""
    result = _fit(route, tau)
    assert result.provenance.status == "converged"
    assert entries["analyze_support"] > 0
    assert entries["analyze_recession"] == 0
    record = result.provenance.to_dict()
    assert record["sample"]["count"] == (1200 if tau == 2.0 else 1194)
    assert record["options"]["controls"]["sample_analysis"] == "light_flagged"
    exact = _fit(route, tau, sample_analysis="exact")
    assert np.array_equal(
        np.asarray(exact.sample.positions), np.asarray(result.sample.positions)
    )


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize(
    ("tau", "rows", "support"), [(1.0, 1194, True), (2.0, 1200, False)]
)
def test_exact_on_request_keeps_the_exact_walk(entries, route, tau, rows, support):
    """``sample_analysis="exact"``: the exact separation analysis away from tau = 2,
    the closure alone at tau = 2 (the joint recession analysis is not the cancelled
    equation's), as on the base."""
    result = _fit(route, tau, sample_analysis="exact")
    assert result.provenance.status == "converged"
    assert (entries["analyze_support"] > 0) is support
    assert entries["analyze_recession"] == 0
    record = result.provenance.to_dict()
    assert record["sample"]["count"] == rows
    assert record["options"]["controls"]["sample_analysis"] == "exact"


def test_joint_provenance_names_the_analysis():
    """The joint route records which pre-solve analysis ran (R61, R80)."""
    formula = "y ~ x1 + x2 + x3 | g1 + g2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = {
            name: pm.fit(formula, data, on_failure="return", sample_analysis=mode)
            for name, data, mode in (
                ("light", _randfe(plain=True), "light"),
                ("light_flagged", _randfe(), "light"),
                ("exact", _randfe(), "exact"),
            )
        }
    for name, fit in found.items():
        assert fit.provenance.to_dict()["options"]["sample_analysis"] == name


def _nofe(seed=1, s=1e-3, n=800, nsep=6):
    """VERIFY-C89 ``nofe 1 0.001 x0``: no fixed effects; ``x2`` is ``s`` on six zero
    rows and zero elsewhere, so those rows are separated."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    y = rng.poisson(np.exp(0.1 + 0.3 * x1)).astype(float)
    pick = rng.choice(np.flatnonzero(y == 0), nsep, replace=False)
    u = rng.uniform(0.5, 1.5, n)
    x2 = np.zeros(n)
    x2[pick] = s * u[pick]
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.mark.parametrize("variance", [1.0, 1.5, 2.0, 2.5, 0.5, "nb2"])
def test_no_fe_route_screens_detect_and_the_exact_analysis_decides(
    monkeypatch, variance
):
    """Routes, R80: without fixed effects the light screens run at every power as
    detectors.  They flag the six separated rows of ``nofe 1 1e-3 x0``; the exact
    separation analysis (PPML's outside the M1.7 cone) removes them and the fit
    certifies (at 0a235bd: refused at tau = 2, 2.5 and 0.5).  On a plain design
    they flag nothing and nothing exact runs."""
    calls = []
    for module, name in (
        (dispatch, "separation"),
        (dispatch, "recession"),
        (ordinary_support, "analyze_support"),
    ):
        original = getattr(module, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)
    kw = {"variance": pm.NB2(1.0)} if variance == "nb2" else {"tau": variance}
    plain = _nofe().assign(x2=np.random.default_rng(5).normal(size=800))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        light = pm.fit("y ~ x1 + x2", plain, on_failure="return", **kw)
        assert not calls
        result = pm.fit("y ~ x1 + x2", _nofe(), on_failure="return", **kw)
    assert light.provenance.status == "converged"
    assert result.provenance.status == "converged"
    assert "analyze_support" in calls
    assert "recession" not in calls
    counts = result.provenance.to_dict()["sample"]["counts"]
    assert counts["separated"] == 6
    assert len(np.asarray(result.sample.positions)) == 794


def test_no_fe_exact_keeps_the_exact_analysis():
    """``sample_analysis="exact"`` keeps the base: the exact separation analysis
    removes the same six rows at PPML, the existence programs refuse at Gamma."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ppml = pm.fit(
            "y ~ x1 + x2", _nofe(), on_failure="return", sample_analysis="exact"
        )
        gamma = pm.fit(
            "y ~ x1 + x2",
            _nofe(),
            tau=2.0,
            on_failure="return",
            sample_analysis="exact",
        )
    assert ppml.provenance.status == "converged"
    assert len(np.asarray(ppml.sample.positions)) == 794
    assert gamma.provenance.status == "no_finite_root"


def test_no_stored_entry_count_refuses_an_estimable_gamma_fit(monkeypatch):
    """R74 (Codex's Mac worker, updates of 21:00: a no-FE Gamma fit with one zero and
    10,400,000 constraint entries refused ``recession_unresolved`` by S6's
    10,000,000-entry guard).  The guard is shrunk to one entry here so that a small
    panel crosses it: the exact analysis still runs its programs and the fit
    certifies; at defaults no program runs at all."""
    monkeypatch.setattr(support_gamma_lp, "NONZERO_LIMIT", 1)
    rng = np.random.default_rng(1)
    n, p = 2000, 5
    x = rng.normal(size=(n, p))
    y = np.exp(0.1 * x[:, 0])
    y[0] = 0.0
    df = pd.DataFrame({**{f"x{j}": x[:, j] for j in range(p)}, "y": y})
    formula = "y ~ " + " + ".join(f"x{j}" for j in range(p))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for analysis in ("light", "exact"):
            fit = pm.fit(
                formula, df, tau=2.0, on_failure="return", sample_analysis=analysis
            )
            assert fit.provenance.status == "converged", analysis
            assert abs(float(np.asarray(fit.coef())[1]) - 0.1) < 1e-2


def _bridge3(seed=1, n_comp=60, r=8):
    """VERIFY-C89 ``bridge3 1 x`` (designs.py): (g1, g2) on the positive rows form two
    components, joined only by two zero rows (separated by the effects alone); a
    third block of five levels keeps the two-block graph check off, so ReLU must
    find the bridge."""
    rng = np.random.default_rng(seed)
    half = n_comp // 2
    rows = [
        (comp * half + rng.integers(0, half), comp * half + rng.integers(0, half))
        for comp in (0, 1)
        for _ in range(half * r)
    ]
    g1 = np.array([p[0] for p in rows])
    g2 = np.array([p[1] for p in rows])
    n = g1.size
    x1 = rng.normal(size=n)
    y = rng.poisson(np.exp(0.8 + 0.3 * x1)).astype(float)
    y[y == 0] = 1.0
    g1 = np.concatenate([g1, [0, 1]])
    g2 = np.concatenate([g2, [half, half + 1]])
    x1 = np.concatenate([x1, rng.normal(size=2)])
    y = np.concatenate([y, [0.0, 0.0]])
    y[rng.choice(n, n // 6, replace=False)] = 0.0
    g3 = rng.integers(0, 5, g1.size)
    return y, x1[:, None], (g1, g2, g3), [n, n + 1]


def test_screens_absorb_the_effects_and_keep_the_rows(monkeypatch):
    """Item 4, R73, R76, R84: ReLU's projection and the simplex partialling absorb
    the effects by the package's weighted demeaning (a system in the slopes only);
    no explicit matrix of the effect levels is formed on that path.  The rows are
    those of the LSQR form on the explicit matrix (the fallback, forced here by an
    absorber that refuses) on the R60 two-way fixture of Stata (54 and 55 only) and
    on a zero bridge the graph check cannot see (three blocks)."""
    n = np.arange(1, 56)
    a = np.select([n <= 32, n <= 40, n <= 48, n <= 52], [np.ceil(n / 8), 1, 2, 1], 3)
    b = np.select([n <= 32, n <= 40, n <= 52, n == 53], [a, 2, 3, 1], 4)
    fixture = (
        np.where(n <= 32, 1.0 + (n + a + b) % 7, 0.0),
        (n % 7 - 3.0)[:, None],
        (a.astype(int), b.astype(int)),
        [53, 54],
    )
    controls = support_light.LightControls(graph=False)
    for z, x, groups, expected in (fixture, _bridge3()):
        formed: list[int] = []
        original = support_light._design

        def counted(*args, _original=original, _formed=formed, **kwargs):
            _formed.append(1)
            return _original(*args, **kwargs)

        monkeypatch.setattr(support_light, "_design", counted)
        found = support_light.light_separation(z, x, groups, controls=controls)
        assert np.flatnonzero(found.removed).tolist() == expected
        assert not formed

        def refused(*_args, **_kwargs):
            raise FloatingPointError("forced fallback")

        monkeypatch.setattr(support_light, "absorb", refused)
        fallback = support_light.light_separation(z, x, groups, controls=controls)
        assert np.array_equal(fallback.removed, found.removed)
        assert formed
        monkeypatch.undo()


def _near(seed=1, s=1e-4, n=1200):
    """VERIFY-C89 repro_fp.py (D1): x3 is a level constant of g1 plus ``s`` times
    noise on the positive rows and 0.5 to 1.5 on six zero rows: near-separated, not
    separated.  Stata's ReLU (and the light ReLU) flag the six rows."""
    rng = np.random.default_rng(seed)
    g1 = rng.integers(0, 40, n)
    g2 = rng.integers(0, 25, n)
    rng.integers(0, 10, n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    eta = 0.3 * x1 - 0.2 * x2 + 0.3 * rng.normal(size=40)[g1]
    eta = eta + 0.3 * rng.normal(size=25)[g2]
    y = rng.poisson(np.exp(eta)).astype(float)
    level = rng.normal(size=40)[g1]
    pick = rng.choice(np.flatnonzero(y == 0), 6, replace=False)
    u = rng.uniform(0.5, 1.5, n)
    x3 = level.copy()
    pos = y > 0
    x3[pos] += s * rng.normal(size=pos.sum())
    x3[pick] += u[pick]
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "g1": g1, "g2": g2})


def _combination(s, seed=1, n=1200):
    """VERIFY-C89 repro_exact.py (D2): x3 = 0.5 x1 - x2 + a level of g1, plus ``s``
    on six zero rows; the collinearity check omits x3 (Stata: all 1,200 rows,
    o.x3, evidence r81-stata-separation as relayed by the coordinator)."""
    rng = np.random.default_rng(seed)
    g1 = rng.integers(0, 30, n)
    g2 = rng.integers(0, 20, n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    eta = 0.2 + 0.3 * x1 - 0.2 * x2 + 0.3 * rng.normal(size=30)[g1]
    y = rng.poisson(np.exp(eta)).astype(float)
    level = rng.normal(size=30)[g1]
    pick = rng.choice(np.flatnonzero(y == 0), 6, replace=False)
    u = rng.uniform(0.5, 1.5, n)
    x3 = 0.5 * x1 - x2 + level
    x3[pick] += s * u[pick]
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "g1": g1, "g2": g2})


@pytest.mark.parametrize(
    ("label", "formula", "rows", "x3"),
    [
        ("d1", "y ~ x1 + x2 + x3 | g1 + g2", 1200, True),
        ("d2 1e-06", "y ~ x1 + x2 + x3 | g1", 1200, False),
        ("d2 1e-09", "y ~ x1 + x2 + x3 | g1", 1200, False),
    ],
)
def test_flagged_fits_take_the_exact_sample(label, formula, rows, x3):
    """R80 (D1, D2): the screens flag rows, the exact analysis decides, and the fit
    is the one of sample_analysis="exact": repro_fp keeps its 1,200 rows with x3
    estimated (at 0a235bd: 1,194 rows, x3 = 374.5); repro_exact keeps its 1,200 rows
    and omits x3 (at 0a235bd: 1,194 rows)."""
    data = _near() if label == "d1" else _combination(float(label.split()[1]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        light = pm.fit(formula, data, on_failure="return")
        exact = pm.fit(formula, data, on_failure="return", sample_analysis="exact")
    if label == "d1":
        assert light.provenance.status == exact.provenance.status
        for result in (light, exact):
            check = result.provenance.convergence
            assert check["native_converged"] and result.certificate is None
            step, = [x for x in check["equations"] if x["name"] == "one more Newton step"]
            if result.success:
                assert result.provenance.status == "converged"
                assert not step["reason"]
                assert np.isfinite(step["residual"]) and step["residual"] <= step["bound"]
            else:
                assert result.provenance.status == "equation_check_failed"
                assert "unavailable" in step["reason"] or step["residual"] > step["bound"]
                with pytest.raises(pm.ConvergenceError):
                    result.se()
        if light.success:
            np.testing.assert_array_equal(light.se(), exact.se())
    else:
        assert light.provenance.status == "converged"
    for note in caught:
        if isinstance(note.message, pm.NumericalWarning) and note.message.status == "converged":
            assert "strict certification" not in str(note.message)
            assert note.message.certificate is None
    assert light.provenance.to_dict()["options"]["sample_analysis"] == "light_flagged"
    kept = np.asarray(light.sample.positions)
    assert kept.size == rows
    assert np.array_equal(kept, np.asarray(exact.sample.positions))
    assert ("x3" in light.coef().dropna().index) is x3
    assert np.array_equal(light.coef().to_numpy(), exact.coef().to_numpy())


def _mixcomb(seed=1, s=1e-6, n=1200, nsep=6):
    """VERIFY-C89 ``mixcomb 1 1e-6 2``: x3 = 0.5 x1 - x2 + lev1(g1) + lev2(g2), plus
    ``s`` on six zero rows."""
    rng = np.random.default_rng(seed)
    g1 = rng.integers(0, 30, n)
    g2 = rng.integers(0, 20, n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    eta = 0.2 + 0.3 * x1 - 0.2 * x2 + 0.3 * rng.normal(size=30)[g1]
    eta = eta + 0.3 * rng.normal(size=20)[g2]
    y = rng.poisson(np.exp(eta)).astype(float)
    l1 = rng.normal(size=30)[g1]
    l2 = rng.normal(size=20)[g2]
    pick = rng.choice(np.flatnonzero(y == 0), nsep, replace=False)
    u = rng.uniform(0.5, 1.5, n)
    x3 = 0.5 * x1 - x2 + l1 + l2
    x3[pick] += s * u[pick]
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "g1": g1, "g2": g2})


def test_an_unresolved_ppml_separation_refuses_no_gamma_fit():
    """R80 outside the M1.7 cone: PPML's exact separation decides after a flag, but
    when it does not complete it removes nothing and refuses nothing, since the
    ``"exact"`` setting runs no separation analysis there (``mixcomb 1 1e-6 2`` at
    Gamma: certified on 1,200 rows under ``"exact"``; refused at 56b90eb)."""
    formula = "y ~ x1 + x2 + x3 | g1 + g2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        light = pm.fit(formula, _mixcomb(), tau=2.0, on_failure="return")
        exact = pm.fit(
            formula, _mixcomb(), tau=2.0, on_failure="return", sample_analysis="exact"
        )
    assert light.provenance.status == "converged"
    assert exact.provenance.status == "converged"
    assert np.array_equal(
        np.asarray(light.sample.positions), np.asarray(exact.sample.positions)
    )


@pytest.mark.parametrize(
    ("formula", "kw"),
    [
        ("y ~ x1 + x2 + x3 | g1 + g2", {}),
        ("y ~ x1 + x2 + x3 | g1", {"cancel": "g1"}),
        ("y ~ x1 + x2 + x3 | g1 + g2", {"cancel": "g1"}),
    ],
)
def test_gamma_ignores_a_separation_through_an_omitted_regressor(formula, kw):
    """Follow-up, decision 1 (a): outside the M1.7 cone PPML's exact separation runs
    on the columns the collinearity check keeps.  ``randfe 1 1e-6 2 s`` at Gamma:
    the six rows are separated only through x3, which the check omits; the fit keeps
    the 1,200 rows of sample_analysis="exact" and the base (at edc9e0c: 1,194)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        light = pm.fit(formula, _randfe(), tau=2.0, on_failure="return", **kw)
        exact = pm.fit(
            formula,
            _randfe(),
            tau=2.0,
            on_failure="return",
            sample_analysis="exact",
            **kw,
        )
    assert light.provenance.status == "converged"
    assert len(np.asarray(light.sample.positions)) == 1200
    assert np.array_equal(
        np.asarray(light.sample.positions), np.asarray(exact.sample.positions)
    )


def test_no_fe_provenance_names_the_analysis():
    """Follow-up (R61, R80): the route without fixed effects records the pre-solve
    analysis that ran, as the other routes do."""
    plain = _nofe().assign(x2=np.random.default_rng(5).normal(size=800))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = {
            name: pm.fit("y ~ x1 + x2", data, on_failure="return", **kw)
            for name, data, kw in (
                ("light", plain, {}),
                ("light_flagged", _nofe(), {}),
                ("light_flagged", _nofe(), {"tau": 2.0}),
                ("exact", _nofe(), {"sample_analysis": "exact"}),
            )
        }
    for name, fit in found.items():
        assert fit.provenance.to_dict()["options"]["sample_analysis"] == name


def _chain(seed=1, s=1.0, length=120, reps=5):
    """VERIFY-C89 ``chain 1 1.0 s``: two-way effects on a path graph, x2 a smooth
    function of the levels plus ``s`` on four zero rows (separated).  The exact
    separation analysis at tau 1.5 runs its 100 rectifier attempts (about 40 s)
    and does not decide."""
    rng = np.random.default_rng(seed)
    pairs = [(i, i) for i in range(length)] + [(i, i + 1) for i in range(length - 1)]
    g1 = np.repeat([p[0] for p in pairs], reps)
    g2 = np.repeat([p[1] for p in pairs], reps)
    n = g1.size
    x1 = rng.normal(size=n)
    a = 0.3 * rng.normal(size=length)
    b = 0.3 * rng.normal(size=length)
    y = rng.poisson(np.exp(0.1 + 0.3 * x1 + a[g1] + b[g2])).astype(float)
    pick = rng.choice(np.flatnonzero(y == 0), 4, replace=False)
    u = rng.uniform(0.5, 1.5, n)
    x2 = 3 * (g1 / length) ** 2 - 2 * (g2 / length)
    x2[pick] += s * u[pick]
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "g1": g1, "g2": g2})


def test_an_undecided_flag_removes_the_flagged_rows_with_a_warning():
    """R85: after a flag the exact separation analysis runs at most
    ``FLAGGED_ATTEMPTS`` rectifier attempts; when it does not decide, the flagged
    rows are removed as Stata removes them, the fit is certified on that sample and
    warns (at edc9e0c: ``separation_unresolved`` after about 40 s)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = pm.fit("y ~ x1 + x2 | g1 + g2", _chain(), tau=1.5, on_failure="return")
    assert fit.provenance.status == "converged"
    record = fit.provenance.to_dict()
    assert record["options"]["sample_analysis"] == "light_flagged_unresolved"
    notes = [w for w in caught if 'sample_analysis="exact"' in str(w.message)]
    assert len(notes) == 1
    assert record["sample"]["counts"]["separated"] >= 4


@pytest.fixture
def attempts(monkeypatch):
    """The rectifier attempt limit of every exact separation analysis of the walk."""
    seen = []
    original = sample.analyze_support

    def counted(problem, controls, *args, **kwargs):
        seen.append(controls.ir.max_attempts)
        return original(problem, controls, *args, **kwargs)

    monkeypatch.setattr(sample, "analyze_support", counted)
    return seen


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_flagged_default_ppml_fit_keeps_the_bound_in_the_origin_walk(attempts, route):
    """R85, advisory review of 78a6cc2: on a flagged default cancelled or mixed fit at
    tau = 1 the origin walk inherits the light controls ("light_flagged"), so every
    exact separation analysis stays within ``FLAGGED_ATTEMPTS`` (at 78a6cc2 the walk
    ran with ``light_screens=False`` and 100 attempts)."""
    result = _fit(route, 1.0)
    record = result.provenance.to_dict()
    assert record["options"]["controls"]["sample_analysis"] == "light_flagged"
    assert attempts
    assert max(attempts) <= support_light.FLAGGED_ATTEMPTS, attempts
    exact = _fit(route, 1.0, sample_analysis="exact")
    assert np.array_equal(
        np.asarray(exact.sample.positions), np.asarray(result.sample.positions)
    )
