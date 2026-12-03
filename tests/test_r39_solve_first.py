"""Owner's rulings R39, R54, R55: zero-containing Gamma fits are solved first.

Before the solve only the closure and the light screen run; a certified solution is
the proof that the estimate exists; the existence analysis runs when the solve does
not certify (the profiled solver calls it before a further attempt, so that a fit
without an estimate stops early), and then refuses as the walk without deferral does.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_array
from scipy.sparse.linalg import splu

import powermean as pm
from powermean.data.weights import ObservationWeights
from powermean.errors import ExistenceError
from powermean.fe.groups import encode_blocks
from powermean.interface import fe_dispatch, sample
from powermean.interface.sample import DeferredAnalysis, DeferredVerdict
from powermean.model.variance import PowerVariance
from powermean.solve import (
    absorbed_certificate_history,
    newton_profiled,
    profiled_loss,
    support_gamma,
)
from powermean.solve.absorbed_certificate_sparse import conditioning

FORMULA = "y ~ x1 + x2 | pair + ot + dt"
KW = {"omega": 1.0, "tau": 2.0, "cluster": "pair", "on_failure": "return"}
# R61: the exact existence analysis is opt-in (sample_analysis="exact").
ASKED = {"sample_analysis": "exact"}


def _panel(g, periods, zeros, seed):
    """Three-way gravity panel with Gamma outcomes and Bernoulli zeros."""
    rng = np.random.default_rng(seed)
    pair = np.repeat(np.arange(g * g), periods)
    t = np.tile(np.arange(periods), g * g)
    ot = (pair // g) * periods + t
    dt = (pair % g) * periods + t
    x1 = rng.normal(size=pair.size)
    x2 = rng.normal(size=pair.size)
    a = 0.4 * rng.normal(size=g * g)[pair]
    b = 0.3 * rng.normal(size=g * periods)[ot]
    c = 0.3 * rng.normal(size=g * periods)[dt]
    x1 = x1 + 0.5 * a
    mu = np.exp(0.3 + 0.25 * x1 - 0.2 * x2 + a + b + c)
    y = rng.gamma(shape=3.0, scale=mu / 3.0)
    keep = rng.random(pair.size) >= zeros
    y = np.where(keep, y / (1.0 - zeros), 0.0)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "pair": pair, "ot": ot, "dt": dt})


def _recession(g, periods, k, seed):
    """SCAN-C's construction: one origin-year level keeps ``k`` positive rows.

    ``h = +1`` on the ``k`` pairs ``(0, d)`` and ``-1`` on that level is
    non-negative on every positive row with total ``periods * k - g``: a negative-sum
    recession for ``k < g / periods`` and a zero-sum one for ``k = g / periods``,
    invisible to the level counts and to PPML-type separation.
    """
    df = _panel(g, periods, 0.16, seed)
    rng = np.random.default_rng(seed + 99)
    y = df["y"].to_numpy().copy()
    pair, ot = df["pair"].to_numpy(), df["ot"].to_numpy()
    level = (pair < g) & (ot % periods == 0)
    keep = rng.choice(g, size=k, replace=False)
    rows = np.flatnonzero(level)
    y[rows] = 0.0
    y[rows[np.isin(pair[rows], keep)]] = rng.gamma(3.0, 1.0, size=k)
    for d in keep:
        r = np.flatnonzero((pair == d) & (ot % periods != 0))
        if not (y[r] > 0).any():
            y[r[0]] = 1.0
    return df.assign(y=y)


def _fit(df, **extra):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pm.fit(FORMULA, df, **{**KW, **extra})


def _calls(monkeypatch, module, name):
    found = []
    original = getattr(module, name)

    def counted(*args, **kwargs):
        found.append(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return found


def test_certified_fit_runs_no_existence_analysis(monkeypatch):
    analyses = _calls(monkeypatch, sample, "analyze_recession")
    deferred = _calls(monkeypatch, sample, "overlap_first")
    result = _fit(_panel(12, 4, 0.16, 7), certification="full")
    assert result.provenance.certified
    assert not analyses
    assert not deferred
    existence = result.provenance.to_dict()["existence"]
    assert existence == {"order": "solve_first", "established_by": "certified_solution"}


def test_analysis_before_the_solve_changes_no_number(monkeypatch):
    df = _panel(12, 4, 0.16, 11)
    first = _fit(df)
    monkeypatch.setattr(
        fe_dispatch, "_light_screen", lambda _deferred: {"kind": "forced"}
    )
    second = _fit(df, **ASKED)
    for fit in (first, second):
        assert fit.success, fit.provenance.status
        assert fit.provenance.status == "converged"
        assert fit.certificate is None
    record = second.provenance.to_dict()["existence"]
    assert record["order"] == "screen_flagged"
    assert record["established_by"] == record["analysis"]
    assert record["full_certification"] == "not_requested"
    assert record["analysis_verdict"] == "exists"
    for a, b in ((first.coef(), second.coef()), (first.vcov(), second.vcov())):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert first.sample.nobs == second.sample.nobs


@pytest.mark.parametrize("k", [2, 3])
def test_fit_without_estimate_runs_no_exact_analysis_by_default(monkeypatch, k):
    # R61 and the advisory review of 707cdf9: by default no exact analysis runs,
    # the alarm's trigger (whose walk runs analyze_recession) included.
    df = _recession(12, 4, k, 20261127)
    deferred = _calls(monkeypatch, sample, "overlap_first")
    programs = _calls(monkeypatch, sample, "analyze_recession")
    result = _fit(df)
    status = result.provenance.status
    assert not result.provenance.certified
    assert status not in ("no_finite_root", "recession_unresolved")
    existence = result.provenance.to_dict()["existence"]
    assert existence["analysis"] == "not_requested"
    assert existence["solve"] == status
    assert "sample_analysis" in existence["message"]
    assert not deferred
    assert not programs


@pytest.mark.parametrize("offset", [-9.5, -12.0])
def test_negative_zero_row_offset_certifies_without_exact_analysis(monkeypatch, offset):
    # The review's reproducer: a converged zero-row alarm on a fit that has an
    # estimate; by default it is polished or resumed without the trigger's walk.
    df = _panel(12, 4, 0.16, 7)
    df = df.assign(o=np.where(df["y"].to_numpy() == 0, offset, 0.0))
    programs = _calls(monkeypatch, sample, "analyze_recession")
    result = _fit(df, offset="o")
    assert result.success, result.provenance.status
    assert result.provenance.status == "converged"
    assert result.certificate is None
    assert not programs


def test_default_decision_never_stops_a_solve():
    assert fe_dispatch._light_decision("retry")
    assert fe_dispatch._light_decision("accepted")
    assert not fe_dispatch._light_decision("alarm")


@pytest.mark.parametrize(("k", "kind"), [(2, "negative_sum"), (3, "zero_sum")])
def test_fit_without_estimate_gets_its_witness_when_asked(monkeypatch, k, kind):
    df = _recession(12, 4, k, 20261127)
    attempts = _calls(monkeypatch, newton_profiled, "_attempt")
    result = _fit(df, **ASKED)
    assert result.provenance.status == "no_finite_root"
    assert not result.provenance.certified
    existence = result.provenance.to_dict()["existence"]
    assert existence["order"] == "solve_first"
    assert existence["analysis"] == f"{kind}_recession"
    assert existence["analysis_verdict"] == "refuses"
    assert len(attempts) == 1
    with pytest.raises(ExistenceError):
        _fit(df, on_failure="raise", **ASKED)


def test_screen_flags_a_recession_carried_by_one_regressor(monkeypatch):
    df = _panel(12, 4, 0.16, 5)
    x2 = df["x2"].to_numpy().copy()
    zero = df["y"].to_numpy() == 0
    x2[zero] = x2[~zero].min() - 50.0
    df = df.assign(x2=x2)
    attempts = _calls(monkeypatch, newton_profiled, "_attempt")
    result = _fit(df, **ASKED)
    assert result.provenance.status == "no_finite_root"
    existence = result.provenance.to_dict()["existence"]
    assert existence["order"] == "screen_flagged"
    assert existence["screen"] == {"kind": "single_column", "columns": ["x2"]}
    assert not attempts


def test_existence_hook_goes_on_without_a_deferred_sample():
    assert newton_profiled._exists(None, "accepted")
    assert newton_profiled._exists(lambda _where: True, "alarm")
    assert not newton_profiled._exists(lambda _where: False, "accepted")


def test_overlap_first_keeps_the_verdict_of_the_analysis():
    slope = np.array([0.0, 1.0, 0.0, 1.0, 2.0, 3.0])
    z = np.array([0.0, 1.0, 2.0, 0.0, 3.0, 1.0])
    positions = np.arange(slope.size)
    grouping = encode_blocks(
        (np.array([0, 0, 1, 1, 0, 1]),), names=("g",), positions=positions
    )
    problem = support_gamma.GammaProblem(
        z,
        slope[:, None],
        ("x",),
        grouping,
        positions,
        ObservationWeights(np.ones(slope.size), "analytic"),
        np.zeros(slope.size),
        PowerVariance(2),
        1.0,
    )
    overlap, result = support_gamma.overlap_first(problem, support_gamma.BASELINE)
    today = support_gamma.analyze_recession(problem, support_gamma.BASELINE)
    found = "no_recession" if overlap is not None else result.status
    assert found == today.status


class _Raising:
    def solve(self, _factor, _values, _transpose):
        raise FloatingPointError("the dense remainder solve is not representable")


def test_unrepresentable_inverse_norm_is_a_failed_conditioning():
    factor = splu(csc_array(np.eye(3)))
    estimate, rcond, reason = conditioning(factor, 1.0, 3, 1e-12, _Raising())
    assert math.isinf(estimate)
    assert math.isnan(rcond)
    assert reason == "the inverse-norm estimate is not finite and positive"


def _family_panel(i):
    """SCAN-C's generated family (scratch family.py), panel ``i``, copied."""
    rng = np.random.default_rng(7_000_000 + i)
    blocks = ["three", "three", "pair_ot", "ot_dt"][i % 4]
    periods = int(rng.integers(3, 11))
    target = float(np.exp(rng.uniform(np.log(2000), np.log(20000))))
    g = max(6, round(np.sqrt(target / periods)))
    z = float(np.exp(rng.uniform(np.log(0.02), np.log(0.5))))
    mech = ["bern", "pair", "mu", "mix"][(i // 4) % 4]
    unbal = [0.0, 0.1, 0.3][(i // 16) % 3]
    absent = [0.0, 0.2][(i // 48) % 2]
    s = float(rng.choice([1.0, 2.0, 3.0]))
    pair = np.repeat(np.arange(g * g), periods)
    t = np.tile(np.arange(periods), g * g)
    ot = (pair // g) * periods + t
    dt = (pair % g) * periods + t
    n = pair.size
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    a = 0.4 * rng.normal(size=g * g)[pair]
    b = 0.3 * rng.normal(size=g * periods)[ot]
    c = 0.3 * rng.normal(size=g * periods)[dt]
    x1 = x1 + 0.5 * a
    eta = 0.3 + 0.25 * x1 - 0.2 * x2 + a + b + c
    y = rng.gamma(shape=3.0, scale=np.exp(eta) / 3.0)
    base = np.log(z / (1 - z))
    if mech == "bern":
        logit = np.full(n, base)
    elif mech == "pair":
        logit = base + s * rng.normal(size=g * g)[pair]
    elif mech == "mu":
        logit = base - s * (eta - eta.mean())
    else:
        logit = base + s * rng.normal(size=g * g)[pair] - s * (eta - eta.mean())
    y = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), 0.0, y)
    keep = np.ones(n, dtype=bool)
    if absent:
        keep &= ~(rng.random(g * g) < absent)[pair]
    if unbal:
        keep &= rng.random(n) >= unbal
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "pair": pair, "ot": ot, "dt": dt})
    formula = {
        "three": FORMULA,
        "pair_ot": "y ~ x1 + x2 | pair + ot",
        "ot_dt": "y ~ x1 + x2 | ot + dt",
    }[blocks]
    return formula, df[keep].reset_index(drop=True)


def test_certificate_of_a_diverged_point_refuses_instead_of_raising(monkeypatch):
    """SCAN-C, family panel 45: without the analysis, the retry of the solve ends at
    a point whose certificate's inverse-norm solve is not representable; under
    ``on_failure="return"`` that is a refusal, never a ``FloatingPointError``."""
    monkeypatch.setattr(
        DeferredAnalysis,
        "analyze",
        lambda _self: DeferredVerdict("exists", "forced", None, None, 0.0),
    )
    formula, df = _family_panel(45)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pm.fit(formula, df, **KW, **ASKED)
    assert not result.provenance.certified


def test_collapsing_zero_rows_stop_the_first_attempt(monkeypatch):
    """SCAN-C family panel 27 (no estimate: a negative-sum recession): the first
    attempt's accepted points carry zero rows whose index collapses long before
    convergence; there the deferred analysis runs and its recession stops the
    attempt, instead of a line search spending its profile budget (about 30 s)."""

    stops = []
    original = profiled_loss.ProfiledEvaluator._deferred

    def recorded(self, point, converged):
        found = original(self, point, converged)
        stops.append(found is not None)
        return found

    monkeypatch.setattr(profiled_loss.ProfiledEvaluator, "_deferred", recorded)
    formula, df = _family_panel(27)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pm.fit(formula, df, **KW, **ASKED)
    assert result.provenance.status == "no_finite_root"
    assert stops[-1]
    existence = result.provenance.to_dict()["existence"]
    assert existence["analysis_verdict"] == "refuses"


def test_divergence_stop_refuses_quickly_and_is_recorded():
    """R63: family panel 27 (no estimate) at defaults: a trial profile from a
    point whose zero rows collapse is bounded, and its stop is the attempt's
    alarm, named in the result's failure record."""
    formula, df = _family_panel(27)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pm.fit(formula, df, **KW)
    assert result.provenance.status == "alarm"
    message = result.provenance.to_dict()["failure"]["message"]
    assert "exceeded 1000 sweeps" in message


def _chain_offset(seed):
    """VERIFY-C89 D4 (repro_stop.py): two-way effects on a path graph (a slow
    absorption), Gamma, a near-separated regressor and an offset of -9.5 on the zero
    rows.  The cold opening of the light resume needs 5,963 (seed 3) and 11,734
    (seed 2) sweeps and converges; the fit certifies."""
    length, reps, s = 120, 5, 0.01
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
    pos = y > 0
    x2[pos] += s * rng.normal(size=pos.sum())
    x2[pick] += u[pick]
    off = np.where(y == 0, -9.5, 0.0)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "g1": g1, "g2": g2, "off": off})


def _chain_fit(seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pm.fit(
            "y ~ x1 + x2 | g1 + g2",
            _chain_offset(seed),
            tau=2.0,
            offset="off",
            on_failure="return",
        )


@pytest.mark.parametrize("seed", [2, 3])
def test_a_slow_opening_that_contracts_is_not_stopped(monkeypatch, seed):
    """D4 (R1, R63): the opening of a light resume that converges after more than
    1,000 sweeps is continued and the fit certifies (at 0a235bd: ``alarm``), with
    the bits of the same fit without any opening bound."""
    result = _chain_fit(seed)
    assert result.provenance.status == "converged"
    assert len(np.asarray(result.sample.positions)) == 1170
    monkeypatch.setattr(profiled_loss, "DIVERGENCE_SWEEPS", 10**9)
    monkeypatch.setattr(absorbed_certificate_history, "DIVERGENCE_SWEEPS", 10**9)
    unbounded = _chain_fit(seed)
    assert unbounded.provenance.status == "converged"
    assert np.array_equal(np.asarray(result.coef()), np.asarray(unbounded.coef()))
    assert np.array_equal(np.asarray(result.vcov()), np.asarray(unbounded.vcov()))


def test_opening_contraction_rule():
    """D4: an opening continues while its errors contract fast enough for the
    budget; stalled or growing errors (the effects drift: no profile at these
    slopes) or a contraction too slow for the budget stop it."""
    contracts = profiled_loss.opening_contracts
    # VERIFY-C89 chain 3: 3.98e-4 after 1,000 sweeps, about 1.35e-5 after 2,000.
    assert contracts(3.98e-4, 1.35e-5, 2e-11, 1000, 18000)
    # Family panel 93, census three-way, testing d14: the error does not move.
    assert not contracts(6.83e-1, 6.83e-1, 2e-11, 1000, 18000)
    assert not contracts(1.0, 1.2, 2e-11, 1000, 18000)
    # Family panel 77: a contraction like 1/k (halved by each doubling).
    assert not contracts(4.08e-4, 2.72e-4, 2e-11, 1000, 17000)
    # No completed check on a side, or already within the tolerance: continue.
    assert contracts(None, 1.0, 2e-11, 1000, 1000)
    assert contracts(1.0, None, 2e-11, 1000, 1000)
    assert contracts(1.0, 1e-12, 2e-11, 1000, 1000)
