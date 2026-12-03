"""The single damped Newton of joint fits outside ``tau in [1, 2]`` (R48, R73, R76).

The step is taken with the fixed effects absorbed (weighted demeaning), progress is
measured by the criterion, and above ``tau = 2`` with zero outcomes the runaway stop
ends a fit whose zero rows run away; the trace records which root iteration ran.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.fe.absorb import AbsorptionState
from powermean.fe.groups import encode_blocks
from powermean.inference.vcov import CovarianceWarning
from powermean.interface import retained_admission
from powermean.results.absorbed_binding import admit_absorbed_graph
from powermean.solve import absorbed_root_step
from powermean.solve.absorbed_scale_request import CovarianceRequest
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.warm_joint_native import NativeBatch

# Codex's six-row three-root design (review-evidence/r41-exterior-roots/witness.py).
X = [-0.5, -1.9, 0.3, -1.1, -0.4, 2.0]
LOG_Y = [0.0, -1.0, 2.0, 2.5, 3.0, -4.5]
GAMMA_BRANCH_ROOT = 0.5016401355790776
SADDLE = -0.7018053854291046
LOWER_MINIMUM = -2.334582851396672


def _six_rows(two_way: bool = False) -> tuple[pd.DataFrame, str]:
    frame = pd.DataFrame(
        {"y": np.exp(LOG_Y), "x": X, "g": ["a"] * 3 + ["b"] * 3, "t": "0"}
    )
    if not two_way:
        return frame, "y ~ x | g"
    copy = frame.assign(y=2.0 * frame["y"], t="1")
    return pd.concat([frame, copy], ignore_index=True), "y ~ x | g + t"


def _fit(formula: str, frame: pd.DataFrame, **kw: object) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pm.fit(formula, frame, omega=1.0, on_failure="return", **kw)


@pytest.mark.parametrize("two_way", [False, True])
def test_six_row_design_returns_the_root_on_the_gamma_branch(two_way: bool) -> None:
    frame, formula = _six_rows(two_way)
    result = _fit(formula, frame, tau=2.1)
    assert result.provenance.status == "converged"
    slope = float(result.coef()["x"])
    assert abs(slope - GAMMA_BRANCH_ROOT) <= 1e-7 * (1 + abs(GAMMA_BRANCH_ROOT))
    trace = dict(result.provenance.trace)
    assert str(trace["root_route"]).startswith("absorbed iteration")


def test_six_row_design_without_effects_takes_the_same_root() -> None:
    frame, _ = _six_rows()
    frame = frame.assign(gb=(frame["g"] == "b").astype(float))
    result = _fit("y ~ x + gb", frame, tau=2.1)
    assert result.provenance.status == "converged"
    slope = float(result.coef()["x"])
    assert abs(slope - GAMMA_BRANCH_ROOT) <= 1e-7 * (1 + abs(GAMMA_BRANCH_ROOT))


def test_a_start_beside_the_saddle_leaves_it() -> None:
    frame, formula = _six_rows()
    result = _fit(formula, frame, tau=2.1, start=np.array([SADDLE + 1e-4]))
    trace = dict(result.provenance.trace)
    route = str(trace["root_route"])
    # A caller's start opens no path: the direct stage runs from it.
    assert route.startswith("absorbed iteration (no path applies")
    # The IRLS step descends the criterion: the fit leaves the saddle and certifies
    # a minimum, the design's third root on the other side of the saddle (the
    # root rule of R28 and R41 concerns the automatic start, not a caller's).
    assert result.provenance.status == "converged"
    slope = float(result.coef()["x"])
    assert abs(slope - SADDLE) > 1e-3
    assert abs(slope - LOWER_MINIMUM) <= 1e-7 * (1 + abs(LOWER_MINIMUM))


def _zero_panel(seed: int = 2, units: int = 40, periods: int = 5) -> pd.DataFrame:
    """One-way panel, 60% zeros at random (study design q3A/one/z0.6/mcar)."""
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(units), periods)
    effect = 0.6 * rng.normal(size=units)[unit]
    x1 = rng.normal(size=unit.size) + 0.3 * effect
    x2 = rng.normal(size=unit.size)
    mean = np.exp(0.25 * x1 - 0.2 * x2 + effect)
    y = rng.gamma(2.0, mean / 2.0)
    y[rng.random(unit.size) < 0.6] = 0.0
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit})


@pytest.mark.parametrize("tau", [2.5, 3.0])
def test_runaway_zero_rows_end_the_fit_with_the_runaway_stop(tau: float) -> None:
    # The study's zero-heavy one-way panel (q3A/one/z0.6/mcar/s2): the criterion is
    # unbounded below above tau 2 and gppmlhdfe returns r(9003) (STATA_DEFECTS.md,
    # "Not defects"); the fit ends on the runaway stop, with its message.
    result = _fit("y ~ x1 + x2 | unit", _zero_panel(), tau=tau)
    assert result.provenance.status == "numerical_breakdown"
    assert not result.provenance.certified
    trace = dict(result.provenance.trace)
    assert "the path ended on the runaway stop" in str(trace["root_route"])
    assert "runaway stop" in str(result.provenance.failure)


def test_terminal_runaway_reports_earlier_failure_without_covariance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A separately identified, perfectly fitted slope has zero robust variance.
    # Evaluating covariance at the runaway point would emit CovarianceWarning.
    frame = pd.concat(
        [
            _zero_panel().assign(w=0.0),
            pd.DataFrame(
                {"y": 1.0, "x1": 0.0, "x2": 0.0, "w": [-1.0, 1.0, -1.0, 1.0],
                 "unit": 40}
            ),
        ],
        ignore_index=True,
    )
    audits = []
    consume = retained_admission._consume_fit_audit

    def capture(audit, **options):
        audits.append(audit)
        return consume(audit, **options)

    monkeypatch.setattr(retained_admission, "_consume_fit_audit", capture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pm.CoverageWarning)
        warnings.simplefilter("error", CovarianceWarning)
        result = pm.fit(
            "y ~ x1 + x2 + w | unit", frame, omega=1.0, tau=3.0,
            on_failure="return", vcov="robust", bread="expected", ssc="none", certification="full",
        )
        assert result.provenance.status == "numerical_breakdown"
        assert "runaway stop" in str(result.provenance.failure)
        cert = result.certificate
        assert cert.strict[0] == "effects"
        assert cert.coefficients is None
        assert cert.work[-1].name == "coefficient"
        assert cert.work[-1].status == "unreached"

        (audit,) = audits
        for request in (None, CovarianceRequest("robust")):
            with pytest.raises(ValueError, match="belongs to its originating fit"):
                admit_absorbed_graph(audit, request=request)

        with pytest.raises(pm.ConvergenceError) as refused:
            pm.fit(
                "y ~ x1 + x2 + w | unit", frame, omega=1.0, tau=3.0,
                vcov="robust", bread="expected", ssc="none", certification="full",
            )
        assert refused.value.identifier == "convergence.not_certified"


def test_failed_demeaning_runs_the_factored_root_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: object, **kwargs: object) -> object:
        raise absorbed_root_step.AbsorptionFailedError("forced for the test")

    monkeypatch.setattr(
        "powermean.solve.absorbed_root.absorbed_step", refuse, raising=True
    )
    frame, formula = _six_rows()
    result = _fit(formula, frame, tau=2.1)
    trace = dict(result.provenance.trace)
    assert str(trace["root_route"]).startswith("factored root stage (fallback")
    # Today's factored root stage: the saddle of the base.
    assert result.provenance.status == "converged"
    assert abs(float(result.coef()["x"]) - SADDLE) <= 1e-7


@pytest.mark.parametrize("decline_offer", [False, True])
def test_declined_native_slope_state_can_seed_the_checked_fallback(
    monkeypatch: pytest.MonkeyPatch, decline_offer: bool
) -> None:
    grouping = encode_blocks({"g": [0, 0, 1, 1]})
    previous = AbsorptionState(grouping, ("c0",), (np.zeros((2, 1)),))
    offered = (np.array([[0.25], [0.75]]),)
    projector = absorbed_root_step._Projector(
        np.empty((4, 0)), grouping, np.ones(4), AbsorbedOptions(absorbed="profiled")
    )
    monkeypatch.setattr(
        projector.metric,
        "native_batch",
        lambda *_a, **_kw: NativeBatch(offered, (1000,), (False,)),
    )
    original = absorbed_root_step.absorb
    calls = []

    def capture(*args, **kwargs):
        found = original(*args, **kwargs)
        calls.append((kwargs["state"], kwargs["max_sweeps"], found.sweeps))
        if decline_offer and len(calls) == 1:
            return replace(found, status="budget", reason="forced optional decline")
        return found

    monkeypatch.setattr(absorbed_root_step, "absorb", capture)
    residual, effects = projector._demeaned(
        np.array([[2.0], [4.0], [6.0], [8.0]]), warm=previous
    )
    np.testing.assert_allclose(residual[:, 0], [-1.0, 1.0, -1.0, 1.0])
    np.testing.assert_allclose(effects[0][:, 0], [3.0, 7.0])
    assert calls[0][0] is not previous
    np.testing.assert_array_equal(calls[0][0].coefficients[0], offered[0])
    if decline_offer:
        assert len(calls) == 2
        assert calls[1][0] is previous
    else:
        assert len(calls) == 1
    assert all(cap == projector.options.absorb_max_sweeps for _, cap, _ in calls)
    assert projector.sweeps == sum(sweeps for _, _, sweeps in calls)


# VERIFY-C97, D1 (repro/D1_offbranch): ordinary positive panels on which the root
# connected to the Gamma fit by the path in the power reaches the target with
# positive curvature all along (no fold); the slopes of that root were followed by
# the verifier's own continuation (steps of 0.01, dense dummies, no package code).
# The single damped Newton at the target landed on another minimum (gaps 4.3e-1 and
# 1.7e-1); the path in the power, the outer algorithm again, returns the branch root.
D1_BRANCH = {
    ("two", 2, 3.5): (0.658193026999641, 0.16496301494158017, 1.5924281110157932),
    ("three", 1, 3.0): (0.46680520137495013, 0.2254793031240947, 0.5110421552502127),
}


def _d1_panel(topology: str, seed: int) -> tuple[pd.DataFrame, str]:
    """The verifier's generator (repro/D1_offbranch/repro.py, ``panel``)."""
    rng = np.random.default_rng([97, {"two": 2, "three": 3}[topology], 0, seed, 1])
    if topology == "three":
        countries, years = 8, 4
        ex, im, yr = np.meshgrid(
            np.arange(countries), np.arange(countries), np.arange(years), indexing="ij"
        )
        keep = ex != im
        ex, im, yr = ex[keep], im[keep], yr[keep]
        pair = ex * countries + im
        effect = (
            0.5 * rng.normal(size=countries * countries)[pair]
            + 0.4 * rng.normal(size=countries * years)[ex * years + yr]
            + 0.4 * rng.normal(size=countries * years)[im * years + yr]
        )
        frame = pd.DataFrame(
            {"pair": pair, "et": ex * years + yr, "it": im * years + yr}
        )
        blocks = "pair + et + it"
    else:
        units, periods = 50, 6
        unit = np.repeat(np.arange(units), periods)
        period = np.tile(np.arange(periods), units)
        effect = (
            0.6 * rng.normal(size=units)[unit] + 0.3 * rng.normal(size=periods)[period]
        )
        frame = pd.DataFrame({"u": unit, "t": period})
        blocks = "u + t"
    n = len(frame)
    x1 = rng.normal(size=n) + 0.5 * effect
    x2 = rng.normal(size=n)
    x3 = (rng.random(n) < 0.4).astype(float)
    mean = np.exp(0.3 * x1 - 0.2 * x2 + 0.5 * x3 + effect + 0.3)
    y = mean * rng.gamma(2.0, 0.5, size=n)
    return frame.assign(y=y, x1=x1, x2=x2, x3=x3), f"y ~ x1 + x2 + x3 | {blocks}"


@pytest.mark.parametrize(("topology", "seed", "tau"), list(D1_BRANCH))
def test_the_root_is_the_one_connected_to_the_gamma_fit(
    topology: str, seed: int, tau: float
) -> None:
    frame, formula = _d1_panel(topology, seed)
    result = _fit(formula, frame, tau=tau)
    assert result.provenance.status == "converged"
    branch = np.array(D1_BRANCH[(topology, seed, tau)])
    slopes = result.coef().to_numpy()
    assert np.max(np.abs(slopes - branch) / (1 + np.abs(branch))) <= 1e-7
    route = str(dict(result.provenance.trace)["root_route"])
    assert "the path in the power reached the target" in route
