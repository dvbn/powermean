"""Certify support on the ordinary weighted sample before a point is proposed."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np

from powermean.data.collinearity import (
    COMPLETE,
    CollinearityProblem,
    analyze_collinearity,
)
from powermean.data.collinearity_numeric import EPSILON, numerical_rank
from powermean.data.retained import (
    OrderRows,
    OrderSample,
    after_separation,
    without_columns,
)
from powermean.data.sample import SampleBase
from powermean.data.sample_fe_state import SEPARATED, RowLedger, ledger_of, replicas_of
from powermean.data.weights import ObservationWeights
from powermean.model.order import BoolArray
from powermean.model.variance import NB2Variance, PowerVariance
from powermean.solve.support import (
    BASELINE,
    SupportControls,
    SupportResult,
    analyze_support,
    require_current,
)
from powermean.solve.support_gamma import GammaProblem, GammaResult, ordinary_recession
from powermean.solve.support_light import UNCONFIRMED, LightScreen, flagged_controls
from powermean.solve.support_problem import SupportProblem, indices

Family = PowerVariance | NB2Variance


@dataclass(frozen=True, eq=False)
class OrdinarySeparation:
    """The working sample and its witnessed row changes, including empty support."""

    sample: OrderSample
    steps: tuple[SupportResult, ...] = ()
    exhausted: RowLedger | None = None
    full_rank: bool = False

    @property
    def unresolved(self) -> bool:
        """Whether the last bounded diagnosis left undecided zero rows."""
        return bool(self.steps and self.steps[-1].status != "complete")


def _positive_rank(sample: OrderSample, positive: BoolArray) -> bool:
    """Establish full positive-row rank and the ordinary full-design rank gate.

    The scaled columns have maximum magnitude less than two. The largest singular
    value of the full matrix is bounded by its Frobenius norm, at most
    ``2 sqrt(n k)``. Adding rows cannot decrease the smallest singular value.
    Also rule out a direction allowed by the numerical witness contract. Its
    positive-row norm is bounded by ``sqrt(n_positive) * tolerance``; a strict zero
    row needs displacement above ``threshold`` in the same coordinates. Multiplying
    the coefficient-norm bound by the largest possible row norm ``2 sqrt(k)``
    bounds every zero-row displacement. Uncertain gaps use the bounded diagnosis.
    """
    n, k = sample.design.matrix.shape
    n_positive = int(np.count_nonzero(positive))
    if n_positive < k:
        return False
    try:
        rank = numerical_rank(
            sample.design.matrix[positive],
            [],
            kind="direct_svd",
            purpose="positive rows",
        )
    except np.linalg.LinAlgError:
        return False
    full_cutoff = EPSILON * max(n, k) * 2 * sqrt(n * k)
    witness_ratio = max(
        BASELINE.lp.tolerance / BASELINE.lp.threshold,
        BASELINE.ir.tolerance / BASELINE.ir.threshold,
    )
    witness_cutoff = 2 * sqrt(n_positive * k) * witness_ratio
    return bool(rank.values[-1] > rank.cutoff + max(full_cutoff, witness_cutoff))


def _support_problem(sample: OrderSample, variance: Family) -> SupportProblem:
    data, transformed = sample.data, sample.problem
    return SupportProblem(
        transformed.response,
        data.design,
        data.column_names,
        None,
        sample.positions,
        data.weight_values,
        transformed.offset,
        variance,
        sample.omega,
    )


def _ledger(sample: OrderSample) -> RowLedger:
    if sample.separation is not None:
        return sample.separation
    rows = OrderRows(
        sample.omega,
        sample.positive_only,
        sample.conditioned,
        sample.positions,
        sample.retained_index,
        sample.codes,
    )
    return ledger_of(rows, sample.missing, replicas_of(sample.data, rows))


def _remove(
    sample: OrderSample, base: SampleBase, step: SupportResult
) -> tuple[OrderSample, RowLedger | None]:
    positions = step.positions
    if not positions.size:
        return sample, None
    ledger = _ledger(sample).exclude(positions, SEPARATED)
    if not ledger.count:
        return sample, ledger
    return after_separation(sample, base, ledger), None


def separation(
    sample: OrderSample,
    base: SampleBase,
    variance: Family,
    controls: SupportControls = BASELINE,
) -> OrdinarySeparation:
    """Complete the characterized separation step using only checked deletions.

    ``controls``: :data:`BASELINE`, or its bounded form after a light screen flagged
    a row (R85, :func:`~powermean.solve.support_light.flagged_controls`).
    """
    if not np.any(sample.problem.response == 0):
        return OrdinarySeparation(sample)
    if _positive_rank(sample, sample.problem.response > 0):
        return OrdinarySeparation(sample, full_rank=True)
    steps: list[SupportResult] = []
    while True:
        result = analyze_support(_support_problem(sample, variance), controls)
        steps.append(result)
        sample, exhausted = _remove(sample, base, result)
        if exhausted is not None or result.status != "partial":
            return OrdinarySeparation(sample, tuple(steps), exhausted)


def ppml_separated(
    sample: OrderSample, base: SampleBase
) -> tuple[OrderSample, tuple[LightScreen, ...]] | None:
    """PPML's exact separation on a sample of a family outside the M1.7 cone (R80).

    ``tau = 2`` or ``tau`` outside ``[1, 2]`` without fixed effects, after the light
    screens flagged a row: the screens detect PPML's separation (Stata's
    ``gppmlhdfe`` applies them at every power), so the exact analysis of that
    separation decides which rows are removed.  Its rows are returned as masks over
    each step's sample (:class:`LightScreen` records with the note ``"exact ppml"``),
    which :func:`replay_light` binds; the analysis is not run again.  ``None`` when
    the bounded analysis (R85) ends without completing and without removing a row.
    """
    # Only the columns the collinearity check keeps on these rows (D2: a regressor
    # it omits cannot justify removing rows); the check as the route runs it.
    data = sample.data
    analysis = analyze_collinearity(
        CollinearityProblem(data.design, data.column_names, sample.positions, None),
        None,
        mode="drop",
    )
    reasons = analysis.reasons if analysis.status == COMPLETE else None
    kept = [j for j, reason in enumerate(reasons or ()) if reason is None]
    screened = (
        without_columns(sample, kept)
        if reasons is not None and kept and len(kept) < len(reasons)
        else sample
    )
    found = separation(screened, base, PowerVariance(1.0), flagged_controls(BASELINE))
    if found.unresolved and found.sample.count == screened.count:
        return None
    records: list[LightScreen] = []
    current = sample
    for step in found.steps:
        mask = np.isin(current.positions, step.positions)
        if not mask.any():
            continue
        record = LightScreen(mask, notes=("exact ppml",))
        records.append(record)
        current = _excluded(current, base, record)
    return current, tuple(records)


def unconfirmed(
    sample: OrderSample, base: SampleBase, screen: LightScreen
) -> tuple[OrderSample, tuple[LightScreen, ...]]:
    """The rows a light screen flagged, removed unconfirmed (R85).

    When the bounded exact analysis does not decide, the flagged rows are removed
    as Stata removes them, recorded with the note ``"unconfirmed"``.
    """
    record = LightScreen(screen.removed, notes=(UNCONFIRMED,))
    return _excluded(sample, base, record), (record,)


def _excluded(
    sample: OrderSample, base: SampleBase, screen: LightScreen
) -> OrderSample:
    if type(screen) is not LightScreen or screen.removed.shape != (sample.count,):
        raise ValueError("a light screen must mark the rows of its own sample")
    positions = indices(sample.positions[screen.removed])
    return after_separation(sample, base, _ledger(sample).exclude(positions, SEPARATED))


def replay_light(
    initial: OrderSample, base: SampleBase, screens: tuple[LightScreen, ...]
) -> OrderSample:
    """The sample the light screens' recorded rows leave, from ``initial``.

    The rows each screen marked are removed in order, as :func:`light_screened`
    removed them; the screens are not run again (no internal re-check, R20).
    """
    sample = initial
    for screen in screens:
        if not screen.removed.any():
            raise ValueError("a recorded light screen removes rows")
        sample = _excluded(sample, base, screen)
    return sample


def replay_separation(
    initial: OrderSample,
    base: SampleBase,
    variance: Family,
    steps: tuple[SupportResult, ...],
) -> OrdinarySeparation:
    """Rebind each claimed deletion to the original equation and checked evidence."""
    sample, exhausted = initial, None
    for index, step in enumerate(steps):
        require_current(step, _support_problem(sample, variance))
        if step.controls not in (BASELINE, flagged_controls(BASELINE)):
            raise ValueError("the support controls must match the ordinary fit")
        checked = replace(step)
        sample, exhausted = _remove(sample, base, checked)
        if (exhausted is not None or checked.status != "partial") != (
            index + 1 == len(steps)
        ):
            raise ValueError("the support evidence does not end on the admitted sample")
    return OrdinarySeparation(sample, steps, exhausted)


def gamma_problem(sample: OrderSample, variance: PowerVariance) -> GammaProblem:
    """Use the original coordinates, typed weights and transformed offsets."""
    data, transformed = sample.data, sample.problem
    weights = data.weights
    if weights is None:
        weights = ObservationWeights(np.ones(sample.count))
    return GammaProblem(
        transformed.response,
        data.design,
        data.column_names,
        None,
        sample.positions,
        weights,
        transformed.offset,
        variance,
        sample.omega,
    )


def recession(sample: OrderSample, variance: PowerVariance) -> GammaResult | None:
    """Return an unresolved or directional refusal before the ordinary Gamma solve."""
    # The actual ordinary sample already validated every outcome and positive weight.
    if sample.omega == 1.0 and np.all(sample.problem.response > 0):
        return None
    return ordinary_recession(gamma_problem(sample, variance), BASELINE.lp)
