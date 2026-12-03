"""The ordered sample composition of steps 1 to 9, coordinated, private (task M1.10).

``design/02_computation.md``, Sections 2 to 4 and 8.4; ``DESIGN.md``, Section 6.1;
decisions D14, D41, D51 and D68 to D72; the reviewed outline
``plan/evidence/M1.10_contract.txt``, its reviews, the terminal-interface readiness, the
adoption record and correction A (``plan/evidence/M1.10_revision_A.txt``).  The
accepted parts are called unchanged; no public name, option, default, message,
tolerance or route is added (the public preparation still refuses fixed effects,
decision D41).  The request, invocation and round records and the problems of the
current rows are :mod:`powermean.interface.sample_records`, whose names this module
still provides.

Order (outline Section 2).  Steps 3 and 4 (:func:`powermean.data.retained.
select_order`) with their refusals, and the exact weights of their rows validated once,
so that no later exclusion hides an outcome or weight error; the blocks encoded on those
rows.  Then rounds: steps 5 and 6 to their fixed point
(:func:`powermean.data.sample_fe.close`); the accepted transform of the current rows
only; for ``omega != 0`` with the power family on ``[1, 2)`` or NB2, one M1.7
invocation with the explicit requested controls (``BASELINE``, or a trigger's
``TIGHTER``).  An admitted witnessed union ``S`` removes exactly its rows, partial or
complete, and a new round starts; a complete invocation with ``S`` empty ends the
rounds; any other ends the composition unresolved, nothing removed.  At ``tau = 2`` one
M1.8 invocation follows the closure: a recession is the specified existence failure,
never a deletion; ``omega = 0`` has no cone.  For zero-containing GPML samples, the
identified-coordinate repair runs the same M1.9 invocation first, constructs the
active sample and its exact FE basis once, and supplies those coordinates to M1.8.
Every original column remains in M1.8's fresh primal and dual checks. A failed
existence check never publishes that provisional sample. Other samples keep M1.9
after M1.8. Every removal lowers the physical rows, which bounds the rounds; no
diagnostic is retried.

One walk, two evidences (correction A).  :func:`_walk` is that order, deterministic: it
forms each diagnostic's problem from the current rows and takes the invocation from an
evidence, either fresh (:func:`prepare_sample`: each accepted analysis called once,
its result admitted by the invocation record) or an outcome's own record, served in
order and required to be on the walk's own problem with the request's controls.
:class:`SampleOutcome`'s ordinary constructor admits it only if the walk over its
own invocations, from its prepared frame, request and origin, reproduces its status,
final ledger, closures, invocations and sample; nothing is analyzed again.  So no
foreign frame, stale history, relabelled failure, edited ledger or other sample is
published or reused.  The private owned producer publishes the exact fields of its
fresh admitted walk.  Correction B compares ledgers by every group of step 2's
account, and samples by their source blocks too, with original level labels, so that
another attribution of a missing row or another level map is not this outcome's.
Correction C keeps every support invocation's evidence in owned copies
(:mod:`powermean.interface.sample_evidence`), and derives the blocks of every round
from the walk's source, the owned labels of the prepared effects on the rows of steps
3 and 4, so that labels whose equality is identity compose through that relation while
a source of other labels or another frame is still refused.  The parent composer's
private routes (``_start``, ``_current``, ``_support``,
``_recession``, ``_collinearity``, ``_rounds``, ``_compose`` and their records and
aliases) are provided with their signatures, each the current implementation or a
delegation to it.

Outcomes.  ``complete`` publishes the sample; ``empty`` (no row before steps 5 to 7),
``not_identified`` (steps 5 to 7 removed every row: each remaining observation was
separated or alone in a level, so that no slope is identified, the outcome that
``ppmlhdfe`` reports as insufficient observations, error 2001),
``separation_unresolved``,
``no_finite_root``, ``recession_unresolved``, ``collinearity_refused`` (error mode:
the complete proposed reasons, none applied, a private policy refusal, not
``identification.rank_deficient``) and ``collinearity_unresolved`` keep the honest
intermediate ledger and every invocation's own problem, controls, result and work, and
publish no sample.  A trigger (:func:`reprepare_sample`) starts from a completed sample
of the same prepared frame and request, with new explicit controls only, and returns a
new outcome; the previous one is never changed.

Recording (task M1.11; the M1.11 sample bridge and partial trace).
:func:`reprepare_recorded` is that trigger with a
:class:`~powermean.interface.sample_records.SampleRecorder`: one route
(:func:`_triggered`, :func:`_composed`, :func:`_walk`, :func:`_steps`, :class:`_Fresh`)
takes an optional recorder, which the call binds when it enters and hands each stage
entered, each closure, each analysis as returned and as admitted, and the admitted
outcome; :func:`reprepare_sample` and :func:`_compose` keep their signatures and pass
none, and an outcome's admission replays its walk without one.
:func:`admitted_outcome` (correction A) is this coordinator's admission of a recorded
call's outcome for a solver that holds the record through the lower views of
:mod:`powermean.solve.profiled_trigger`: the call's origin, its derived request and the
outcome's recorded walk, admitted as an outcome's construction admits them, nothing
analyzed or recorded.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import Any, Literal, NamedTuple, cast

import numpy as np
import pandas as pd

from powermean._prepare.compose import PreparedFrame
from powermean.data.collinearity import (
    COMPLETE,
    REFUSED,
    CollinearityProblem,
    DiagnosticControls,
    _RankProjection,
    analyze_collinearity,
)
from powermean.data.retained import OrderRows, OrderSample
from powermean.data.sample_fe import (
    SEPARATED,
    Closure,
    FESample,
    RowLedger,
    _fixed_original,
    close,
    final_sample,
)
from powermean.data.sample_fe_source import _owned_source_original
from powermean.data.sample_fe_state import (
    _final_owned_sample,
    _same_design,
    same_bits,
    same_data,
    same_missing,
    same_transform,
)
from powermean.fe.certificate_basis import CertificateBasis, _prepare_fit_basis
from powermean.formula.frame import literal_intercept_column
from powermean.interface.sample_records import (
    BINDING,
    UNBOUND,
    VARIANCE,
    CollinearityInvocation,
    Current,
    Evidence,
    Family,
    OwnedStart,
    RecessionInvocation,
    Recorded,
    RecordedTrace,
    Round,
    Rows,
    SampleRecorder,
    SampleRequest,
    Start,
    SupportInvocation,
    _cone,
    _numeric_start,
    _rows_of,
    collinearity_problem,
    current,
    gamma_problem,
    same_grouping,
    source_of,
    start,
    support_problem,
    witnessed,
)
from powermean.model.order import IndexArray, transform_problem
from powermean.model.variance import PowerVariance
from powermean.solve.profiled_trigger import TraceView
from powermean.solve.support import BASELINE as SUPPORT_BASELINE
from powermean.solve.support import SupportControls
from powermean.solve.support import analyze_sample_support as analyze_support
from powermean.solve.support_gamma import (
    EXACT_OVERLAP,
    GammaProblem,
    GammaResult,
    analyze_recession,
    overlap_first,
)
from powermean.solve.support_gamma_overlap import GammaOverlap
from powermean.solve.support_light import (
    FLAGGED_ATTEMPTS,
    UNCONFIRMED,
    LightScreen,
    flagged_controls,
    light_separation,
)
from powermean.solve.support_lp import LPControls
from powermean.solve.support_problem import SupportProblem, indices

# The names of this module and of the records that correction A moved from it, with the
# parent's private routes (correction B).
__all__ = [
    "BINDING",
    "STATUSES",
    "UNBOUND",
    "VARIANCE",
    "CollinearityInvocation",
    "Family",
    "RecessionInvocation",
    "Round",
    "Rows",
    "SampleOutcome",
    "SampleRequest",
    "SupportInvocation",
    "_Current",
    "_Start",
    "_collinearity",
    "_compose",
    "_cone",
    "_current",
    "_recession",
    "_rounds",
    "_rows_of",
    "_start",
    "_support",
    "analysis_record",
    "deferred_analysis",
    "light_screen",
    "light_screens",
    "prepare_sample",
    "reprepare_sample",
    "unconfirmed_rows",
]
STATUSES = (
    "complete",
    "empty",
    "not_identified",
    "separation_unresolved",
    "no_finite_root",
    "recession_unresolved",
    "collinearity_refused",
    "collinearity_unresolved",
)


# The reasons of steps 5 to 7: a sample that they leave without a row is
# ``not_identified``; ``empty`` is a sample without a row before any of them.
_FE_REMOVALS = ("singleton", "separated_by_fixed_effect", "separated")


class _Trace(NamedTuple):
    """What a walk established: status, final ledger, rounds, invocations, sample."""

    status: str
    ledger: RowLedger
    rounds: tuple[Round, ...]
    recession: RecessionInvocation | None
    collinearity: CollinearityInvocation | None
    sample: FESample | None
    # R39/R54: the family's analysis that the walk deferred to the solve, if any.
    deferred: DeferredAnalysis | None = None
    # R60: the light screens the walk ran in place of the exact M1.7 analysis.
    light: tuple[LightScreen, ...] | None = None


def _entered(recorder: SampleRecorder | None, stage: str) -> None:
    """Record that the walk enters ``stage``, when a recorder is given (M1.11)."""
    if recorder is not None:
        recorder.entry(stage)


def _steps(  # noqa: C901, PLR0912, PLR0915
    prepared: PreparedFrame,
    request: SampleRequest,
    first: Start,
    ledger: RowLedger,
    evidence: Evidence,
    *,
    recorder: SampleRecorder | None = None,
    owned_order: OrderSample | None = None,
    light: list[LightScreen] | None = None,
) -> tuple[str, RowLedger, list[Round], Current | None]:
    """The rounds of steps 5 to 7 to their fixed point, or the status that ends them.

    The blocks of every round derive from the walk's source (correction C).  With
    ``light`` (owner's rulings R60, R61 and R80, every estimator at ``omega != 0``):
    after each closure, Stata's light screens (:func:`~powermean.solve.support_light.
    light_separation`) as detectors, each appended to ``light``.  The rows of the
    two-block graph check (exact for the direction it builds) are removed and a new
    round starts.  When simplex or ReLU flag a row, nothing they flag is removed:
    the exact M1.7 analysis runs from that round on and alone decides, as the walk
    without ``light`` does (for a family outside the M1.7 cone, ``tau = 2`` or
    outside ``[1, 2]``, the analysis of PPML's separation, :func:`_ppml_separation`).
    When they flag nothing, nothing else runs.
    """
    rounds: list[Round] = []
    controls = None if light is not None else request.support
    flagged = unconfirmed = False
    marked = indices(np.zeros(0, dtype=np.intp))
    source = source_of(first)
    while True:
        _entered(recorder, "closure")
        closure = close(
            first.fixed, ledger, first.outcome, keep_singletons=request.keep_singletons
        )
        if recorder is not None:
            recorder.closure(closure)
        ledger = closure.ledger
        if not ledger.count:
            rounds.append(Round(closure, None))
            counts = ledger.counts
            removed = sum(counts[name] for name in _FE_REMOVALS)
            return ("not_identified" if removed else "empty"), ledger, rounds, None
        _entered(recorder, "current")
        if owned_order is not None and np.array_equal(
            ledger.positions, owned_order.positions
        ):
            now = Current(
                ledger,
                owned_order.data,
                owned_order.problem,
                None if first.fixed is None else first.fixed.grouping,
            )
        elif isinstance(first, OwnedStart) and np.array_equal(
            ledger.positions, first.rows.positions
        ):
            data = first.data
            now = Current(
                ledger,
                data,
                transform_problem(data.y, request.omega, offset=data.offset),
                None if first.fixed is None else first.fixed.grouping,
            )
        else:
            now = current(prepared, request.omega, ledger, source)
        if unconfirmed:
            # R85: the flagged rows were removed unconfirmed; the closure only.
            rounds.append(Round(closure, None))
            return "", ledger, rounds, now
        if light is not None and request.omega != 0 and not flagged:
            rows = _detected(now, light, prepared)
            flagged = rows is None
            if flagged:
                marked = indices(now.ledger.positions[light[-1].removed])
            controls = (
                flagged_controls(request.support)
                if flagged and request.support is not None
                else None
            )
        if light is not None and request.omega != 0 and controls is None:
            # Nothing flagged (``rows``: the graph check's rows), or a family
            # outside the M1.7 cone flagged: PPML's exact separation decides.
            if flagged:
                rows = _ppml_separation(now, request)
            if rows is None:
                rows, unconfirmed = _unconfirmed(now, marked, light), True
            rounds.append(Round(closure, None))
            if not rows.size:
                return "", ledger, rounds, now
            ledger = ledger.exclude(rows, SEPARATED)
            continue
        support = None
        if controls is not None:
            _entered(recorder, "support")
            support = evidence.support(support_problem(now, request), controls)
        rounds.append(Round(closure, support))
        if support is None or (
            support.result.status == "complete" and not support.removed.size
        ):
            return "", ledger, rounds, now
        if not support.removed.size and not flagged:
            return "separation_unresolved", ledger, rounds, now
        if not support.removed.size:
            # R85: not decided within the bounded effort: the flagged rows go.
            assert light is not None
            rows, unconfirmed = _unconfirmed(now, marked, light), True
            ledger = ledger.exclude(rows, SEPARATED)
            continue
        ledger = ledger.exclude(support.removed, SEPARATED)


def _unconfirmed(
    now: Current, marked: IndexArray, light: list[LightScreen]
) -> IndexArray:
    """The flagged rows still present, removed without confirmation (R85).

    The rows the screens flagged, as Stata removes them, when the bounded exact
    analysis does not decide; recorded as a screen with the note
    :data:`UNCONFIRMED`, which the provenance and the fit's warning read.
    """
    positions = now.ledger.positions
    mask = np.isin(positions, marked)
    removed = indices(positions[mask])
    light.append(LightScreen(mask, notes=(UNCONFIRMED,), unconfirmed_positions=removed))
    return removed


def unconfirmed_rows(outcome: SampleOutcome | None) -> int:
    """The rows removed without confirmation by the walk of ``outcome`` (R85)."""
    screens = None if outcome is None else light_screens(outcome)
    return sum(int(s.removed.sum()) for s in screens or () if UNCONFIRMED in s.notes)


def _detected(
    now: Current, light: list[LightScreen], prepared: PreparedFrame
) -> IndexArray | None:
    """The light screens as detectors on the current rows (R69, R80).

    ``None`` when simplex or ReLU flag a row: the exact analysis decides.  Otherwise
    the original positions of the rows of the two-block graph check (exact for the
    direction it builds; empty when it removes none or without a zero outcome).
    """
    screen = _light_screen(now, prepared)
    if screen is None:
        return indices(np.zeros(0, dtype=np.intp))
    light.append(screen)
    if screen.simplex or screen.relu:
        return None
    return indices(now.ledger.positions[screen.removed])


def _ppml_separation(now: Current, request: SampleRequest) -> IndexArray | None:
    """The exact M1.7 analysis of PPML's separation on the current rows (R80).

    For a family outside the M1.7 cone (``tau = 2``, ``tau`` outside ``[1, 2]``)
    whose light screens flagged a row: the screens detect PPML's separation (Stata's
    ``gppmlhdfe`` applies them at every power), so the exact analysis of that
    separation, at the package's baseline controls, decides which rows are removed.
    The original positions of its witnessed rows.  An analysis that ends without
    completing removes only the rows it witnessed and refuses nothing: the ``"exact"``
    setting runs no separation analysis for these families, so an unresolved one
    leaves the fit to the solve and its certificate (VERIFY-C89 ``mixcomb 1 1e-6 2``
    at Gamma: certified on its 1,200 rows under ``"exact"`` and on the base).

    The analysis sees only the columns the collinearity check keeps on these rows: a
    regressor it omits cannot justify removing rows (VERIFY-C89 ``randfe 1 1e-6 s``
    at Gamma: Stata, the base and ``"exact"`` keep the 1,200 rows and omit x3).
    ``None`` when the analysis, bounded as after any flag
    (:func:`~powermean.solve.support_light.flagged_controls`), ends without
    completing and without witnessing a row (R85).
    """
    analysis = analyze_collinearity(
        collinearity_problem(now), request.collinearity, mode=request.mode, near=True
    )
    columns = np.arange(now.data.design.shape[1])
    if analysis.status == COMPLETE and analysis.kept is not None:
        columns = np.asarray(analysis.kept, dtype=np.intp)
    z, design, names, grouping, positions = _rows_of(now)
    problem = SupportProblem(
        z,
        design[:, columns],
        tuple(names[j] for j in columns),
        grouping,
        positions,
        now.data.weight_values,
        now.problem.offset,
        PowerVariance(1.0),
        request.omega,
    )
    result = analyze_support(problem, flagged_controls(SUPPORT_BASELINE))
    removed = witnessed(problem, result)
    if result.status != "complete" and not removed.size:
        return None
    return removed


def _light_screen(now: Current, prepared: PreparedFrame) -> LightScreen | None:
    """Stata's light screens on the current rows, ``None`` without a zero outcome."""
    z = now.problem.response
    if not np.any(z == 0):
        return None
    groups = () if now.grouping is None else tuple(b.codes for b in now.grouping.blocks)
    x = now.data.design
    if groups:
        design = prepared._frame.design
        if now.data.column_names == design.columns:
            intercept = literal_intercept_column(design)
            if intercept is not None and np.all(x[:, intercept] == 1.0):
                return light_separation(z, x, groups, simplex_intercept=intercept)
    return light_separation(z, x, groups)


def _finished_sample(
    prepared: PreparedFrame,
    first: Start,
    now: Current,
    collinearity: CollinearityInvocation,
    owned_order: OrderSample | None,
) -> FESample:
    """The existing step 9, once; a pre-LP sample is not published on refusal."""
    analysis, ledger = collinearity.analysis, now.ledger
    assert analysis.reasons is not None
    if owned_order is None and not isinstance(first, OwnedStart):
        return final_sample(
            first.rows,
            ledger,
            base=prepared.base,
            data=now.data,
            problem=now.problem,
            source=None if first.fixed is None else first.fixed.grouping,
            grouping=now.grouping,
            reasons=analysis.reasons,
        )
    return _final_owned_sample(
        first.rows,
        ledger,
        base=prepared.base,
        data=now.data,
        problem=now.problem,
        groups=(
            None if first.fixed is None else first.fixed.grouping,
            now.grouping,
        ),
        reasons=analysis.reasons,
        prepared_design=(
            owned_order.design
            if owned_order is not None and now.data is owned_order.data
            else None
        ),
    )


_DEFERRED = "_deferred_analysis"
_LIGHT = "_light_screens"


def light_screens(outcome: SampleOutcome) -> tuple[LightScreen, ...] | None:
    """The light screens the owned walk of ``outcome`` ran (R60), if it ran them."""
    found = vars(outcome).get(_LIGHT)
    return found if outcome.light_screened else None


def analysis_record(requested: str, outcome: SampleOutcome | None) -> str:
    """What ran before the solve, for the provenance (R61, R80).

    ``"exact"`` on request; ``"light_flagged"`` when a light screen (simplex or ReLU)
    flagged a row and the exact separation analysis decided the rows;
    ``"light_flagged_unresolved"`` when it did not decide within its bounded effort
    and the flagged rows were removed (R85); ``"light"`` when the screens flagged
    nothing (only the closure, the graph check and the screens ran).
    """
    if requested != "light":
        return requested
    if unconfirmed_rows(outcome):
        return "light_flagged_unresolved"
    screens = None if outcome is None else light_screens(outcome)
    flagged = screens is not None and any(s.simplex or s.relu for s in screens)
    return "light_flagged" if flagged else "light"


Verdict = Literal["exists", "refuses", "undecided"]


class DeferredVerdict(NamedTuple):
    """What a deferred analysis decided (owner's rulings R39 and R54).

    ``kind``: ``exists`` (the analysis proves that the estimate exists on this sample:
    an exact positive overlap, or the programs' ``no_recession``), ``refuses`` (the
    walk without deferral ends this sample: a recession witness), ``undecided`` (the
    analysis does not settle it).  ``reason`` is the analysis's own; ``result`` its
    record when the programs ran (reused by the walk without deferral); ``overlap``
    the exact certificate found first; ``seconds`` the wall time it took.
    """

    kind: Verdict
    reason: str
    result: GammaResult | None
    overlap: GammaOverlap | None
    seconds: float


@dataclass(frozen=True, eq=False)
class DeferredAnalysis:
    """The family analysis a walk deferred to the solve, with what it needs.

    Owner's rulings R39 and R54: before the solve only the closure of steps 5 and 6
    (singletons and levels without a positive outcome, the weight of Stata's default
    stage) runs; the fit is solved first, and a certified solution is the proof that
    the estimate exists.  The deferred analysis runs at most once, when the solve does
    not certify (or before a further attempt of a solve that has not certified), on
    exactly the problem that the walk without deferral forms.  ``cone`` names the
    family's analysis (:func:`~powermean.interface.sample_records._cone`); this
    mechanism serves ``"recession"`` (``tau = 2``), where the analysis never removes
    a row, so that the deferred sample is the walk's sample either way.
    """

    cone: str
    now: Current
    request: SampleRequest
    active: Any
    sample: FESample
    basis_native: ModuleType | None
    _basis: CertificateBasis | None = field(default=None, kw_only=True)

    def problem(self) -> GammaProblem:
        """The M1.8 problem, using the held basis of a compatible admitted sample."""
        sample = self.sample
        basis = self._basis
        if basis is None and sample.grouping is not None:
            native = self.basis_native
            basis = (
                _prepare_fit_basis(sample, _native=native, _retain_connectivity=True)
                if _prepare_fit_basis is _EXISTENCE_BASIS_PRODUCER
                else _prepare_fit_basis(sample)
            )
        return gamma_problem(self.now, self.request, active=self.active, basis=basis)

    def analyze(self) -> DeferredVerdict:
        """Run the deferred analysis once, in the cheap order, and keep its verdict.

        At ``tau = 2``: the exact positive overlap first, the two programs only if it
        does not settle the question (:func:`~powermean.solve.support_gamma.
        overlap_first`), under the request's own controls.
        """
        found = vars(self).get("_verdict")
        if found is not None:
            return cast("DeferredVerdict", found)
        if self.cone != "recession":
            raise ValueError("no deferred analysis is defined for this family")
        controls = self.request.recession
        assert controls is not None
        wall = time.perf_counter()
        overlap, result = overlap_first(self.problem(), controls)
        seconds = time.perf_counter() - wall
        if overlap is not None:
            verdict = DeferredVerdict("exists", EXACT_OVERLAP, None, overlap, seconds)
        else:
            assert result is not None
            status = result.status
            kind: Verdict = (
                "exists"
                if status == "no_recession"
                else "undecided"
                if status == "inconclusive"
                else "refuses"
            )
            verdict = DeferredVerdict(kind, result.reason, result, None, seconds)
        object.__setattr__(self, "_verdict", verdict)
        return verdict


# The relative margin of the light screen: a detector, so a loose margin only costs an
# exact analysis (a false flag) and never decides a row or a verdict.
_SCREEN_MARGIN = 1e-9


def light_screen(deferred: DeferredAnalysis) -> dict[str, object] | None:
    """The light pre-solve screen of a deferred sample: what it flags, or ``None``.

    Owner's rulings R39, R44 and R55.  O(n k) arithmetic in floating point on the
    current rows, no program, no basis, no exact arithmetic; a flag runs the family's
    exact analysis before the solve and that analysis alone decides.

    ``"recession"`` (``tau = 2``): for each regressor ``x`` it tests the directions
    that one column spans by itself, ``h = x - min_P x`` and ``h = max_P x - x`` when
    the constant is in the span (an intercept column or any fixed-effect block), else
    ``h = x`` and ``h = -x``: each is non-negative on the positive rows ``P``, so a
    weighted total ``sum a h`` at or below zero (within the relative margin) is a
    negative- or zero-sum recession candidate.  It detects a recession carried by one
    regressor (with the constant); it cannot detect one that needs a combination of
    regressors or of regressors and effect levels (the FE-structured recessions of
    SCAN-C, section 6).  A single effect level adds nothing to the closure: with the
    constant, ``h = 1 - 1_l`` has a positive total, and ``-1_l`` is non-negative on
    ``P`` only for a level without a positive outcome, which step 6 already removes.
    """
    if deferred.cone != "recession":
        return None
    now = deferred.now
    z = now.problem.response
    design = now.data.design
    weights = now.data.weight_values
    positive = z > 0
    if not positive.any() or positive.all() or not design.shape[1]:
        return None
    total = float(np.sum(weights))
    constant = now.grouping is not None or any(
        np.ptp(design[:, j]) == 0 and design[0, j] != 0 for j in range(design.shape[1])
    )
    flagged = []
    for j in range(design.shape[1]):
        x = design[:, j]
        if not np.any(x):
            continue
        on_p = x[positive]
        low, high = float(on_p.min()), float(on_p.max())
        mass = float(weights @ x)
        scale = _SCREEN_MARGIN * float(weights @ np.abs(x))
        if constant:
            if np.ptp(x) == 0:
                continue
            below = mass - low * total <= scale * (1 + abs(low))
            above = high * total - mass <= scale * (1 + abs(high))
        else:
            below = low >= 0 and mass <= scale
            above = high <= 0 and -mass <= scale
        if below or above:
            flagged.append(j)
    if not flagged:
        return None
    names = now.data.column_names
    return {"kind": "single_column", "columns": tuple(names[j] for j in flagged)}


_EXISTENCE_BASIS = "_existence_basis"
_EXISTENCE_BASIS_PRODUCER = _prepare_fit_basis


def _basis_for_recession(
    sample: FESample,
    native: ModuleType | None,
) -> CertificateBasis | None:
    """The same current-sample FE construction later consumed by fitting."""
    if sample.grouping is None:
        return None
    basis = (
        _prepare_fit_basis(sample, _native=native, _retain_connectivity=True)
        if _prepare_fit_basis is _EXISTENCE_BASIS_PRODUCER
        else _prepare_fit_basis(sample)
    )
    object.__setattr__(sample, _EXISTENCE_BASIS, (basis, native))
    return basis


def _walk(  # noqa: PLR0913, PLR0915
    prepared: PreparedFrame,
    request: SampleRequest,
    ledger: RowLedger | None,
    evidence: Evidence,
    *,
    recorder: SampleRecorder | None = None,
    start_state: Start | None = None,
    owned_order: OrderSample | None = None,
    basis_native: ModuleType | None = None,
    defer_existence: bool = False,
    light_screens: bool = False,
) -> _Trace:
    """Current sample; zero-containing GPML reuses identification before its LPs.

    With ``defer_existence`` (owner's ruling R39), a zero-containing GPML sample is
    completed without the recession analysis and without the FE basis built for it:
    the fit is solved first, a certified solution is the proof that the estimate
    exists, and :func:`deferred_existence` runs only after a solve that does not
    certify.  The analysis never removes a row, so the sample is the same.
    """
    first = start(prepared, request) if start_state is None else start_state
    initial = first.ledger if ledger is None else ledger
    screens: list[LightScreen] | None = [] if light_screens else None
    status, ledger, found, now = _steps(
        prepared,
        request,
        first,
        initial,
        evidence,
        recorder=recorder,
        owned_order=owned_order,
        light=screens,
    )
    known = (ledger, tuple(found))
    light = None if screens is None else tuple(screens)
    if now is None or status:
        return _Trace(status, *known, None, None, None, None, light)
    controls = request.recession
    recession = collinearity = None
    sample = None
    basis = None
    # Routing only. D79 still freshly admits and checks its all-positive domain.
    identified = controls is not None and bool(np.any(now.problem.response == 0))
    if identified:
        _entered(recorder, "collinearity")
        collinearity = evidence.collinearity(
            collinearity_problem(now),
            request.collinearity,
            request.mode,
        )
        analysis = collinearity.analysis
        if analysis.status != COMPLETE:
            status = (
                "collinearity_refused"
                if analysis.status == REFUSED
                else "collinearity_unresolved"
            )
            return _Trace(status, *known, None, collinearity, None, None, light)
        _entered(recorder, "sample")
        sample = _finished_sample(prepared, first, now, collinearity, owned_order)
        # Step 9 has admitted the canonical grouping used by this sample's basis.
        now = replace(now, grouping=sample.grouping)
        basis = (
            _basis_for_recession(sample, basis_native)
            if type(evidence) is _Fresh and not defer_existence
            else None
        )
    deferred = None
    if controls is not None and identified and defer_existence:
        assert collinearity is not None
        assert sample is not None
        deferred = DeferredAnalysis(
            "recession", now, request, collinearity.analysis.kept, sample, basis_native
        )
    if controls is not None and deferred is None:
        _entered(recorder, "recession")
        if identified and type(evidence) is _Fresh:
            assert collinearity is not None
            problem = gamma_problem(
                now,
                request,
                active=collinearity.analysis.kept,
                basis=basis,
            )
        elif type(evidence) is Recorded and evidence.recession_coordinates is not None:
            problem = gamma_problem(
                now,
                request,
                coordinates=evidence.recession_coordinates,
            )
        else:
            problem = gamma_problem(now, request)
        recession = evidence.recession(problem, controls)
    kind = "no_recession" if recession is None else recession.result.status
    if kind != "no_recession":
        status = "recession_unresolved" if kind == "inconclusive" else "no_finite_root"
        return _Trace(status, *known, recession, collinearity, None, None, light)
    if collinearity is None:
        _entered(recorder, "collinearity")
        problem = collinearity_problem(now)
        if (
            type(evidence) is _Fresh
            and evidence.rank_projection is not None
            and light == ()
            and now.data.weights is None
            and now.grouping is not None
            and len(now.grouping.blocks) in (3, 4)
        ):
            # The completed default light walk recorded no zero-outcome screen.
            collinearity = evidence.collinearity(
                problem, request.collinearity, request.mode, _offer_rank=True
            )
        else:
            collinearity = evidence.collinearity(problem, request.collinearity, request.mode)
    analysis = collinearity.analysis
    status = (
        "collinearity_refused"
        if analysis.status == REFUSED
        else "collinearity_unresolved"
    )
    if analysis.status == COMPLETE and analysis.reasons is not None:
        status = "complete"
        if sample is None:
            _entered(recorder, "sample")
            sample = _finished_sample(prepared, first, now, collinearity, owned_order)
    return _Trace(status, *known, recession, collinearity, sample, deferred, light)


class _Fresh:
    """The accepted analyses, each called once, their results admitted on record.

    With a recorder (task M1.11), each result is recorded as returned, before its
    admission, and the invocation once admitted.  With ``warm`` (the fixed-effect
    log-OLS route, ruling 79), the collinearity analysis starts its absorption from
    the coefficients of ``within``.
    """

    def __init__(
        self,
        recorder: SampleRecorder | None = None,
        *,
        warm: bool = False,
        known: GammaResult | None = None,
        rank_projection: _RankProjection | None = None,
        reuse_flagged_support_design: bool = False,
    ) -> None:
        self.recorder = recorder
        self.warm = warm
        # R39: the result of a deferred analysis of this very problem and these
        # controls (DeferredAnalysis), admitted below as any fresh result is.
        self.known = known
        self.rank_projection = rank_projection
        self.reuse_flagged_support_design = reuse_flagged_support_design

    def support(
        self, problem: SupportProblem, controls: SupportControls
    ) -> SupportInvocation:
        """One fresh M1.7 analysis of ``problem``, admitted before any use."""
        if (
            self.reuse_flagged_support_design
            and analyze_support is _ORIGINAL_SUPPORT
            and controls.ir.max_attempts <= FLAGGED_ATTEMPTS
        ):
            result = analyze_support(problem, controls, _reuse_rectifier_design=True)
        else:
            result = analyze_support(problem, controls)
        recorder = self.recorder
        if recorder is not None:
            recorder.raw("support", problem, controls, result)
        found = SupportInvocation(problem, controls, result, witnessed(problem, result))
        if recorder is not None:
            recorder.admitted("support", found)
        return found

    def recession(
        self, problem: GammaProblem, controls: LPControls
    ) -> RecessionInvocation:
        """One fresh M1.8 analysis of ``problem``, admitted before any use.

        A ``known`` result of a deferred analysis is used in place of a second
        identical analysis only when it is bound to the same problem, bit for bit
        (rows, columns, coordinates, grouping), and to the same controls.
        """
        known = self.known
        if (
            known is not None
            and known.problem.same(problem)
            and same_grouping(known.problem.grouping, problem.grouping)
            and known.controls == controls
        ):
            result = known
        else:
            result = analyze_recession(problem, controls)
        recorder = self.recorder
        if recorder is not None:
            recorder.raw("recession", problem, controls, result)
        found = RecessionInvocation(problem, controls, result)
        if recorder is not None:
            recorder.admitted("recession", found)
        return found

    def collinearity(
        self,
        problem: CollinearityProblem,
        controls: DiagnosticControls | None,
        mode: str,
        *,
        _offer_rank: bool = False,
    ) -> CollinearityInvocation:
        """One fresh M1.9 analysis of ``problem``, bound to its own inputs."""
        if _offer_rank:
            analysis = analyze_collinearity(
                problem, controls, mode=mode, near=True, _project=self.rank_projection
            )
            return CollinearityInvocation._from_owned(problem, controls, mode, analysis)
        analysis = analyze_collinearity(
            problem, controls, mode=mode, near=True, warm=self.warm
        )
        recorder = self.recorder
        if recorder is not None:
            recorder.raw("collinearity", problem, controls, analysis)
        found = CollinearityInvocation(problem, controls, mode, analysis)
        if recorder is not None:
            recorder.admitted("collinearity", found)
        return found


def same_ledger(a: RowLedger, b: RowLedger) -> bool:
    """Whether two ledgers hold the same rows, causes, inverse, diagnostics, counts.

    Step 2's diagnostics are compared group by group (correction B), not by union.
    """
    arrays = ("codes", "blocks", "positions", "retained_index")
    same = all(same_bits(getattr(a, name), getattr(b, name)) for name in arrays)
    same &= same_missing(a.missing, b.missing)
    if a.replicas is None or b.replicas is None:
        return same and a.replicas is None and b.replicas is None
    return same and same_bits(a.replicas, b.replicas)


def _same_closure(a: Closure, b: Closure) -> bool:
    """Whether two closures made the same visits, separations and ledger."""

    def steps(closure: Closure) -> list[object]:
        found: list[object] = []
        for one in closure.passes:
            found += [(visit.block, visit.removed.tolist()) for visit in one.visits]
            separation = one.separation
            if separation is not None:
                levels = [level.tolist() for level in separation.levels]
                found += [separation.removed.tolist(), separation.blocks.tolist()]
                found.append(levels)
            found.append(separation is None)
        return found

    same = len(a.passes) == len(b.passes) and steps(a) == steps(b)
    return same and same_ledger(a.ledger, b.ledger)


def _same_sample(a: FESample | None, b: FESample | None) -> bool:
    """Whether two completed samples hold the same rows, base, record, blocks, maps.

    The blocks of the final rows and their source, with original level labels.
    """
    if a is None or b is None:
        return a is None and b is None
    found = (a.omega, a.positive_only, a.conditioned, a.reasons)
    same = found == (b.omega, b.positive_only, b.conditioned, b.reasons)
    same = same and a.base is b.base and same_ledger(a.ledger, b.ledger)
    same = same and same_grouping(a.source, b.source)
    return same and same_data(a.data, b.data) and same_grouping(a.grouping, b.grouping)


@dataclass(frozen=True, eq=False)
class SampleOutcome:
    """One composition: its status, ledger, rounds, invocations and sample.

    ``sample`` is present exactly when ``status`` is ``complete``; ``origin`` is the
    completed outcome of the same prepared frame and request that a trigger started
    from; ``existence_deferred`` says that the walk deferred the zero-containing GPML
    recession analysis to the solve (owner's ruling R39, :func:`_walk`), so that no
    recession invocation is held.  ``ValueError`` unless the walk over the outcome's
    own invocations reproduces it (module docstring).
    """

    request: SampleRequest
    prepared: PreparedFrame
    status: str
    ledger: RowLedger
    rounds: tuple[Round, ...]
    recession: RecessionInvocation | None = None
    collinearity: CollinearityInvocation | None = None
    sample: FESample | None = None
    origin: SampleOutcome | None = None
    existence_deferred: bool = False
    light_screened: bool = False

    def __post_init__(self) -> None:
        """``ValueError`` for an unknown status, a sample of another, or no binding."""
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        if (self.sample is not None) != (self.status == "complete"):
            raise ValueError("only a complete outcome has a sample")
        object.__setattr__(self, "rounds", tuple(self.rounds))
        initial = self._initial()
        trace = _walk(
            self.prepared,
            self.request,
            initial,
            Recorded(self.rounds, self.recession, self.collinearity),
            defer_existence=self.existence_deferred is True,
            light_screens=self.light_screened is True,
        )
        if not self._reproduced(trace):
            raise ValueError(UNBOUND)

    def _initial(self) -> RowLedger | None:
        """The ledger the walk starts from: a trigger's earlier one, else none."""
        parts = (
            type(self.prepared) is PreparedFrame,
            type(self.request) is SampleRequest,
            isinstance(self.ledger, RowLedger),
            all(isinstance(found, Round) for found in self.rounds),
            isinstance(self.recession, RecessionInvocation | None),
            isinstance(self.collinearity, CollinearityInvocation | None),
            isinstance(self.sample, FESample | None),
            type(self.existence_deferred) is bool,
            type(self.light_screened) is bool,
        )
        if not all(parts):
            raise ValueError(UNBOUND)
        origin = self.origin
        if origin is None:
            return None
        before = origin.sample if isinstance(origin, SampleOutcome) else None
        if before is None or origin.prepared is not self.prepared:
            raise ValueError(UNBOUND)
        request = self.request
        triggered = replace(
            origin.request, support=request.support, recession=request.recession
        )
        if triggered != request:
            raise ValueError(UNBOUND)
        return before.ledger

    def _reproduced(self, trace: _Trace) -> bool:
        """Whether the walk's status, ledger, rounds, invocations, sample are these."""
        rounds = len(trace.rounds) == len(self.rounds) and all(
            a.support is b.support and _same_closure(a.closure, b.closure)
            for a, b in zip(trace.rounds, self.rounds, strict=False)
        )
        same = rounds and trace.status == self.status
        same = same and same_ledger(trace.ledger, self.ledger)
        same = same and trace.recession is self.recession
        same = same and trace.collinearity is self.collinearity
        same = same and (trace.deferred is not None) is self.existence_deferred
        same = same and (trace.light is not None) is self.light_screened
        return same and _same_sample(trace.sample, self.sample)

    @property
    def support(self) -> tuple[SupportInvocation, ...]:
        """Every M1.7 invocation, in order."""
        return tuple(r.support for r in self.rounds if r.support is not None)

    def labels(self) -> pd.Index[Any]:
        """The user's labels of the current rows, by position, a fresh owned copy."""
        return self.prepared.labels.take(self.ledger.positions)


def _composed(
    prepared: PreparedFrame,
    request: SampleRequest,
    ledger: RowLedger | None,
    origin: SampleOutcome | None,
    recorder: SampleRecorder | None,
    *,
    light_screens: bool = False,
    defer_existence: bool = False,
) -> SampleOutcome:
    """A fresh walk from the prepared frame, or from ``ledger``, a completed sample's.

    The outcome binds ``ledger`` to ``origin`` (the steps 3 and 4 without one).  With
    a recorder, the walk's events and the outcome's admission are recorded; its
    admission replays the walk on the outcome's own record without it.
    ``light_screens`` and ``defer_existence`` are the walk's (R54, R60): the
    outcome records them and its admission replays them.
    """
    found = _walk(
        prepared,
        request,
        ledger,
        _Fresh(recorder),
        recorder=recorder,
        light_screens=light_screens,
        defer_existence=defer_existence,
    )
    _entered(recorder, "outcome")
    outcome = SampleOutcome(
        request,
        prepared,
        *found[:6],
        origin=origin,
        existence_deferred=found.deferred is not None,
        light_screened=found.light is not None,
    )
    object.__setattr__(outcome, _DEFERRED, found.deferred)
    object.__setattr__(outcome, _LIGHT, found.light)
    if recorder is not None:
        recorder.final(outcome)
    return outcome


def _compose(
    prepared: PreparedFrame,
    request: SampleRequest,
    ledger: RowLedger | None,
    origin: SampleOutcome | None,
) -> SampleOutcome:
    """A fresh walk from the prepared frame, or from ``ledger``, a completed sample's.

    The outcome binds ``ledger`` to ``origin`` (the steps 3 and 4 without one).
    """
    return _composed(prepared, request, ledger, origin, None)


# ------------------------------------- the parent composer's private routes (B)

_Start = Start
_Current = Current
_start = start


def _current(
    prepared: PreparedFrame, request: SampleRequest, ledger: RowLedger
) -> Current:
    """The record, transform and blocks of the current rows (:func:`current`)."""
    return current(prepared, request.omega, ledger)


def _support(
    current: Current, request: SampleRequest, controls: SupportControls
) -> SupportInvocation:
    """One fresh admitted M1.7 analysis of the current rows."""
    return _Fresh().support(support_problem(current, request), controls)


def _recession(
    current: Current, request: SampleRequest, controls: LPControls
) -> RecessionInvocation:
    """One fresh admitted M1.8 analysis of the current rows."""
    return _Fresh().recession(gamma_problem(current, request), controls)


def _collinearity(current: Current, request: SampleRequest) -> CollinearityInvocation:
    """One fresh M1.9 analysis of every original column and block of these rows."""
    problem = collinearity_problem(current)
    return _Fresh().collinearity(problem, request.collinearity, request.mode)


def _rounds(
    prepared: PreparedFrame, request: SampleRequest, start: Start, ledger: RowLedger
) -> tuple[str, RowLedger, list[Round], Current | None]:
    """The rounds of steps 5 to 7 with fresh analyses (:func:`_steps`)."""
    return _steps(prepared, request, start, ledger, _Fresh())


def prepare_sample(
    prepared: PreparedFrame,
    request: SampleRequest,
    *,
    light_screens: bool = True,
    defer_existence: bool = True,
) -> SampleOutcome:
    """The ordered sample of a prepared frame under explicit controls.

    Parameters
    ----------
    prepared : PreparedFrame
        The owned frame, its base and its fixed-effect labels; never changed.
    request : SampleRequest
        The order, domain, family and every diagnostic's explicit controls.
    light_screens, defer_existence : bool
        The walk of a fit at ``sample_analysis="light"`` by default (owner's rulings
        R60, R61, R68): after each closure the graph check and Stata's light screens,
        which remove the rows they flag, in place of the exact separation analysis;
        the ``tau = 2`` existence analysis deferred (recorded, not run).  Both
        ``False`` is the walk of ``sample_analysis="exact"``.

    Returns
    -------
    SampleOutcome
        The status, the ledger, every invocation and, when complete, the sample.

    Raises
    ------
    SampleError, ValueError, TypeError
        The accepted refusals of steps 3 and 4 and of the exact weights; a
        ``ValueError`` for stale or edited diagnostic evidence.
    FloatingPointError
        A transform of a current row that is not representable.
    SpecificationError
        A formula with instruments (milestone M4).
    """
    if type(prepared) is not PreparedFrame or type(request) is not SampleRequest:
        raise TypeError("prepare_sample takes a PreparedFrame and a SampleRequest")
    if light_screens or defer_existence:
        return _composed(
            prepared,
            request,
            None,
            None,
            None,
            light_screens=light_screens,
            defer_existence=defer_existence,
        )
    return _compose(prepared, request, None, None)


def _prepare_owned_sample(
    prepared: PreparedFrame,
    request: SampleRequest,
    *,
    order_parts: tuple[OrderSample, OrderRows] | None = None,
    retain_start_data: bool = False,
    basis_native: ModuleType | None = None,
    defer_existence: bool = False,
    known: GammaResult | None = None,
    light_screens: bool = False,
    rank_projection: _RankProjection | None = None,
    reuse_flagged_support_design: bool = False,
) -> SampleOutcome:
    """One fresh walk on a NORMAL operation's already owned canonical boundary.

    Every sample/scientific analysis and invocation admission remains in _walk.
    Its exact returned fields need no second reconstruction to authenticate our
    own construction. Public prepare_sample/SampleOutcome and foreign/triggered
    entries keep their existing full replay and mutation checks.
    ``defer_existence`` is the walk's (owner's ruling R39); ``known`` the result of
    a deferred analysis of the same sample (:class:`DeferredAnalysis`), reused by the
    walk only on the identical problem and controls.
    """
    first = _numeric_start(
        prepared, request, order_parts=order_parts, retain_start_data=retain_start_data
    )
    # The collinearity analysis starts cold on every route: from within's start its
    # decisions moved at their thresholds on near-collinear and nested designs.
    found = _walk(
        prepared,
        request,
        None,
        _Fresh(
            known=known,
            rank_projection=rank_projection,
            reuse_flagged_support_design=light_screens and reuse_flagged_support_design,
        ),
        start_state=first,
        owned_order=None if order_parts is None else order_parts[0],
        basis_native=basis_native,
        defer_existence=defer_existence,
        light_screens=light_screens,
    )
    return _owned_outcome(prepared, request, found)


def _reuse_owned_power_sample(
    previous: SampleOutcome, request: SampleRequest
) -> SampleOutcome | None:
    """Reuse this operation's completed walk where the target admits its steps.

    A power change alone leaves closure, graph removals and identification
    unchanged. A flagged exact separation, a recession analysis and changed
    row controls require the destination's own admission. An exact support
    analysis that removed nothing leaves the rank-only target's closure intact.
    """
    original = previous.request
    screens = light_screens(previous)
    if (
        not _owned_sample_walk_original()
        or previous.status != "complete"
        or previous.origin is not None
        or original.recession is not None
        or request.recession is not None
        or type(original.variance) is not PowerVariance
        or type(request.variance) is not PowerVariance
        or replace(original, variance=request.variance, support=request.support)
        != request
    ):
        return None
    rounds = previous.rounds
    if screens is None:
        if request.support is not None or len(rounds) != 1:
            return None
        carried = rounds[0]
        invocation = carried.support
        if invocation is not None and invocation.removed.size:
            return None
        rounds = (Round(carried.closure, None),)
    elif previous.support or any(screen.simplex or screen.relu for screen in screens):
        return None
    found = _Trace(
        previous.status,
        previous.ledger,
        rounds,
        None,
        previous.collinearity,
        previous.sample,
        None,
        screens,
    )
    return _owned_outcome(previous.prepared, request, found)


def _owned_outcome(
    prepared: PreparedFrame, request: SampleRequest, found: _Trace
) -> SampleOutcome:
    """Bind the exact records of an owned walk to their declared request."""
    outcome = object.__new__(SampleOutcome)
    for name, value in (
        ("request", request),
        ("prepared", prepared),
        ("status", found.status),
        ("ledger", found.ledger),
        ("rounds", found.rounds),
        ("recession", found.recession),
        ("collinearity", found.collinearity),
        ("sample", found.sample),
        ("origin", None),
        ("existence_deferred", found.deferred is not None),
        ("light_screened", found.light is not None),
        (_DEFERRED, found.deferred),
        (_LIGHT, found.light),
    ):
        object.__setattr__(outcome, name, value)
    return outcome


def _rebind_owned_power_target(
    pilot: SampleOutcome, target: SampleOutcome
) -> SampleOutcome | None:
    """Keep the destination walk's evidence on its identical owned pilot sample."""
    old, new = pilot.sample, target.sample
    if (
        not _owned_sample_walk_original()
        or pilot.prepared is not target.prepared
        or target.status != "complete"
        or target.origin is not None
        or _cone(target.request.omega, target.request.variance)
        not in ("rank", "recession")
        or old is None
        or new is None
        or not _same_sample(old, new)
        or not same_transform(old.problem, new.problem)
        or not _same_design(old.design, new.design)
    ):
        return None
    deferred = deferred_analysis(target)
    if deferred is not None:
        now = replace(
            deferred.now,
            data=old.data,
            problem=old.problem,
            grouping=old.grouping,
        )
        deferred = replace(deferred, now=now, sample=old)
    trace = _Trace(
        target.status,
        target.ledger,
        target.rounds,
        target.recession,
        target.collinearity,
        old,
        deferred,
        light_screens(target),
    )
    return _owned_outcome(target.prepared, target.request, trace)


def deferred_analysis(outcome: SampleOutcome) -> DeferredAnalysis | None:
    """The analysis that the owned walk of ``outcome`` deferred to the solve, if any."""
    found = vars(outcome).get(_DEFERRED)
    if not outcome.existence_deferred or type(found) is not DeferredAnalysis:
        return None
    return found


_ORIGINAL_COMPOSE = _compose
_ORIGINAL_COMPOSED = _composed
_ORIGINAL_WALK = _walk
_ORIGINAL_START = start
_ORIGINAL_CLOSE = close
_ORIGINAL_CURRENT = current
_ORIGINAL_SUPPORT = analyze_support
_ORIGINAL_COLLINEARITY = analyze_collinearity
_ORIGINAL_FRAME_VIEW = PreparedFrame.frame
_ORIGINAL_OUTCOME = SampleOutcome
_ORIGINAL_OUTCOME_INIT = SampleOutcome.__init__
_ORIGINAL_OUTCOME_CHECK = SampleOutcome.__post_init__


def _owned_sample_walk_original() -> bool:
    """Keep ordinary replay at substituted coordinator and diagnostic boundaries."""
    return (
        _compose is _ORIGINAL_COMPOSE
        and _composed is _ORIGINAL_COMPOSED
        and _walk is _ORIGINAL_WALK
        and start is _ORIGINAL_START
        and close is _ORIGINAL_CLOSE
        and current is _ORIGINAL_CURRENT
        and analyze_support is _ORIGINAL_SUPPORT
        and analyze_collinearity is _ORIGINAL_COLLINEARITY
        and PreparedFrame.frame is _ORIGINAL_FRAME_VIEW
        and SampleOutcome is _ORIGINAL_OUTCOME
        and SampleOutcome.__init__ is _ORIGINAL_OUTCOME_INIT
        and SampleOutcome.__post_init__ is _ORIGINAL_OUTCOME_CHECK
        and _fixed_original()
        and _owned_source_original()
    )


def reprepare_sample(
    previous: SampleOutcome,
    *,
    support: SupportControls | None = None,
    recession: LPControls | None = None,
) -> SampleOutcome:
    """A new composition from a completed sample's rows with requested controls.

    The fresh analysis that an iteration trigger requests (``TIGHTER``, tasks M1.11
    and M1.12): steps 5 to 9 again from the final rows of ``previous``, every other
    control unchanged.  ``previous`` is an outcome, bound to its own frame, request and
    history when it was constructed, and is never changed.  ``ValueError`` unless
    ``previous`` is complete and the controls match its family.
    """
    return _triggered(previous, support, recession, None)


def reprepare_recorded(
    previous: SampleOutcome,
    *,
    support: SupportControls | None = None,
    recession: LPControls | None = None,
    recorder: SampleRecorder,
) -> SampleOutcome:
    """:func:`reprepare_sample`, recorded by ``recorder`` (task M1.11).

    The same call, request and walk: ``recorder`` is bound when the call enters, to
    ``previous`` (its origin, which must be the recorder's), the derived request and
    the sample of ``previous``, and records each event of the walk; a failure
    propagates as it is, after the events recorded before it.
    """
    return _triggered(previous, support, recession, recorder)


def _triggered(
    previous: SampleOutcome,
    support: SupportControls | None,
    recession: LPControls | None,
    recorder: SampleRecorder | None,
) -> SampleOutcome:
    """The triggered composition of :func:`reprepare_sample`, recorded or not."""
    if type(previous) is not SampleOutcome or previous.sample is None:
        raise ValueError("a triggered composition starts from a completed sample")
    request = replace(previous.request, support=support, recession=recession)
    if recorder is not None:
        recorder.bind(previous, request)
    ledger = previous.sample.ledger
    return _composed(previous.prepared, request, ledger, previous, recorder)


def _recorded_walk(trace: RecordedTrace, outcome: SampleOutcome) -> bool:
    """Whether the outcome's invocations are the ones the call recorded as admitted.

    The results of the admitted events, in order, are the outcome's own invocation
    results (the very records): every round's M1.7 result, then M1.8/M1.9 in the
    actual order. The identified zero-containing route runs M1.9 first.
    """
    kept = [event.result for event in trace.events if event.kind == "admitted"]
    walk: list[object] = [invocation.result for invocation in outcome.support]
    recession, collinearity = outcome.recession, outcome.collinearity
    identified = recession is not None and recession.problem.coordinates is not None
    if identified and collinearity is not None:
        walk.append(collinearity.analysis)
    if recession is not None:
        walk.append(recession.result)
    if not identified and collinearity is not None:
        walk.append(collinearity.analysis)
    same = len(kept) == len(walk)
    return same and all(a is b for a, b in zip(kept, walk, strict=False))


def admitted_outcome(trace: TraceView, /) -> SampleOutcome:
    """The outcome of one recorded triggered call, admitted again (task M1.11).

    This coordinator's own admission, for a solver that reads the record through the
    lower views of :mod:`powermean.solve.profiled_trigger` (correction A): nothing is
    analyzed or recorded, and nothing is admitted on a status or a structural stand-in.

    Parameters
    ----------
    trace : TraceView
        The :class:`~powermean.interface.sample_records.RecordedTrace` of one call of
        :func:`reprepare_recorded`.

    Returns
    -------
    SampleOutcome
        The trace's own outcome, once admitted again: the call started from a
        completed origin's sample, under the origin's request with the call's support
        and recession controls only, and completed; the outcome's origin has that
        sample and its request is the call's; its invocation results are the ones the
        call recorded as admitted, in order; and its construction admits it again, the
        walk replayed on its own record.

    Raises
    ------
    ValueError
        Any of these does not hold, or the outcome's own admission refuses it.
    """
    if type(trace) is not RecordedTrace:
        raise ValueError("an outcome is admitted from the record of a triggered call")
    origin, outcome = trace.origin, trace.outcome
    if type(origin) is not SampleOutcome or origin.sample is None:
        raise ValueError("the call did not start from a completed outcome")
    if trace.start is not origin.sample:
        raise ValueError("the call did not start from its origin's sample")
    request = trace.request
    support, recession = request.support, request.recession
    if request != replace(origin.request, support=support, recession=recession):
        raise ValueError("the call's request is not its origin's with new controls")
    events = trace.events
    if trace.failure is not None or not events or events[-1].kind != "final":
        raise ValueError("the call did not complete")
    if type(outcome) is not SampleOutcome:
        raise ValueError("the call holds no admitted outcome")
    before = outcome.origin
    if before is None or before.sample is not trace.start or outcome.request != request:
        raise ValueError("the outcome is another call's: another origin or request")
    if not _recorded_walk(trace, outcome):
        raise ValueError("the outcome's invocations are not the ones the call recorded")
    # The outcome's own admission: its walk replayed on its own record (Recorded).
    replace(outcome)
    return outcome
