"""The within-design collinearity analysis: absorbed and collinear columns, by reason.

``design/02_computation.md``, Sections 3 and 8.4; ``design/06_reuse_map.md``,
``data/design`` and collinearity (S6 ``design/fixed.py`` as a reference, not a port);
the adopted contract ``plan/evidence/M1.9_contract.txt`` (proposal C with proposal
A's retained arithmetic, accepted as D51 mechanics by its review) and its correction
A (``plan/evidence/M1.9_revision_A.txt``); decisions D41, D51 and D66.  Task M1.9:
private, with no public name, option, default, message or route.  Task M1.10 owns
the sample, its fixed point and the repeated calls after exclusions; M4 owns
instruments.  This module orchestrates; the records and the admission of the
absorber's state are :mod:`powermean.data.collinearity_records` (whose names this
module still provides, their former home), the checked arithmetic and LAPACK calls
:mod:`powermean.data.collinearity_numeric`, the within rank, spans and relations
:mod:`powermean.data.collinearity_geometry`.

Input (:class:`~powermean.data.collinearity_records.CollinearityProblem`).  Finite
original columns on the retained rows, in formula order with their names; the exact
original row positions (duplicate labels stay distinct rows); the accepted grouping
of every applicable estimated or cancelled block, or none.  Statistical weights, the
outcome, ``omega``, ``tau`` and the curvature are not inputs: unit weights are used
(file 02, Section 8.4), and the sample has already excluded zero weights.

Procedure (contract C).  Exact zero and constant columns are decided by their
entries: with blocks both are "absorbed by fixed effects"; without, a zero column is
"omitted (collinear)" and nonzero columns, constants included, enter the rank
analysis, so a lone constant stays and repeated constants lose in reverse formula
order.  Nothing is centered and no variance is formed.  With blocks the other columns
``U = X / d`` (power-of-two scales, exactly reversible) are absorbed once with unit
weights by the accepted :func:`powermean.fe.absorb.absorb`, at ``t_diag =
min(t_requested, h)``, ``h = eps max(n, p)``: a practical diagnostic resolution chosen
once and recorded beside the request, not the estimation default or an accuracy
bound; the caller's budget and acceleration are unchanged and nothing is retried.
The result must have converged, its residual must be the values minus the ordered
lift of its own coefficients bit for bit, and a fresh unit-weight check of every
block must find no mean above ``t_diag``; a completed check is kept as evidence
before that predicate decides, so that a ``means`` refusal shows the means it
refused.  Each such column has its uncentered norm screen ``||R_j|| <= sqrt(s)
||U_j||``, ``s = min(1e-6, t_diag / 10)`` (S9 ``reghdfe.ado`` line 492 and
``reghdfe.mata`` lines 2212 to 2269 for its provenance; a candidate, never an
omission rule) and the span test of ``U_j`` against its separately gathered block
components: screen and span give "absorbed by fixed effects"; a span without the
screen is a contradiction; no span with a nonzero residual makes the column active
whatever the screen; a zero residual without the span is unresolved.  The active
residual columns go to the rank analysis; every omission it proposes must pass the
original-column span test against the FINAL kept columns and every block, else
nothing is concluded.

What the outcome means.  A kept column has full numerical rank of the ACTUAL freshly
checked within matrix under this completed procedure: an operational floating-rank
convention, not an exact certificate of independence from the full fixed-effect space,
and not the negation of the compressed span test.  Small group means do not bound the
projection error, and nothing is promised on arbitrarily weak fixed-effect geometry.
An omission is positive numerical evidence, not exact dependence or a proof of the
projector's accuracy.

Near-collinearity (owner's ruling 92, superseding rulings 65 and 66).  With blocks
and ``near``, a within/raw squared-norm ratio at most 1e-9 is "absorbed by fixed
effects".  Its recorded norms, not an exact span claim, justify that policy
omission.  Other within columns are divided by their raw uncentered norms, using
the already reversible power-of-two coordinates.  In formula order, the squared
residual after the earlier kept columns is omitted at or below the same relative
threshold (:func:`pivot_omitted`).  Omitted columns enter no later pivot.  This is
the fixed relative policy chosen after the saved Stata pilot, not an emulation of
ppmlhdfe's changing early-IRLS FE screen.  It uses unit weights and is independent
of the outcome and working variance.  The existing rank and original-column
relation checks still apply to the remaining columns.  With ``near=False``, and
without blocks, contract C above is unchanged.  Solver conditioning and
``rcond_min`` remain separate from this policy.

Outcomes (:class:`~powermean.data.collinearity_records.CollinearityAnalysis`).
``complete``: the reason of every column and, in ``"drop"`` mode, the kept and omitted
columns (none kept is valid).  ``refused``: ``"error"`` mode with at least one
proposed omission; the same reasons, nothing applied, a private policy refusal and not
the ``identification`` error, whose text says that dropping columns cannot resolve
the deficiency.  ``inconclusive``: a specified failure, with its cause and the
evidence gathered; never a rank or an absence of dependence.  Inputs are not modified
and no output shares their memory, except that every outcome keeps the owned problem
record it analyzed and the controls it used (task M1.10, correction A: the binding of
:mod:`powermean.data.collinearity_records`), so that a caller can compare them with its
own inputs without running the analysis again.
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple, Protocol

import numpy as np

from powermean.data.collinearity_geometry import (
    Components,
    InconclusiveError,
    SpanTest,
    WithinRank,
    relation,
    span_test,
    within_rank,
)
from powermean.data.collinearity_numeric import Ledger, norm, reversible, screened
from powermean.data.collinearity_records import (
    ABSORBED,
    ACTIVE,
    CAUSES,
    COLLINEAR,
    COMPLETE,
    CONSTANT,
    GENERAL,
    INCONCLUSIVE,
    MODES,
    REFUSED,
    SCREEN_CAP,
    ZERO,
    CollinearityAnalysis,
    CollinearityProblem,
    ColumnDiagnostics,
    DiagnosticControls,
    FailedMeansError,
    Targets,
    _accepted,
    column_kinds,
    diagnostic_targets,
)
from powermean.fe.absorb import AbsorptionResult, absorb
from powermean.fe.absorb import _result as _absorption_result
from powermean.fe.absorb_acceleration import CONVERGED, Outcome, Work, evaluate_point
from powermean.fe.absorb_numeric import (
    Coefficients,
    FreshCheck,
    PreparedWeights,
    prepare_weights,
)
from powermean.fe.absorb_within import within_start
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray

# The names this private module provides, the records formerly defined here
# included: their import routes from here are kept for the later sample task.
__all__ = [
    "ABSORBED",
    "ACTIVE",
    "CAUSES",
    "COLLINEAR",
    "COMPLETE",
    "CONSTANT",
    "GENERAL",
    "INCONCLUSIVE",
    "MODES",
    "REFUSED",
    "SCREEN_CAP",
    "ZERO",
    "CollinearityAnalysis",
    "CollinearityProblem",
    "ColumnDiagnostics",
    "DiagnosticControls",
    "Targets",
    "analyze_collinearity",
    "column_kinds",
    "decision",
    "diagnostic_targets",
]


# Owner's ruling 92: relative squared residual, including equality.  The saved
# Stata pilot establishes the convention; no Stata source is copied here.
PIVOT_TOL = 1e-9
# Extra margins for keeping columns on a checked fast route. These do not
# change the ordinary rank decision when the fast route declines.
ACTIVE_RATIO = 1e-5
PIVOT_MARGIN = 1e3
PIVOT_RELATIVE = 1e-8


def relative_pivots(within: FloatArray, tol: float = PIVOT_TOL) -> list[float]:
    """Formula-order squared residuals of raw-unit-norm within columns.

    ``within[:, j]`` is the unit-weight FE residual divided by the norm of the raw
    column, in formula order.  The caller reuses its raw norms and reversible
    scales; this routine neither rescales nor reads statistical weights.  The
    existing Householder QR and two projection passes evaluate distances without
    subtracting nearly equal Gram entries.  A pivot at most ``tol`` never enters
    the basis.  The light route reads these same pivots with its decline margins.
    """
    if within.shape[1] == 0:
        return []
    triangle = np.linalg.qr(within, mode="r")
    basis = np.zeros((triangle.shape[0], 0))
    found = []
    for j in range(triangle.shape[1]):
        rest = np.array(triangle[:, j], dtype=np.float64, copy=True)
        for _ in range(2):
            rest -= basis @ (basis.T @ rest)
        pivot = float(rest @ rest)
        found.append(pivot)
        if pivot > tol:
            basis = np.column_stack([basis, rest / np.sqrt(pivot)])
    return found


def pivot_omitted(within: FloatArray, tol: float = PIVOT_TOL) -> list[bool]:
    """Ruling 92 omissions on standardized within columns, equality included."""
    return [pivot <= tol for pivot in relative_pivots(within, tol)]


def near_omitted(analysis: CollinearityAnalysis) -> tuple[int, ...]:
    """Policy omissions without an exact relation or FE-span assertion.

    Relative FE omissions carry positive norm evidence and no span record.  The
    cancellation bridge represents those columns by zeros, and represents the
    slope-pivot omissions by its existing exact aliases.  Neither is an exact
    dependence claim about the original column.
    """
    found = []
    for column, reason in zip(analysis.columns, analysis.reasons or (), strict=True):
        if column.kind != GENERAL:
            continue
        if (reason == COLLINEAR and column.relation is None) or (
            reason == ABSORBED
            and column.span is None
            and column.original_norm is not None
            and column.original_norm > 0
            and column.within_norm is not None
            and screened(column.within_norm, column.original_norm, PIVOT_TOL)
        ):
            found.append(column.index)
    return tuple(found)


def decision(screen: bool, test: SpanTest, *, zero: bool) -> str:
    """Contract C's table: ``ABSORBED``, ``active`` or the cause of a failure."""
    if not test.nested:
        return "nonnested"
    if test.spanned:
        return ABSORBED if screen else "contradiction"
    return "zero_within" if zero else ACTIVE


def _within_levels(column: FloatArray, codes: IndexArray) -> bool:
    """Whether ``column`` is exactly constant within every level of one block."""
    head = np.empty(int(codes.max()) + 1)
    head[codes[::-1]] = column[::-1]
    return bool(np.array_equal(column, head[codes]))


class _Work:
    """The evidence of one analysis as it is gathered; local, never stored."""

    __slots__ = ("absorption", "columns", "fresh", "ledger", "targets", "within")

    def __init__(self, columns: list[ColumnDiagnostics]) -> None:
        """Start from the column records."""
        self.columns = columns
        self.ledger: Ledger = []
        self.targets: Targets | None = None
        self.absorption: AbsorptionResult | None = None
        self.fresh: FreshCheck | None = None
        self.within: WithinRank | None = None


class _RankProjection(Protocol):
    """An owned fit's optional factor, bound to the current rank inputs."""

    def project(self, prepared: PreparedWeights, values: FloatArray) -> Coefficients | None: ...

    def accept(self) -> None: ...


class _ProjectionDeclined(Exception):
    """The usual rank analysis should run from its cold start."""


class _RankDesign(NamedTuple):
    general: tuple[int, ...]
    names: tuple[str, ...]
    values: FloatArray
    prepared: PreparedWeights


def _clear_span(test: SpanTest) -> bool:
    """Require full B and H rank well clear of their existing shared H cutoff."""
    width = test.basis + test.components
    if not width or test.rank_b != width or test.rank_h != width + 1:
        return False
    largest = float(test.singular_h[0])
    if largest < np.finfo(np.float64).tiny:
        return False
    smallest = min(float(test.singular_b[-1]), float(test.singular_h[-1]))
    # The same squared-relative safeguard used before trusting a reduced QR.
    return (smallest / largest) ** 2 > test.cutoff / largest


def _fixed_effects(
    problem: CollinearityProblem,
    controls: DiagnosticControls,
    u: FloatArray,
    design: _RankDesign,
    work: _Work,
    reasons: list[str | None],
    *,
    near: bool,
    warm: bool = False,
    coefficients: Coefficients | None = None,
) -> tuple[tuple[int, ...], FloatArray, Components | None]:
    """Absorb the general columns, screen and test each; the active ones.

    With ``near``, the relative FE policy precedes the exact span diagnostics.
    With ``warm``, the absorption starts from the coefficients of ``within``
    (:func:`~powermean.fe.absorb_within.within_start`), checked by the absorber.
    """
    general, names, values, prepared = design
    grouping = prepared.grouping
    work.targets = targets = diagnostic_targets(
        problem.n_rows, problem.n_columns, controls.tolerance
    )
    if coefficients is None:
        work.absorption = result = absorb(
            values,
            prepared,
            names,
            tolerance=targets.effective,
            max_sweeps=controls.max_sweeps,
            acceleration=controls.acceleration,
            state=within_start(values, prepared, names) if warm else None,
            _presolve_rows=True,
        )
        try:
            work.fresh = _accepted(result, values, prepared, names, targets.effective)
        except FailedMeansError as refusal:
            work.fresh = refusal.check
            raise
    else:
        # The owned factor offers coefficients, never a residual or a verdict.
        # Build and check that point on the exact rank inputs, once.
        point = evaluate_point(values, coefficients, prepared)
        if point.check is None or point.check.maximum > targets.effective:
            raise _ProjectionDeclined
        work.fresh = point.check
        outcome = Outcome(point, CONVERGED, "", Work(diagnostic_passes=point.passes))
        work.absorption = result = _absorption_result(
            outcome, prepared, names, targets.effective, controls.acceleration
        )
        del point, outcome
    codes = tuple(block.codes for block in grouping.blocks)
    blocks = Components(result.state.coefficients, general, codes)
    found = []
    residual = result.residual

    for i, j in enumerate(general):
        r = result.residual[:, i]
        original, within = norm(u[:, j], f"column {j}"), norm(r, f"within {j}")
        screen = screened(within, original, targets.screen)
        if coefficients is not None and (
            within < original * max(ACTIVE_RATIO, np.sqrt(PIVOT_MARGIN * PIVOT_TOL))
            or any(np.max(np.abs(block[:, i])) <= targets.effective for block in coefficients)
        ):
            raise _ProjectionDeclined
        if near and screened(within, original, PIVOT_TOL):
            work.columns[j] = replace(
                work.columns[j],
                original_norm=original,
                within_norm=within,
                screen=screen,
            )
            found.append(ABSORBED)
            continue
        test = span_test(
            np.zeros((problem.n_rows, 0)),
            blocks.gathered(j),
            u[:, j],
            work.ledger,
            purpose=f"fixed-effect span of column {j}",
        )
        work.columns[j] = replace(
            work.columns[j],
            original_norm=original,
            within_norm=within,
            screen=screen,
            span=test,
        )
        outcome = decision(screen, test, zero=not bool(np.any(r != 0)))
        if coefficients is not None and (outcome != ACTIVE or not _clear_span(test)):
            raise _ProjectionDeclined
        found.append(outcome)
    for j, outcome in zip(general, found, strict=True):
        if outcome not in (ABSORBED, ACTIVE):
            raise InconclusiveError(
                outcome, f"column {j} ({problem.names[j]}): {outcome}"
            )
        reasons[j] = ABSORBED if outcome == ABSORBED else None
    active = tuple(
        j for j, outcome in zip(general, found, strict=True) if outcome == ACTIVE
    )
    if coefficients is None:
        residual = residual[:, [general.index(j) for j in active]]
    return active, residual, blocks


def _analysis(
    problem: CollinearityProblem,
    controls: DiagnosticControls | None,
    work: _Work,
    near: bool,
    warm: bool = False,
    project: _RankProjection | None = None,
) -> tuple[tuple[str | None, ...], _Work]:
    """The reasons of every column, gathering the evidence in ``work``."""
    u, scales = reversible(problem.design, "original columns")
    for j in range(problem.n_columns):
        work.columns[j] = replace(work.columns[j], scale=float(scales[j]))
    design = None
    grouping = problem.grouping
    general = tuple(c.index for c in work.columns if c.kind == GENERAL)
    if grouping is not None and controls is not None and general:
        design = _RankDesign(
            general, tuple(problem.names[j] for j in general), u[:, list(general)],
            prepare_weights(grouping, np.ones(problem.n_rows)),
        )
    if project is not None and near and not warm and design is not None:
        trial = None
        try:
            coefficients = project.project(design.prepared, design.values)
            if coefficients is not None:
                trial = _Work(work.columns.copy())
                reasons = _decisions(
                    problem, controls, u, design, trial, near, warm, coefficients
                )
                project.accept()
                return reasons, trial
        except (
            _ProjectionDeclined, InconclusiveError, FloatingPointError,
            MemoryError, np.linalg.LinAlgError,
        ):
            del trial
    return _decisions(problem, controls, u, design, work, near, warm), work


def _decisions(
    problem: CollinearityProblem,
    controls: DiagnosticControls | None,
    u: FloatArray,
    design: _RankDesign | None,
    work: _Work,
    near: bool,
    warm: bool,
    coefficients: Coefficients | None = None,
) -> tuple[str | None, ...]:
    """Use the same within, pivot and original-span decisions for either point."""
    reasons: list[str | None] = [None] * problem.n_columns
    trivial = ABSORBED if problem.grouping is not None else COLLINEAR
    for c in work.columns:
        if c.kind == ZERO or (c.kind == CONSTANT and problem.grouping is not None):
            reasons[c.index] = trivial
    if problem.grouping is None or controls is None:
        active = tuple(c.index for c in work.columns if c.kind != ZERO)
        within, blocks = u[:, list(active)], None
    elif design is None:
        active, within, blocks = (), np.zeros((problem.n_rows, 0)), None
    else:
        active, within, blocks = _fixed_effects(
            problem, controls, u, design, work, reasons, near=near, warm=warm,
            coefficients=coefficients,
        )
    if near and problem.grouping is not None:
        # The norms already recorded with the FE screen are in the same reversible
        # coordinates as within.  No original-unit squared pivot or floor remains.
        raw_norms = np.asarray(
            [work.columns[j].original_norm for j in active], dtype=np.float64
        )
        standardized = within / raw_norms
        if coefficients is None:
            dropped = pivot_omitted(standardized)
            for j, omitted in zip(active, dropped, strict=True):
                if omitted:
                    reasons[j] = COLLINEAR
            kept = [i for i, omitted in enumerate(dropped) if not omitted]
            active, within = tuple(active[i] for i in kept), within[:, kept]
        else:
            norms = np.asarray([work.columns[j].within_norm for j in active])
            floors = np.maximum(PIVOT_MARGIN * PIVOT_TOL, PIVOT_RELATIVE * (norms / raw_norms) ** 2)
            if np.any(np.asarray(relative_pivots(standardized)) < floors):
                raise _ProjectionDeclined
    work.within, z = within_rank(within, active, work.ledger)
    if coefficients is not None:
        record = work.within
        if record.gram_rank != len(active) or record.direct_rank != len(active) or record.cutoff is None:
            raise _ProjectionDeclined
        largest, smallest = map(float, (record.singular_values[0], record.singular_values[-1]))
        if largest < np.finfo(np.float64).tiny or (smallest / largest) ** 2 <= record.cutoff / largest:
            raise _ProjectionDeclined
    for j in work.within.omitted:
        found = relation(
            j, work.within, z, original=u, blocks=blocks, ledger=work.ledger
        )
        work.columns[j] = replace(work.columns[j], relation=found)
        reasons[j] = COLLINEAR
    return tuple(reasons)


def analyze_collinearity(
    problem: CollinearityProblem,
    controls: DiagnosticControls | None,
    *,
    mode: str,
    near: bool = False,
    warm: bool = False,
    _project: _RankProjection | None = None,
) -> CollinearityAnalysis:
    """The collinearity analysis of ``problem`` in ``mode``: one fresh invocation.

    Parameters
    ----------
    problem : CollinearityProblem
        The columns, names, rows and blocks.
    controls : DiagnosticControls or None
        The absorber controls; given exactly when the problem has blocks.
    mode : {"drop", "error"}
        ``"drop"`` applies the proposed omissions; ``"error"`` refuses them.
    near : bool, default False
        Whether FE columns pass ruling 92's relative screens (module docstring).
        The supplied design is still in its original unit.  Without FE, the
        existing rank/relation policy is unchanged.
    warm : bool, default False
        Whether the absorption of the columns starts from the coefficients of
        ``within`` (ruling 79; the fixed-effect log-OLS route), which the absorber
        accepts only through its own fresh check; the cold start otherwise.

    Returns
    -------
    CollinearityAnalysis
        ``complete``, ``refused`` or ``inconclusive``, with the evidence and work.

    Raises
    ------
    ValueError
        A malformed problem, controls or mode, before any analysis.
    """
    if mode not in MODES or not isinstance(problem, CollinearityProblem):
        raise ValueError("mode must be 'drop' or 'error', with a CollinearityProblem")
    if (problem.grouping is None) != (controls is None) or not (
        controls is None or isinstance(controls, DiagnosticControls)
    ):
        raise ValueError("DiagnosticControls are given exactly when there are blocks")
    if not problem.n_columns:
        return _result(problem, _Work([]), mode, (COMPLETE, "", ""), (), controls=controls)
    kinds = column_kinds(problem.design)
    named = zip(problem.names, kinds, strict=True)
    work = _Work([ColumnDiagnostics(j, n, k) for j, (n, k) in enumerate(named)])
    try:
        reasons, work = _analysis(problem, controls, work, near, warm, _project)
    except InconclusiveError as stop:
        failure = (INCONCLUSIVE, stop.cause, str(stop))
        return _result(problem, work, mode, failure, None, controls=controls)
    except FloatingPointError as error:
        failure = (INCONCLUSIVE, "range", str(error))
        return _result(problem, work, mode, failure, None, controls=controls)
    except np.linalg.LinAlgError as error:
        failure = (INCONCLUSIVE, "factorization", str(error))
        return _result(problem, work, mode, failure, None, controls=controls)
    proposed = sum(reason is not None for reason in reasons)
    if mode == "error" and proposed:
        refusal = (
            REFUSED,
            "error_mode",
            f"{proposed} proposed omission(s), none applied",
        )
        return _result(problem, work, mode, refusal, reasons, controls=controls)
    return _result(problem, work, mode, (COMPLETE, "", ""), reasons, controls=controls)


def _result(
    problem: CollinearityProblem,
    work: _Work,
    mode: str,
    outcome: tuple[str, str, str],
    reasons: tuple[str | None, ...] | None,
    *,
    controls: DiagnosticControls | None,
) -> CollinearityAnalysis:
    """The record of an outcome, with every piece of evidence gathered.

    The record keeps ``problem`` and ``controls``, the inputs of this invocation.
    """
    status = outcome[0]
    kept = omitted = None
    if status == COMPLETE and reasons is not None:
        kept = np.asarray(
            [j for j, reason in enumerate(reasons) if reason is None], dtype=np.intp
        )
        omitted = np.asarray(
            [j for j, reason in enumerate(reasons) if reason is not None], dtype=np.intp
        )
    return CollinearityAnalysis(
        mode,
        *outcome,
        problem.names,
        problem.positions,
        None if status == INCONCLUSIVE else reasons,
        kept,
        omitted,
        tuple(work.columns),
        work.targets,
        work.absorption,
        work.fresh,
        work.within,
        tuple(work.ledger),
        problem=problem,
        controls=controls,
    )
