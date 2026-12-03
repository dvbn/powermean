"""The joint system with absorbed effects outside ``tau in [1, 2]``: sparse root Newton.

``design/02_computation.md``, Sections 5.3 (root Newton: the actual Jacobian by
equilibrated LU with its reciprocal condition recorded, the merit ``S' M^-1 S / 2``
with a fixed positive-definite ``M``, Armijo on differences, native stops, then the
certificate), 5.7, 6 ("Joint outside [1,2]: the certified solution at the nearer of
tau = 1 and tau = 2"; the continuation fallback) and 7; ``DESIGN.md``, Sections 3.4 (a
selected local root, certified as a regular root, not as unique), 6.2 and 6.3;
decisions D51 and D57; the human approval of 31 October 2026 of the nearest convex
start (PPML below 1, Gamma above 2, on the same sample and formulation; the cancelled
and mixed Gamma start unchanged; caller starts kept).  The analogue with absorbed
effects of :mod:`powermean.solve.joint_root`; the convex solvers, their starts,
options and certificate are unchanged and never see a variance outside ``[1, 2]``.

The system.  ``B = [X, E_J]``: ``X`` the sample's scaled slopes, ``E_J`` the kept
incidence of the accepted fixed basis of the sample
(:func:`~powermean.fe.certificate_basis.owned_basis`); neither ``B`` nor any dummy
matrix is formed.  A point ``gamma = [theta, alpha]`` is a
:class:`~powermean.solve.absorbed_root_records.RootPoint`: ``base = fl(X theta + o)``
(:func:`~powermean.solve.absorbed_certificate_point.root_base`), the effects
``embed(alpha)`` and ``q`` their ordered additions to the base (the arithmetic of
:func:`~powermean.fe.profile_arithmetic.reconstruct_index`, which the point's
admission repeats and compares bit for bit).  At a stage variance its fresh rows are
``b = a r`` and ``C = a c`` with the OBSERVED curvature of the accepted row kernel,
signed (decision D57), and its moment is the raw ``S = B'b``
(:func:`~powermean.solve.absorbed_certificate_geometry.moment`).

The steps of :func:`solve_absorbed_root`, in order:

1. The initializer.  A caller's start is accepted as given and recorded: its slopes,
   with zero nuisance coordinates (the cold coefficient witness of the fitted-index
   caller start); it is not certified, and no continuation leaves from it.
   Otherwise the nearest convex member of the family is fitted on the SAME sample
   object, by the organization the fit requested, with its unchanged solver, start,
   convergence controls and trigger (the caller's ``convex`` callable). R41 removes
   the initializer certificate and its assessment-driven polish retry; its native
   convergence and completed final work decide whether a root stage may open.
   Nothing selects, drops or adds a row for it. Its point enters the full coordinates
   with the slopes it holds and ``alpha = sum_d w_d e_d`` over every original level
   ``d``. The exact rational witnesses ``D_d = E_J w_d`` of the basis act on its
   effects: the normalized recovery of a fitted-index point or the profile state.
   The start's index gap to the convex index is recorded, not gated.
2. The merit metric, formed once at the start: ``"gamma"`` (the default), the
   observed bread of the Gamma equation of the same rows at the start,
   ``B' diag(a c_Gamma) B``; or ``"gram"``, ``B'B`` on the rows of positive weight;
   both assembled sparsely by the certificate's accepted
   :func:`~powermean.solve.absorbed_certificate_geometry.hessian`, equilibrated and
   symmetrized as the certificate's curvature metric, and factorized once by the
   certificate's sparse factor (kind ``"merit"``).  It is positive definite only
   when that factor holds ``perm_r == perm_c``, finite ``L`` and ``U`` and every
   pivot positive; otherwise the requested metric is refused (``LinAlgError``:
   ``factorization_failure``; a value not representable: ``numerical_breakdown``) and
   no other metric is substituted.  ``u = D^-1/2 L^-1 Pr (S/s)`` then gives
   ``||u||^2 = S' M^-1 S`` exactly in the arithmetic of the factor
   (:func:`~powermean.solve.absorbed_certificate_sparse.merit_whitened`).
3. The root solve.  The shared kernel of :mod:`powermean.solve.root_kernel`, its
   attempt, retry, Armijo on differences and continuation unchanged: the equations
   above under each stage variance; the direction ``H delta = S`` with the actual
   observed ``H = B' diag(C) B`` assembled sparsely, equilibrated, factorized by the
   certificate's ordinary SuperLU and refused (``SingularJacobianError``) where the
   factor fails or ``rcond <= rcond_min`` by the certificate's own conditioning
   estimate; the whitening of step 2; every stage point certified afresh by
   :func:`~powermean.solve.absorbed_certificate.certify_point` on that stage's
   equation with the fixed merit.  The continuation leaves from the initializer's
   own ``tau``.  Every direction's factor outcome, nonzeros, conditioning and counted
   solves are recorded, and every operation is counted in the work log.
4. The conclusion.  The point of the target stage, whose certificate is the fresh
   certificate on the target equation (the stage of the target variance is always
   the one retained); where no root stage opened (the automatic initializer was not
   converged, its point had no representable effects, or the metric could not be
   formed) no point is selected and the operative reason is the initializer's or the
   metric's: no inference is formed at an initializer, and the convex fit's own
   convergence history stays in its record.

No absorption, profile, dense indicator, ridge, pseudoinverse, weight floor, metric
swap or second optimizer is used by the root stages.  Budgets: the convex
initializer's accepted steps and pointwise evaluations are charged to ``max_iter``
and ``max_evaluations`` before the root solve receives what remains.  The selected
root is not claimed unique, global or a minimum: the certificate establishes a
regular root.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

import numpy as np

from powermean.data.sample_fe_state import FESample
from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.absorb_numeric import checked_difference, checked_product, checked_sum
from powermean.fe.admission_records import WorkLog
from powermean.fe.certificate_basis import CertificateBasis, embed, owned_basis
from powermean.fe.certificate_coordinates import coordinates
from powermean.fe.reductions import immutable_array
from powermean.model.rows import evaluate_criterion, evaluate_rows
from powermean.model.variance import (
    CancelledFamily,
    FloatArray,
    PowerVariance,
    score_unit,
)
from powermean.solve.absorbed_certificate import (
    FE_GATES,
    FEPointCertificate,
    _certify_runaway_point,
    certify_point,
)
from powermean.solve.absorbed_certificate import assessment as fe_assessment
from powermean.solve.absorbed_certificate_block import BlockFactor, block_factorized
from powermean.solve.absorbed_certificate_factor import (
    Calls,
    FactorRecord,
    SuperLU,
    factor_side,
)
from powermean.solve.absorbed_certificate_geometry import (
    compact_hessian,
    equilibration,
    moment,
    one_norm,
    scaled_curvature,
    scaled_ordinary,
)
from powermean.solve.absorbed_certificate_history import (
    CandidateHistory,
    convex_convergence,
)
from powermean.solve.absorbed_certificate_point import root_base
from powermean.solve.absorbed_certificate_scale import FEScaleProvider
from powermean.solve.absorbed_certificate_sparse import (
    conditioning,
    merit_bytes,
    merit_whitened,
)
from powermean.solve.absorbed_dense_factor import (
    SCHUR_WORKSPACE_BYTES,
    DenseCholesky,
    live_siblings,
)
from powermean.solve.absorbed_direction import IndexPoint, normalize
from powermean.solve.absorbed_root_records import (
    LIGHT_ACCEPTED,
    LIGHT_KEY,
    OPERATION,
    AbsorbedRootCandidate,
    AbsorbedRootInitializer,
    AbsorbedRootStage,
    AbsorbedRootWork,
    BlockMerit,
    MeritFactor,
    RootDirectionRecord,
    RootPoint,
    RootStageSummary,
)
from powermean.solve.absorbed_root_step import (
    AbsorbedStep,
    AbsorptionFailedError,
    StepControls,
    absorbed_step,
)
from powermean.solve.assessment import (
    Assessment,
    CertificateControls,
    certificate_controls,
)
from powermean.solve.cancelled_records import MeritMetric, RootOptions
from powermean.solve.certificate import outside_convex
from powermean.solve.compact_assembly import JointLayout, kept_block
from powermean.solve.compact_matrix import CompactMatrix
from powermean.solve.factorization import SingularJacobianError
from powermean.solve.joint_root import GAMMA, NOT_ROOT, nearest_convex
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.newton_absorbed import IndexCandidate
from powermean.solve.newton_profiled import ProfiledCandidate
from powermean.solve.newton_trace import NativeReason, Timing
from powermean.solve.absorbed_convergence_records import FEConvergencePoint
from powermean.solve.convergence import Certification, ConvergenceCheck, EquationCheck
from powermean.solve.options import SolverOptions
from powermean.solve.profiled_trigger import WholePoint
from powermean.solve.quantities import euclidean_norm
from powermean.solve.reduced_nonlinear import ConditionalPoint
from powermean.solve.root_kernel import (
    RootBudget,
    RootKernel,
    RootRun,
    StageOutcome,
    Whitened,
    run_continuation,
    run_path,
    run_root_stage,
)
from powermean.solve.sparse_matrix import SparseMatrix
from powermean.solve.status import NATIVE_STATUS, Status
from powermean.solve.warm_joint_native import NativeProjection
from powermean.systems.joint import _weighted_criterion
from powermean.systems.profiled import PointProfile

ConvexFit = tuple[IndexCandidate | ProfiledCandidate, CandidateHistory]
# The caller's same-sample convex fit of the requested organization at a variance.
ConvexRunner = Callable[[PowerVariance], ConvexFit]
NOT_REPRESENTABLE = "the root point is not representable in float64"
KINDS = ("newton", "newton_limit", "irls")


# ------------------------------------------------------------------- the points


def ordered_index(
    base: FloatArray, effects: tuple[FloatArray, ...], basis: CertificateBasis
) -> FloatArray:
    """``((base + e_1[c_1]) + e_2[c_2]) + ...``, checked, in block order.

    The ordered additions of the accepted
    :func:`~powermean.fe.profile_arithmetic.reconstruct_index`; a root point's
    admission rebuilds its index with that function and requires these bits.
    """
    q = base
    for block, values in zip(basis.grouping.blocks, effects, strict=True):
        q = checked_sum(q, values[block.codes], "reconstructed index")
    return q


def point_at(
    sample: FESample,
    basis: CertificateBasis,
    gamma: FloatArray,
    *,
    normalized: bool = False,
) -> RootPoint:
    """The root point of ``gamma = [theta, alpha]`` (module docstring).

    With ``normalized`` the accepted component normalization of its effects is
    formed and kept (a selected point's).  ``FloatingPointError`` where the point,
    its base or its index is not representable.
    """
    values = np.asarray(gamma, dtype=np.float64)
    k = int(sample.active.size)
    if values.shape != (k + basis.n_kept,):
        raise ValueError("gamma must hold the slopes and the kept coordinates")
    if not np.isfinite(values).all():
        raise FloatingPointError(NOT_REPRESENTABLE)
    # Owned copies, as the admission reads the record's: the same product operands.
    theta, alpha = immutable_array(values[:k]), immutable_array(values[k:])
    base = root_base(sample, theta)
    effects = embed(basis, alpha)
    q = ordered_index(base, effects, basis)
    found = None if not normalized else normalize(basis.grouping, effects)
    return RootPoint(theta, alpha, base, effects, q, found)


# ------------------------------------------------------------------- the fit


@dataclass(frozen=True, eq=False)
class _Fit:
    """One solve's fixed inputs, its work log and its running records."""

    sample: FESample
    variance: PowerVariance
    options: SolverOptions
    root_options: RootOptions
    absorbed: AbsorbedOptions
    scale: FEScaleProvider
    basis: CertificateBasis
    design: FloatArray
    layout: JointLayout
    controls: CertificateControls
    work: WorkLog
    clock: tuple[float, float]
    native: NativeProjection | None
    certification: Certification = "full"
    directions: list[RootDirectionRecord] = field(default_factory=list)
    merit_calls: Calls = field(default_factory=Calls)
    absorbed_root: bool = False
    absorbed_steps: list[AbsorbedStep] = field(default_factory=list)
    fallback: list[str] = field(default_factory=list)
    path_end: list[str] = field(default_factory=list)
    short_refused_scale: bool = False

    def timing(self) -> Timing:
        """The time since the solve began."""
        wall, cpu = self.clock
        return Timing(time.perf_counter() - wall, time.process_time() - cpu)


@dataclass(frozen=True, eq=False)
class _State:
    """One fresh state of the full joint equations at a point under a variance."""

    point: RootPoint
    variance: PowerVariance
    score: FloatArray
    curvature: FloatArray
    rows: tuple[FloatArray, FloatArray] | None = None
    criterion: float = math.nan

    @property
    def theta(self) -> FloatArray:
        """The point in the coordinates of the root solve, ``[theta, alpha]``."""
        return self.point.gamma


def _stage_variance(variance: CancelledFamily) -> PowerVariance:
    """A stage variance of a joint root solve: a power variance outside ``[1, 2]``."""
    if not isinstance(variance, PowerVariance) or not outside_convex(variance):
        raise TypeError(NOT_ROOT)
    return variance


def _equations(fit: _Fit) -> Callable[[FloatArray, CancelledFamily], _State]:
    """Fresh rows and ``S = B'b`` of the sample's rows under a stage variance."""
    sample = fit.sample
    response, weights = sample.problem.response, sample.data.weight_values

    def equations(gamma: FloatArray, variance: CancelledFamily) -> _State:
        stage = _stage_variance(variance)
        point = point_at(sample, fit.basis, gamma)
        rows = evaluate_rows(response, point.index, variance=stage)
        b = checked_product(weights, rows.score, "weighted score")
        c = checked_product(weights, rows.observed_curvature, "weighted curvature")
        if not (np.isfinite(b).all() and np.isfinite(c).all()):
            raise FloatingPointError("the fresh rows are not representable")
        score = moment(fit.design, b, fit.basis)
        if not fit.absorbed_root:
            return _State(point, stage, score, immutable_array(c))
        terms = evaluate_criterion(response, point.index, variance=stage)
        value = _weighted_criterion(weights, terms)
        found = (rows.score, rows.fisher_curvature)
        return _State(point, stage, score, immutable_array(c), found, value)

    return equations


DirectionStatus = Literal["solved", "refused", "failed"]
Nonzeros = tuple[int | None, int | None]
UNMEASURED = (math.nan, math.nan)


class _RefusedError(SingularJacobianError):
    """A refused direction, with the nonzeros and conditioning formed before it."""

    def __init__(
        self,
        message: str,
        nonzeros: Nonzeros = (None, None),
        measured: tuple[float, float] = UNMEASURED,
    ) -> None:
        super().__init__(message, measured[1])
        self.nonzeros = nonzeros
        self.measured = measured


def _record(
    fit: _Fit,
    state: _State,
    outcome: tuple[DirectionStatus, str],
    nonzeros: Nonzeros,
    measured: tuple[float, float],
    *,
    calls: Calls,
) -> None:
    """Keep one direction's record (``outcome`` is its status and reason)."""
    status, reason = outcome
    l_nnz, u_nnz = nonzeros
    estimate, rcond = measured
    fit.directions.append(
        RootDirectionRecord(
            state.variance.tau,
            status,
            reason,
            l_nnz,
            u_nnz,
            estimate,
            rcond,
            calls.actions(),
        )
    )


def _solved(
    fit: _Fit, state: _State, calls: Calls
) -> tuple[FloatArray, Nonzeros, tuple[float, float]]:
    """The equilibrated ordinary factor of the actual ``H``, its test and ``delta``.

    One sparse assembly of ``H = B' diag(C) B``; its equilibration (a zero row or
    column refuses: an exactly singular system), the certificate's ordinary factor
    and its conditioning estimate, then one counted ``N`` solve.
    ``SingularJacobianError`` (:class:`_RefusedError`) where the factor fails or
    ``rcond <= rcond_min``; ``FloatingPointError`` where a value is not
    representable.
    """
    work = fit.work
    matrix = work.run(
        "root_hessian",
        lambda: compact_hessian(
            fit.design, state.curvature, fit.basis, layout=fit.layout
        ),
    )
    try:
        scale = equilibration(matrix)
    except ValueError as error:
        raise _RefusedError(str(error)) from error
    ordinary = scaled_ordinary(matrix, scale)
    norm = one_norm(ordinary)
    record, factor = work.run(
        "root_lu",
        lambda: block_factorized(
            ordinary,
            "ordinary",
            fit.layout.block,
            allowance=SCHUR_WORKSPACE_BYTES,
        ),
    )
    nonzeros = (record.l_nnz, record.u_nnz)
    if factor is None:
        raise _RefusedError(record.reason or "the ordinary factor failed", nonzeros)
    found: SuperLU = factor
    size = int(scale.size)
    estimate, rcond, reason = work.run(
        "root_conditioning",
        lambda: conditioning(found, norm, size, fit.options.rcond_min, calls),
    )
    if reason:
        raise _RefusedError(reason, nonzeros, (estimate, rcond))
    with np.errstate(all="ignore"):
        rhs = state.score / scale
        solved = work.run("root_direction_solve", lambda: calls.solve(found, rhs, "N"))
        delta = solved / scale
    if not np.isfinite(delta).all():
        raise FloatingPointError("the root direction is not representable")
    return immutable_array(delta), nonzeros, (estimate, rcond)


class _AbandonedError(Exception):
    """The absorbed iteration failed its own check: the factored fallback runs now.

    Not one of the kernel's caught errors, so it leaves the attempt, the stage and
    the path at once (D3: the fallback does not wait for the absorbed run to end).
    """


def _absorbed_direction(
    fit: _Fit, *, newton_only: bool = False
) -> Callable[[_State], FloatArray]:
    """The step of the absorbed iteration (R48, R73): :func:`absorbed_step`.

    An absorption that does not converge marks the fit for the factored fallback
    (``fit.fallback``) and abandons the absorbed iteration at once
    (:class:`_AbandonedError`).
    """
    native = fit.native
    assert native is not None
    weights = fit.sample.data.weight_values
    response, tol = fit.sample.problem.response, fit.options.gradient_tol

    def floor(state: _State) -> float:
        """The forcing floor of the step: ``0.5 tol / r`` short of the native test."""
        unit = score_unit(response, weights, state.variance)
        with np.errstate(all="ignore"):
            r = float(np.max(np.abs(state.score))) / unit if state.score.size else 0.0
        return 0.5 * tol / r if math.isfinite(r) and r > tol else 0.0

    def direction(state: _State) -> FloatArray:
        assert state.rows is not None
        score_rows, fisher = state.rows
        b = checked_product(weights, score_rows, "weighted score")
        expected = checked_product(weights, fisher, "weighted information")
        rows = (b, np.asarray(state.curvature), expected)
        try:
            delta, record = fit.work.run(
                "absorbed_step",
                lambda: absorbed_step(
                    fit.design,
                    fit.basis,
                    rows,
                    fit.absorbed,
                    StepControls(
                        state.criterion,
                        state.variance.tau,
                        newton_only,
                        fit.absorbed_steps[-1] if fit.absorbed_steps else None,
                        floor(state),
                    ),
                    native=native,
                ),
            )
        except AbsorptionFailedError as error:
            fit.fallback.append(str(error))
            raise _AbandonedError(str(error)) from error
        steps = fit.absorbed_steps
        if steps:
            # Only the latest step's slope coefficients start the next demeaning.
            steps[-1] = replace(steps[-1], slopes=None, slope_scale=None)
        steps.append(record)
        return immutable_array(delta)

    return direction


def _direction(fit: _Fit) -> Callable[[_State], FloatArray]:
    """The root-Newton step ``H delta = S`` by the sparse factor of the actual ``H``.

    Every outcome is recorded before it reaches the attempt: a refusal stops it with
    ``factorization_failure``, a value out of range with ``numerical_breakdown``.
    The factored root stage: the fallback of the absorbed iteration (R76).
    """

    def direction(state: _State) -> FloatArray:
        calls = Calls()
        try:
            delta, nonzeros, measured = _solved(fit, state, calls)
        except _RefusedError as error:
            outcome: tuple[DirectionStatus, str] = ("refused", str(error))
            _record(fit, state, outcome, error.nonzeros, error.measured, calls=calls)
            raise
        except (FloatingPointError, ValueError) as error:
            failed: tuple[DirectionStatus, str] = ("failed", str(error))
            _record(fit, state, failed, (None, None), UNMEASURED, calls=calls)
            raise
        _record(fit, state, ("solved", ""), nonzeros, measured, calls=calls)
        return delta

    return direction


def _whitener(fit: _Fit, merit: MeritFactor) -> Callable[[FloatArray], Whitened]:
    """``u = D^-1/2 L^-1 Pr (S/s)``, ``||u||`` and ``phi = ||u||^2 / 2``."""

    def whiten(score: FloatArray) -> Whitened:
        u = fit.work.run(
            "merit_solve", lambda: merit_whitened(merit, score, fit.merit_calls)
        )
        norm = euclidean_norm(u)
        with np.errstate(over="ignore"):
            phi = 0.5 * norm * norm
        if not math.isfinite(phi):
            raise FloatingPointError("merit value overflowed double precision")
        return u, norm, phi

    return whiten


# ------------------------------------------------------------------- the metric


def _metric_curvature(
    sample: FESample, start: RootPoint, metric: MeritMetric, work: WorkLog
) -> FloatArray:
    """The row weights of the metric: ``a c_Gamma`` at the start, or ``1[a > 0]``."""
    weights = sample.data.weight_values
    if metric == "gram":
        return immutable_array((weights > 0).astype(np.float64))
    response = sample.problem.response
    rows = work.run(
        "merit_gamma_equations",
        lambda: evaluate_rows(response, start.index, variance=GAMMA),
    )
    found = checked_product(weights, rows.observed_curvature, "Gamma curvature")
    if not np.isfinite(found).all():
        raise FloatingPointError("the Gamma curvature is not representable")
    return immutable_array(found)


def _block_merit_factor(
    metric: MeritMetric,
    matrices: tuple[
        SparseMatrix | CompactMatrix,
        FloatArray,
        SparseMatrix | CompactMatrix,
    ],
    record: FactorRecord,
    factor: BlockFactor,
) -> MeritFactor:
    """Validate and detach a block-eliminated merit factor."""
    reason = factor.curvature_reason(kind="merit")
    if reason:
        raise np.linalg.LinAlgError(reason)
    perm_r, perm_c, diagonal = record.perm_r, record.perm_c, record.diagonal
    if perm_r is None or perm_c is None or diagonal is None:
        raise np.linalg.LinAlgError("the merit factor holds no permutation or pivots")
    matrix, scale, symmetric = matrices
    dense_lower: FloatArray | None = None
    reduced_perm_r = None
    reduced_diagonal = None
    l_indptr = np.zeros(1, dtype=np.intp)
    l_indices = np.zeros(0, dtype=np.intp)
    l_data = np.zeros(0, dtype=np.float64)
    if isinstance(factor.reduced, DenseCholesky):
        dense_lower = factor.reduced.values
    elif factor.reduced is not None:
        reduced_record = factor.reduced_record
        assert reduced_record is not None
        lower = factor_side(factor.reduced, "L")
        l_indptr = np.asarray(lower.indptr)
        l_indices = np.asarray(lower.indices)
        l_data = np.asarray(lower.data, dtype=np.float64)
        reduced_perm_r = reduced_record.perm_r
        reduced_diagonal = reduced_record.diagonal
    bm = BlockMerit(
        factor.block,
        factor.remaining,
        factor.diagonal,
        factor.left.shape,
        np.asarray(factor.left.indptr),
        np.asarray(factor.left.indices),
        np.asarray(factor.left.data, dtype=np.float64),
        dense_lower=dense_lower,
        reduced_perm_r=reduced_perm_r,
        reduced_diagonal=reduced_diagonal,
        # The dense factor was formed for this merit alone; hand it over.
        transfer=True,
    )
    return MeritFactor(
        metric,
        matrix,
        scale,
        symmetric,
        record,
        l_indptr,
        l_indices,
        l_data,
        diagonal,
        perm_r,
        block_merit=bm,
    )


def merit_factor(
    sample: FESample,
    start: RootPoint,
    metric: MeritMetric,
    *,
    work: WorkLog,
    layout: JointLayout | None = None,
    allowance: int | None = None,
) -> MeritFactor:
    """The fixed merit metric at ``start`` (module docstring, step 2).

    ``LinAlgError`` where the metric is not positive definite (a zero row or column,
    a failed factor, an off-diagonal pivot, a factor value that is not finite or a
    nonpositive pivot); ``FloatingPointError`` where it cannot be formed in range.
    ``allowance`` replaces the routing allowance of the merit's batched producer
    (root history binding only, :func:`merit_at_start`).
    """
    curvature = _metric_curvature(sample, start, metric, work)
    basis = owned_basis(sample) if layout is None else layout.basis
    if basis.grouping is not sample.grouping:
        raise ValueError("the joint layout belongs to another sample grouping")
    design = sample.design
    slopes = np.zeros((sample.count, 0)) if design is None else design.matrix
    block = kept_block(basis, int(slopes.shape[1])) if layout is None else layout.block
    matrix = work.run(
        "merit_assembly",
        lambda: compact_hessian(slopes, curvature, basis, layout=layout),
    )
    try:
        scale = equilibration(matrix)
    except ValueError as error:
        raise np.linalg.LinAlgError(str(error)) from error
    symmetric = scaled_curvature(matrix, scale)
    record, factor = work.run(
        "merit_factor",
        lambda: block_factorized(
            symmetric,
            "merit",
            block,
            allowance=SCHUR_WORKSPACE_BYTES if allowance is None else allowance,
        ),
    )
    if isinstance(symmetric, CompactMatrix):
        symmetric = symmetric.detached()
    if factor is None:
        raise np.linalg.LinAlgError(record.reason or "the merit factor failed")
    if isinstance(factor, BlockFactor):
        return _block_merit_factor(metric, (matrix, scale, symmetric), record, factor)
    lower, upper = factor_side(factor, "L"), factor_side(factor, "U")
    perm_r, perm_c, diagonal = record.perm_r, record.perm_c, record.diagonal
    if perm_r is None or perm_c is None or diagonal is None:
        raise np.linalg.LinAlgError("the merit factor holds no permutation or pivots")
    if not np.array_equal(perm_r, perm_c):
        raise np.linalg.LinAlgError(
            "a threshold-zero off-diagonal pivot of the merit (perm_r != perm_c)"
        )
    finite = np.isfinite(lower.data).all() and np.isfinite(upper.data).all()
    if not (finite and np.isfinite(diagonal).all()):
        raise np.linalg.LinAlgError("the merit factor holds a value that is not finite")
    if not (diagonal > 0).all():
        raise np.linalg.LinAlgError(
            "the merit metric is not positive definite: a nonpositive pivot"
        )
    return MeritFactor(
        metric,
        matrix,
        scale,
        symmetric,
        record,
        np.asarray(lower.indptr),
        np.asarray(lower.indices),
        np.asarray(lower.data, dtype=np.float64),
        diagonal,
        perm_r,
    )


# ------------------------------------------------------------------- certificates


@dataclass(frozen=True, eq=False)
class _Unformed:
    """A stage point whose certificate cannot be formed: it is not representable."""

    gamma: FloatArray
    reason: str


@dataclass(frozen=True, eq=False)
class _FailedReplay:
    """A native-stopped target whose returned point could not be admitted."""

    gamma: FloatArray
    check: ConvergenceCheck


@dataclass(frozen=True, eq=False)
class _Light:
    """A stage before the target of the path, with the light check only (R43).

    Its attempt ended by the native test (``native_stop``, accepted) or did not;
    no certificate is formed there: the full certificate is for the final result.
    """

    gamma: FloatArray
    native: NativeReason

    @property
    def accepted(self) -> bool:
        """Whether the attempt ended by the native test."""
        return self.native == "native_stop"


Certified = FEPointCertificate | FEConvergencePoint | _FailedReplay | _Unformed | _Light


def _light(
    variance: CancelledFamily, point: FloatArray, native: NativeReason
) -> tuple[Certified, Status]:
    """The light record of a stage before the target, and its native status."""
    del variance
    return _Light(immutable_array(np.asarray(point)), native), NATIVE_STATUS[native]


def stage_status(certified: Certified, native: NativeReason) -> Status:
    """The status of a stage point by the accepted table (design 02, Section 7).

    The certificate's level, then the gates that describe the point (``nonfinite``
    for an evaluation that is not formed, ``singular_system`` for a failed curvature
    or conditioning gate), then the native reason (:data:`~powermean.solve.status.
    NATIVE_STATUS`); an unformed point is ``nonfinite``.
    """
    if isinstance(certified, (FEConvergencePoint, _FailedReplay)):
        return certified.check.status
    if isinstance(certified, _Light):
        return NATIVE_STATUS[certified.native]
    if not isinstance(certified, FEPointCertificate):
        return "nonfinite"
    if certified.level == "strict":
        return "verified"
    if certified.level == "secondary":
        return "verified_secondary"
    if "evaluation" in certified.strict:
        return "nonfinite"
    if "curvature" in certified.strict or "conditioning" in certified.strict:
        return "singular_system"
    return NATIVE_STATUS[native]


@dataclass(frozen=True, eq=False)
class _StageCertifier:
    """The fresh certificate of a stage point on that stage's equation (step 3)."""

    fit: _Fit
    merit: MeritFactor

    def replay(
        self, variance: CancelledFamily, point: FloatArray, native: NativeReason
    ) -> tuple[Certified, Status]:
        """The actual stage reason and fresh equations, without a certificate."""
        from powermean.solve.absorbed_convergence import replay_joint_point

        stage, fit = _stage_variance(variance), self.fit
        formed = False
        try:
            root = point_at(fit.sample, fit.basis, point, normalized=True)
            formed = True
            replayed = fit.work.run(
                "root_equation_replay",
                lambda: replay_joint_point(
                    WholePoint(fit.sample, stage, root),
                    fit.options,
                    fit.absorbed,
                    native_reason=native,
                    native_converged=native == "native_stop",
                    basis=fit.basis,
                    native_projection=fit.native,
                    layout=fit.layout,
                ),
            )
        except (FloatingPointError, ValueError) as error:
            gamma = immutable_array(np.asarray(point))
            if native != "native_stop":
                return _Unformed(gamma, str(error)), "nonfinite"
            if not formed:
                name = "normalized joint root return point"
                units = "transformed linear-predictor units"
                requirement = "the normalized return point must be finite"
            else:
                name = "joint root return-point admission and equation replay"
                units = "original transformed equation and linear-predictor units"
                requirement = "the return point and its fresh equations must be finite"
            cause = str(error)
            if error.__cause__ is not None:
                cause = f"{cause}: {error.__cause__}"
            failed = EquationCheck(
                name, math.nan, units, None, f"{requirement}: {cause}"
            )
            check = ConvergenceCheck(native, True, (failed,))
            return _FailedReplay(gamma, check), "equation_check_failed"
        return replayed, replayed.check.status

    def stall(self, variance: CancelledFamily, point: FloatArray) -> Certified | None:
        """Assess the stalled target once and carry the successful action to inference."""
        from powermean.inference.absorbed_convergence import apply_newton_check
        from powermean.solve.absorbed_convergence import at_newton_stall

        if variance != self.fit.variance:
            return None
        try:
            replayed, _ = self.replay(variance, point, "native_stop")
            if not isinstance(replayed, FEConvergencePoint) or replayed.effects is None:
                return None
            checked = apply_newton_check(
                at_newton_stall(replayed), self.fit.options.tol, scale=self.fit.scale
            )
        except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError):
            # This optional stop must not suppress the original continuation.
            return None
        return checked if checked.newton is not None and checked.check.accepted else None

    def certify(self, variance: CancelledFamily, point: FloatArray) -> Certified:
        """Certify ``point`` on the equation of ``variance`` with the fixed merit."""
        return self._certify(variance, point, runaway=False)

    def certify_runaway(
        self, variance: CancelledFamily, point: FloatArray
    ) -> Certified:
        """A refused runaway on the target cannot be retried or revisited."""
        return self._certify(variance, point, runaway=variance == self.fit.variance)

    def _certify(
        self, variance: CancelledFamily, point: FloatArray, *, runaway: bool
    ) -> Certified:
        stage = _stage_variance(variance)
        fit = self.fit
        try:
            root = point_at(fit.sample, fit.basis, point, normalized=True)
        except FloatingPointError as error:
            return _Unformed(immutable_array(np.asarray(point)), str(error))
        whole = WholePoint(fit.sample, stage, root)
        certify = _certify_runaway_point if runaway else certify_point
        return fit.work.run(
            "root_certificate",
            lambda: certify(
                whole,
                fit.controls,
                absorbed=fit.absorbed,
                scale=fit.scale,
                merit=self.merit,
            ),
        )

    def accepted(self, certified: Certified) -> bool:
        """Whether the certificate passes at either level (a light stage: R43)."""
        if isinstance(certified, FEConvergencePoint):
            return certified.check.accepted
        if isinstance(certified, _Light):
            return certified.accepted
        return isinstance(certified, FEPointCertificate) and certified.accepted

    def assessment(self, certified: Certified) -> Assessment:
        """The retry reading of the certificate; none of an unformed point."""
        if isinstance(certified, FEPointCertificate):
            return fe_assessment(certified)
        return Assessment(accepted=False, score=math.nan, error=math.nan)

    def status(self, certified: Certified, native: NativeReason) -> Status:
        """The status of the stage point (:func:`stage_status`)."""
        return stage_status(certified, native)

    def point(self, certified: Certified) -> FloatArray:
        """The point that the certificate assessed."""
        if isinstance(certified, (FEPointCertificate, FEConvergencePoint)):
            record = certified.point.record
            assert isinstance(record, RootPoint)
            return record.gamma
        return certified.gamma


def summary_of(certified: Certified) -> RootStageSummary:
    """The gates and quantities of a stage certificate, without its evaluation."""
    if isinstance(certified, (FEConvergencePoint, _FailedReplay)):
        nan = math.nan
        effects = (
            certified.effects if isinstance(certified, FEConvergencePoint) else None
        )
        return RootStageSummary(
            None,
            (),
            (),
            (),
            nan,
            nan,
            nan,
            None,
            None,
            "none",
            nan if effects is None else effects.maximum,
            MappingProxyType(
                {"convergence": certified.check.message}
                if not certified.check.accepted
                else {}
            ),
            convergence=certified.check,
            not_performed=FE_GATES,
        )
    if isinstance(certified, _Light):
        nan = math.nan
        text = (
            "stage before the target of the path: the native test only, no "
            f"certificate (R43); native {certified.native}"
        )
        return RootStageSummary(
            None,
            (),
            (),
            FE_GATES,
            nan,
            nan,
            nan,
            False,
            False,
            "none",
            nan,
            MappingProxyType({LIGHT_KEY: text}),
        )
    if isinstance(certified, _Unformed):
        nan = math.nan
        errors = MappingProxyType({"evaluation": certified.reason})
        return RootStageSummary(
            None,
            ("evaluation",),
            ("evaluation",),
            (),
            nan,
            nan,
            nan,
            False,
            False,
            "none",
            nan,
            errors,
        )
    measures, effects = certified.measures, certified.effects
    return RootStageSummary(
        certified.level,
        certified.strict,
        certified.secondary,
        certified.not_applicable,
        certified.scaled_score,
        certified.index_correction,
        math.nan if measures is None else measures.rcond,
        measures is not None and measures.positive_definite,
        measures is not None and measures.conditioned,
        certified.score_metric,
        math.nan if effects is None else effects.maximum,
        MappingProxyType({str(k): v for k, v in certified.errors.items()}),
    )


# ------------------------------------------------------------------- the start


def _convex_effects(history: CandidateHistory) -> tuple[FloatArray, ...] | None:
    """The effects held by the admitted native convex point, when formed.

    A fitted-index point's completed recovery or a profiled point's state.
    ``None`` where none was formed.
    """
    record = history.point
    if isinstance(record, PointProfile | ConditionalPoint):
        return tuple(record.state.coefficients)
    if isinstance(record, IndexPoint):
        recovery = record.recovered
        if recovery is None or not recovery.complete:
            return None
        normalization = recovery.normalization
        return None if normalization is None else normalization.effects
    return None


def convex_start(
    sample: FESample, basis: CertificateBasis, history: CandidateHistory
) -> tuple[RootPoint | None, float | None]:
    """The convex point in the full coordinates, and its index gap, if formed."""
    record = history.point
    effects = _convex_effects(history)
    if (
        not isinstance(record, PointProfile | ConditionalPoint | IndexPoint)
        or effects is None
    ):
        return None, None
    try:
        alpha = coordinates(basis, effects)
        gamma = np.concatenate([record.theta, alpha])
        start = point_at(sample, basis, gamma)
        gap = checked_difference(start.index, record.index, "start gap")
    except FloatingPointError:
        return None, None
    return start, float(np.max(np.abs(gap))) if gap.size else 0.0


def _initializer(
    fit: _Fit,
    start: FloatArray | None,
    convex: ConvexRunner | None,
    pilot: ConvexFit | None = None,
) -> AbsorbedRootInitializer:
    """The caller's start, a same-sample convex fit or the variance pilot."""
    if pilot is not None and (start is not None or convex is not None):
        raise ValueError("a variance pilot supplies the complete root start")
    if start is not None:
        alpha = np.zeros(fit.basis.n_kept)
        point: RootPoint | None = None
        try:
            point = point_at(fit.sample, fit.basis, np.concatenate([start, alpha]))
        except FloatingPointError:
            point = None
        return AbsorbedRootInitializer(
            "user_start", None, False, None, None, None, None, point, None
        )
    if pilot is None:
        if convex is None:
            raise ValueError("an automatic start needs the same-sample convex fit")
        kind, variance = nearest_convex(fit.variance)
        candidate, history = convex(variance)
    else:
        kind = "variance_pilot"
        candidate, history = pilot
        variance = candidate.variance
        if type(variance) is not PowerVariance or outside_convex(variance):
            raise ValueError("the variance pilot needs a convex power")
    if candidate.sample is not fit.sample or history.sample is not fit.sample:
        raise ValueError("the convex initializer must solve the same sample")
    converged, status = convex_convergence(history)
    point, gap = convex_start(fit.sample, fit.basis, history)
    return AbsorbedRootInitializer(
        kind,
        variance,
        converged,
        status,
        history.reason,
        candidate,
        history,
        point,
        gap,
    )


def merit_at_start(
    sample: FESample,
    root_options: RootOptions,
    initializer: AbsorbedRootInitializer,
    *,
    work: WorkLog,
    layout: JointLayout | None = None,
    allowance: int | None = None,
) -> tuple[MeritFactor | None, str, str]:
    """The fixed merit at the start, or the reason and text of its absence.

    An unconverged automatic initializer, or one whose point has no representable
    effects, runs no root solve: its own operative reason. ``allowance``, when
    given, is the routing allowance of the merit's batched producer: root history
    binding passes the allowance that keeps its replay on the solve's producer.
    """
    point = initializer.point
    if initializer.kind != "user_start" and not initializer.converged:
        reason = initializer.reason or "native_stop"
        text = f"the nearest convex initializer did not converge ({reason})"
        return None, reason, text
    if point is None:
        what = (
            "the caller's start"
            if initializer.kind == "user_start"
            else "the convex point"
        )
        text = f"{what} has no representable full joint coordinates"
        return None, "numerical_breakdown", text
    metric = root_options.merit_metric
    routing = {} if allowance is None else {"allowance": allowance}
    try:
        factor = merit_factor(
            sample, point, metric, work=work, layout=layout, **routing
        )
    except np.linalg.LinAlgError as error:
        return None, "factorization_failure", f"merit {metric!r}: {error}"
    except (FloatingPointError, ValueError) as error:
        return None, "numerical_breakdown", f"merit {metric!r}: {error}"
    return factor, "", ""


# ------------------------------------------------------------------- the solve

# The runaway stop above tau = 2 with zero outcomes (R48 study, Question 3): the
# criterion is unbounded below there, and a fit ends once some zero row's index is
# more than this many units below its value at the start of the root solve.
RUNAWAY_DROP = 12.0


def runaway_stop(
    response: FloatArray,
    weights: FloatArray,
    variance: PowerVariance,
    opening: FloatArray,
) -> Callable[[_State], str] | None:
    """The runaway stop of the rows of zero outcome above ``tau = 2``, or ``None``.

    ``opening`` is the index at the start of the root solve (the Gamma fit, or a
    caller's start).  Below ``tau = 1`` and without zero outcomes on rows of
    positive weight there is no stop.
    """
    zero = (response == 0) & (weights > 0)
    if not (variance.tau > 2.0 and zero.any()):
        return None
    start = np.array(opening[zero], dtype=np.float64)

    def stop(state: _State) -> str:
        with np.errstate(all="ignore"):
            drop = float(np.min(state.point.index[zero] - start))
        if not drop < -RUNAWAY_DROP:
            return ""
        return (
            f"runaway stop: the index of a zero-outcome row fell {-drop:.3g} below "
            f"its value at the start (limit {RUNAWAY_DROP:g}); the criterion is "
            "unbounded below on this sample"
        )

    return stop


def _check(
    sample: object,
    variance: object,
    options: object,
    root_options: object,
    absorbed: object,
    *,
    start: FloatArray | None,
) -> None:
    """The preconditions of :func:`solve_absorbed_root`, with built-in errors."""
    if type(sample) is not FESample or sample.grouping is None:
        raise TypeError("sample must be an FESample with fixed-effect blocks")
    if sample.omega == 0:
        raise ValueError("omega = 0 is the linear path, not a Newton solve")
    if type(variance) is not PowerVariance or not outside_convex(variance):
        raise ValueError(NOT_ROOT)
    if type(options) is not SolverOptions or type(root_options) is not RootOptions:
        raise TypeError("options must be SolverOptions and RootOptions")
    if type(absorbed) is not AbsorbedOptions or absorbed.absorbed not in (
        "index",
        "profiled",
    ):
        raise TypeError("absorbed must be the explicit options of an organization")
    if start is not None:
        values = np.asarray(start)
        if values.shape != (sample.active.size,) or not np.isfinite(values).all():
            raise ValueError("start must hold one finite value per slope")


def _stage(outcome: StageOutcome[Certified]) -> AbsorbedRootStage:
    """The record of one stage outcome, with the summary of its retained point."""
    variance = _stage_variance(outcome.variance)
    certified = outcome.certified
    status = str(outcome.status)
    if isinstance(certified, _Light) and certified.accepted:
        status = LIGHT_ACCEPTED
    return AbsorbedRootStage(
        variance,
        outcome.attempts,
        outcome.retained,
        summary_of(certified),
        status,
        outcome.iterations,
        outcome.evaluations,
    )


def _root(
    fit: _Fit, initializer: AbsorbedRootInitializer, merit: MeritFactor
) -> tuple[tuple[StageOutcome[Certified], ...], int, bool]:
    """The stages, the target stage's index and whether continuation ran."""
    start = initializer.point
    assert start is not None
    options = fit.options
    certifier = _StageCertifier(fit, merit)
    response, weights = fit.sample.problem.response, fit.sample.data.weight_values

    def unit(variance: CancelledFamily) -> float:
        return score_unit(response, weights, variance)

    absorbed = fit.absorbed_root
    kernel: RootKernel[_State] = RootKernel(
        _equations(fit),
        _absorbed_direction(fit) if absorbed else _direction(fit),
        _whitener(fit, merit),
        options,
        fit.root_options,
        RootBudget(max(0, options.max_evaluations - initializer.evaluations)),
        fit.work,
        unit,
        certified_stop=True,
        criterion=_criterion if absorbed else None,
        runaway=(
            runaway_stop(response, weights, fit.variance, start.index)
            if absorbed
            else None
        ),
    )
    iterations = RootBudget(max(0, options.max_iter - initializer.iterations))
    run = RootRun(
        kernel,
        iterations,
        certifier,
        initializer.converged,
        runaway_certificate=(
            certifier.certify_runaway if absorbed and fit.short_refused_scale else None
        ),
        native_admission=fit.certification == "convergence",
        replay=certifier.replay if fit.certification == "convergence" else None,
        stall=certifier.stall if fit.certification == "convergence" else None,
    )
    _, origin = nearest_convex(fit.variance)
    if initializer.kind == "variance_pilot" and initializer.variance != origin:
        direct = run_root_stage(run, fit.variance, start.gamma)
        if absorbed:
            fit.path_end.append("direct")
        return (direct,), 0, False
    if absorbed:
        # D1 (R41, R67): the path in the power is the outer algorithm; the direct
        # stage at the target runs only where the path ends before it.
        newton = _absorbed_direction(fit, newton_only=True)
        corrector = replace(run, kernel=replace(kernel, direction=newton), light=_light)
        stages, final, ended = run_path(
            run, fit.variance, start.gamma, origin=origin.tau, corrector=corrector
        )
        fit.path_end.append(ended)
        used = len(stages) > 1
    else:
        # The factored root stage keeps the base's order: direct, then continuation.
        direct = run_root_stage(run, fit.variance, start.gamma)
        stages, final, used = run_continuation(
            run, fit.variance, start.gamma, direct, origin=origin.tau
        )
    index = next(position for position, stage in enumerate(stages) if stage is final)
    return stages, index, used


def _criterion(state: _State) -> float:
    """``L = sum a l`` of the state, the measure of progress (R48)."""
    return state.criterion


# The trace's words for how the path ended (:data:`~powermean.solve.root_kernel.
# PathEnd`).
PATH_WORDS = {
    "path": "the path in the power reached the target",
    "runaway": "the path ended on the runaway stop",
    "direct after path": (
        "the path ended before the target; the direct stage at the target ran"
    ),
    "direct": "no path applies; the direct stage at the target ran",
}


def _absorbed_summary(steps: list[AbsorbedStep], ended: str) -> str:
    """The trace line of the absorbed iteration: how it ended, its steps and work."""
    kinds = {kind: sum(s.kind == kind for s in steps) for kind in KINDS}
    cg = sum(s.cg for s in steps)
    demeanings = sum(s.demeanings for s in steps)
    sweeps = sum(s.sweeps for s in steps)
    lsmr = sum(s.lsmr for s in steps)
    counted = ", ".join(f"{kind} {count}" for kind, count in kinds.items())
    return (
        f"absorbed iteration ({PATH_WORDS.get(ended, ended)}): {len(steps)} steps "
        f"({counted}), {cg} CG iterations, {demeanings} demeaned columns, "
        f"{lsmr} LSMR iterations, {sweeps} absorber sweeps"
    )


def _work(fit: _Fit) -> AbsorbedRootWork:
    """The counted work of the solve so far."""
    return AbsorbedRootWork(
        fit.work.snapshot(), tuple(fit.directions), fit.merit_calls.actions()
    )


def _without_root(
    fit: _Fit,
    initializer: AbsorbedRootInitializer,
    start: FloatArray | None,
    absence: tuple[str, str],
) -> AbsorbedRootCandidate:
    """The candidate where no root stage opened (module docstring, step 4)."""
    reason, message = absence
    return AbsorbedRootCandidate(
        sample=fit.sample,
        variance=fit.variance,
        start=None if start is None else FloatStorage.store(np.asarray(start)),
        options=fit.options,
        root_options=fit.root_options,
        absorbed=fit.absorbed,
        initializer=initializer,
        merit=None,
        merit_reason=message,
        stages=(),
        target_stage=None,
        continuation_used=False,
        point=None,
        certificate=None,
        reason=reason,
        message=message,
        native=None,
        work=_work(fit),
        timing=fit.timing(),
        certification=fit.certification,
    )


# Only the originating fit coordinator can select this reporting policy.
_OWNED_TERMINAL_COVARIANCE = object()


def solve_absorbed_root(
    sample: FESample,
    variance: PowerVariance,
    options: SolverOptions,
    root_options: RootOptions,
    absorbed: AbsorbedOptions,
    *,
    scale: FEScaleProvider,
    convex: ConvexRunner | None,
    start: FloatArray | None = None,
    _terminal_covariance: object = None,
    certification: Certification = "full",
    _variance_pilot: ConvexFit | None = None,
) -> AbsorbedRootCandidate:
    """Solve the absorbed joint equation outside ``[1, 2]`` (module docstring).

    Parameters
    ----------
    sample : FESample
        The authoritative target sample, with fixed-effect blocks.
    variance : PowerVariance
        The target working variance, ``tau`` outside ``[1, 2]``.
    options : SolverOptions
        The resolved options: the convex initializer's, the root solve's native
        tolerance, budgets, contraction, retry and ``rcond_min``, and the
        certificate's controls.
    root_options : RootOptions
        ``root_armijo``, ``root_max_backtracks``, ``root_max_iter``,
        ``merit_metric``, ``continuation`` and ``continuation_step``.
    absorbed : AbsorbedOptions
        The explicit options of the organization requested at the fit; its convex
        initializer runs that organization.
    scale : FEScaleProvider
        The fit's covariance provider of the coefficient gate.
    convex : callable or None
        The caller's same-sample convex fit of the requested organization at a
        convex variance, returning its candidate and its audit; required without
        ``start``.
    start : array of float, optional
        The caller's slopes in the solver's coordinates.

    Returns
    -------
    AbsorbedRootCandidate
        The candidate and its trace; no claim of uniqueness or existence.
    """
    _check(sample, variance, options, root_options, absorbed, start=start)
    clock = (time.perf_counter(), time.process_time())
    basis = owned_basis(sample)
    design = sample.design
    matrix = np.zeros((sample.count, 0)) if design is None else design.matrix
    fit = _Fit(
        sample,
        variance,
        options,
        root_options,
        absorbed,
        scale,
        basis,
        immutable_array(matrix),
        JointLayout(basis, int(matrix.shape[1])),
        certificate_controls(options),
        WorkLog(),
        clock,
        native=NativeProjection(basis.grouping, sample.active_names),
        absorbed_root=True,
        short_refused_scale=(
            _terminal_covariance is _OWNED_TERMINAL_COVARIANCE
            and start is None
            and absorbed.absorbed == "profiled"
        ),
        certification=certification,
    )
    caller = None if start is None else immutable_array(np.asarray(start))
    initializer = _initializer(fit, caller, convex, _variance_pilot)
    merit, reason, text = merit_at_start(
        sample, root_options, initializer, work=fit.work, layout=fit.layout
    )
    if merit is None:
        return _without_root(fit, initializer, caller, (reason, text))
    # The fixed merit stays live through every stage, its certificates (their
    # curvature, ordinary and bread factors) and the returned candidate.
    with live_siblings(merit_bytes(merit)):
        try:
            stages, index, used = _root(fit, initializer, merit)
        except _AbandonedError:
            # The absorbed iteration failed its own check; ``fit.fallback`` holds why.
            assert fit.fallback
        if fit.fallback:
            # R76: the factored root stage, from the same start with fresh budgets
            # and records, where the absorbed iteration failed its own check.
            reason_absorbed = fit.fallback[0]
            fit = replace(
                fit,
                work=WorkLog(),
                native=None,
                directions=[],
                merit_calls=Calls(),
                absorbed_root=False,
                absorbed_steps=[],
                fallback=[],
                path_end=[],
            )
            stages, index, used = _root(fit, initializer, merit)
            route = f"factored root stage (fallback: {reason_absorbed})"
        else:
            route = _absorbed_summary(fit.absorbed_steps, "".join(fit.path_end))
    final = stages[index]
    native = final.attempts[final.retained].native
    certified = final.certified
    point: RootPoint | None = None
    certificate: FEPointCertificate | None = None
    convergence: FEConvergencePoint | None = None
    message = (
        f"{OPERATION} from the {initializer.kind} start: stage {index} of "
        f"{len(stages)} on tau = {variance.tau!r}, native {native}"
    )
    attempt = final.attempts[final.retained]
    if attempt.newton_stall or attempt.message.startswith("runaway stop"):
        message = f"{message}; {attempt.message}"
    if isinstance(certified, (FEPointCertificate, FEConvergencePoint)):
        record = certified.point.record
        assert isinstance(record, RootPoint)
        point = record
        if isinstance(certified, FEPointCertificate):
            certificate = certified
        else:
            convergence = certified
    elif isinstance(certified, _FailedReplay):
        message = f"{message}; {certified.check.message}"
    else:
        # The target stage is never a light one (R43 keeps the full certificate).
        assert isinstance(certified, _Unformed)
        message = f"{message}; the point is not representable: {certified.reason}"
    seed = None
    if convergence is not None and convergence.check.accepted and fit.absorbed_steps:
        from powermean.inference.absorbed_convergence import expected_bread_requested

        last = fit.absorbed_steps[-1]
        if (
            last.tau == variance.tau and last.slopes is not None
            and last.slope_scale is not None and expected_bread_requested(scale)
        ):
            seed = last.slopes, last.slope_scale
    return AbsorbedRootCandidate(
        sample=sample,
        variance=variance,
        start=None if caller is None else FloatStorage.store(caller),
        options=options,
        root_options=root_options,
        absorbed=absorbed,
        initializer=initializer,
        merit=merit,
        merit_reason="",
        stages=tuple(_stage(stage) for stage in stages),
        target_stage=index,
        continuation_used=used,
        point=point,
        certificate=certificate,
        reason=native,
        message=message,
        native=native,
        work=_work(fit),
        timing=fit.timing(),
        route=route,
        path_end="".join(fit.path_end),
        certification=certification,
        convergence=convergence,
        _expected_slope_seed=seed,
    )
