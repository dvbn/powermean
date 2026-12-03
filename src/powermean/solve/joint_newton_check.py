"""Light original-joint endpoint action, reusing the selected solve's work.

A matching final response, factor or slope projection keeps its existing
precedence. A cold endpoint tries the ordinary observed factor first. Eligible
positive metrics retain the absorbed solve on a declined factor. Each action
measures the index RMS directly; external imported actions keep their replay.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from powermean.fe.absorb import AbsorptionResult, _bound
from powermean.fe.absorb_numeric import candidate, fresh_check, prepare_weights
from powermean.fe.certificate_basis import CertificateBasis, embed, lift
from powermean.fe.reductions import immutable_array
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_block import BlockFactor, block_factorized
from powermean.solve.absorbed_certificate_geometry import (
    compact_hessian, equilibration, moment, scaled_ordinary,
)
from powermean.solve.absorbed_certificate_point import AdmittedPoint, FreshRows, WorkStep
from powermean.solve.compact_assembly import kept_block
from powermean.solve.joint_absorbed_step import solve
from powermean.solve.joint_coordinates import CoordinateMap
from powermean.solve.newton_absorbed import IndexFinal
from powermean.solve.newton_check import checked_action, failed, index_check
from powermean.solve.profiled_loss import FinalWork
from powermean.solve.reduced_execution import ReducedExecution
from powermean.solve.warm_joint_native import NativeProjection

if TYPE_CHECKING:
    from powermean.solve.absorbed_certificate_factor import FactorRecord, SuperLU
    from powermean.solve.compact_matrix import CompactMatrix
    from powermean.solve.compact_assembly import JointLayout
    from powermean.solve.convergence import EquationCheck
    from powermean.solve.sparse_matrix import SparseMatrix


@dataclass(frozen=True, eq=False)
class NewtonFactor:
    """One actual observed matrix/factor, shared only at the same endpoint."""

    matrix: CompactMatrix | SparseMatrix
    scale: FloatArray
    record: FactorRecord
    factor: SuperLU


@dataclass(frozen=True, eq=False)
class JointNewtonCheck:
    """A measured step, its immutable direction and reusable observed work."""

    equation: EquationCheck
    correction: FloatArray | None
    projection: AbsorptionResult | None = None
    gram: FloatArray | None = None
    factor: NewtonFactor | None = None
    work: tuple[WorkStep, ...] = ()
    projection_curvature: FloatArray | None = None
    expected_curvature: FloatArray | None = None


def index_change(
    design: FloatArray, basis: CertificateBasis, correction: FloatArray
) -> FloatArray:
    """The original full index, including every kept nuisance coordinate."""
    k = design.shape[1]
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        return design @ correction[:k] + lift(basis, embed(basis, correction[k:]))


def replay_action(
    direction: JointNewtonCheck,
    design: FloatArray,
    basis: CertificateBasis,
    rows: FreshRows,
    tolerance: float,
) -> EquationCheck:
    """Validate a retained action directly; do not solve it again at handoff."""
    if direction.correction is None:
        # An unavailable action already refuses the point. It is never proof of
        # acceptance, and its numerical diagnostic remains in the work record.
        return failed(tolerance, "original Newton action unavailable")
    try:
        score = moment(design, rows.b, basis)
        checked_action(
            score,
            direction.correction,
            lambda value: moment(
                design, rows.curvature * index_change(design, basis, value), basis
            ),
        )
        change = index_change(design, basis, direction.correction)
        multiplicity = rows.weights if rows.frequency else np.ones(change.shape)
        return index_check(change, multiplicity, tolerance)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return failed(tolerance, "original Newton action unavailable")


def _final_projection(
    point: AdmittedPoint, rows: FreshRows, final: object
) -> tuple[AbsorptionResult | None, FloatArray | None]:
    """Authenticate the actual final observed projection, without reabsorbing X."""
    if not isinstance(final, (FinalWork, IndexFinal)) or final.point is not point.record:
        return None, None
    absorbed = final.absorbed
    sample, inner = point.sample, point.inner
    if (
        not final.complete or absorbed is None or absorbed.matrix is None
        or absorbed.failure or sample.design is None or sample.grouping is None
        or (isinstance(final, FinalWork) and final.purpose != "result")
        or not np.array_equal(absorbed.weights.view(np.uint64), rows.curvature.view(np.uint64))
    ):
        return None, None
    result = absorbed.result
    try:
        if (
            not result.converged or result.sweeps > inner.max_sweeps
            or result.tolerance != inner.tolerance
            or result.acceleration is not inner.acceleration
        ):
            return None, None
        prepared = prepare_weights(sample.grouping, rows.curvature)
        coefficients = _bound(result.state, prepared, sample.active_names)
        within = candidate(sample.design.matrix, coefficients, sample.grouping)
        if not np.array_equal(within.view(np.uint64), result.residual.view(np.uint64)):
            return None, None
        if fresh_check(within, prepared).maximum > inner.tolerance:
            return None, None
        return result, absorbed.matrix
    except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError):
        return None, None


def _workspace(
    point: AdmittedPoint, basis: CertificateBasis,
    offered: NativeProjection | None,
) -> tuple[NativeProjection, CoordinateMap]:
    """Borrow the fit's invariant layout while its workspace is still alive."""
    problem = point._numeric_problem
    execution = None if problem is None else vars(problem).get("_reduced_execution")
    native = getattr(execution, "native", None)
    mapping = getattr(execution, "coordinates", None)
    if not isinstance(mapping, CoordinateMap) or mapping._basis is not basis:
        mapping = CoordinateMap(basis)
    if isinstance(native, NativeProjection) and native.grouping is point.sample.grouping:
        return native, mapping
    if isinstance(offered, NativeProjection) and offered.grouping is point.sample.grouping:
        return offered, mapping
    assert point.sample.grouping is not None
    return NativeProjection(point.sample.grouping, point.sample.active_names), mapping


def _final_response(
    point: AdmittedPoint, basis: CertificateBasis, rows: FreshRows,
    final: object, projection: AbsorptionResult | None, gram: FloatArray | None,
    coordinate_map: CoordinateMap,
) -> FloatArray | None:
    """Borrow the indexed final nuisance response at the same original endpoint."""
    if (
        not isinstance(final, IndexFinal) or final.point is not point.record
        or final.rows is None or final.rhs is None or final.rhs.status != "converged"
        or not np.array_equal(final.rows.right.view(np.uint64), rows.b.view(np.uint64))
        or not np.array_equal(final.rows.curvature.view(np.uint64), rows.curvature.view(np.uint64))
        or (not np.any(rows.b) and not (rows.curvature > 0).all())
    ):
        return None
    design = point.sample.design
    matrix = np.empty((point.sample.count, 0)) if design is None else design.matrix
    try:
        k = matrix.shape[1]
        beta = np.zeros(k)
        effects = final.rhs.alpha
        if k:
            if projection is None or gram is None:
                return None
            beta = np.linalg.solve(gram, projection.residual.T @ rows.b)
            effects = tuple(
                h - x @ beta for h, x in zip(effects, projection.state.coefficients, strict=True)
            )
        correction = np.concatenate((beta, coordinate_map(basis, effects)))
        return correction
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return None


def _owned_final_action(
    point: AdmittedPoint, basis: CertificateBasis, rows: FreshRows,
    final: object, tolerance: float,
) -> JointNewtonCheck | None:
    """Borrow an actual profiled final operator before reconstructing its work.

    Indexed final work already owns a nuisance response and keeps its existing
    precedence. The ordinary factor's owner checks its exact endpoint and raw
    weights; its forward action measures the index without a certificate replay.
    Requested inference retains the original projection and Gram independently.
    """
    if (
        not isinstance(final, FinalWork) or not final.complete
        or final.purpose != "result" or final.point is not point.record
    ):
        return None
    numeric = point._numeric_problem
    execution = None if numeric is None else vars(numeric).get("_reduced_execution")
    if not isinstance(execution, ReducedExecution):
        return None
    offered = execution.offer(point, rows, basis)
    if offered is None:
        return None
    backend = offered.factor
    before_refinements = backend.refinements if isinstance(backend, BlockFactor) else 0
    before_backend = backend.backend if isinstance(backend, BlockFactor) else None
    # This existing helper forms the moment once, preserves its range recovery,
    # applies the actual forward factor and returns the finite original index.
    correction, change = execution._direct_step(offered, rows.b)
    metadata = (
        backend.current_record(offered.record)
        if isinstance(backend, BlockFactor) else offered.record
    )
    refinements = (
        backend.refinements - before_refinements if isinstance(backend, BlockFactor) else 0
    )
    pivoted = int(
        isinstance(backend, BlockFactor)
        and before_backend != "pivoted_lu" and backend.backend == "pivoted_lu"
    )
    projection, gram = None, None
    current, absorbed = execution.current, final.absorbed
    if (
        current is not None and absorbed is not None
        and current.factor is offered.factor
        and current.raw is offered.raw
        and current.prepared.weights is offered.weights
        and current.absorbed.result is offered.projection
        and absorbed.result is offered.projection
        and not absorbed.failure
        and absorbed.matrix is not None
        and current.absorbed.matrix is absorbed.matrix
    ):
        result = absorbed.result
        inner = point.inner
        if (
            result.converged and result.sweeps <= inner.max_sweeps
            and result.tolerance == inner.tolerance
            and result.acceleration is inner.acceleration
        ):
            projection, gram = result, absorbed.matrix
    multiplicity = rows.weights if rows.frequency else np.ones(change.shape)
    work = (WorkStep(
        "Newton check final factor", "completed", "reused same-point observed forward factor",
        (("score moments", 1), ("observed forward actions", 1),
         ("reused final factors", 1), ("reused slope projections", int(projection is not None)),
         ("factor refinements", refinements), ("pivoted factor fallbacks", pivoted)),
    ),)
    return JointNewtonCheck(
        index_check(change, multiplicity, tolerance), immutable_array(correction),
        projection, gram,
        NewtonFactor(offered.raw, offered.scale, metadata, backend),
        work, rows.curvature if projection is not None else None,
    )


def _observed_action(
    design: FloatArray, basis: CertificateBasis, rows: FreshRows,
    score: FloatArray, tolerance: float, *, layout: JointLayout | None,
    steps: list[WorkStep], reused_score: bool,
) -> tuple[FloatArray, EquationCheck, NewtonFactor]:
    """Apply the ordinary current factor once and record its actual work."""
    raw = compact_hessian(design, rows.curvature, basis, layout=layout)
    scale = equilibration(raw)
    block = layout.block if layout is not None else kept_block(basis, design.shape[1])
    metadata, backend = block_factorized(
        scaled_ordinary(raw, scale), "ordinary", block,
        allowance=None, transpose_only=False,
    )
    if backend is None:
        steps.append(WorkStep(
            "Newton check factor", "refused", metadata.reason,
            (("ordinary factor requests", 1), ("forward action requests", 0)),
        ))
        raise FloatingPointError(
            f"the original Newton factor failed: {metadata.reason}"
        )
    before_backend = backend.backend if isinstance(backend, BlockFactor) else None
    before_refinements = backend.refinements if isinstance(backend, BlockFactor) else 0
    completed = False
    try:
        correction = backend.solve(score / scale) / scale
        if not np.isfinite(correction).all():
            raise FloatingPointError("the original Newton action is not finite")
        change = index_change(design, basis, correction)
        multiplicity = rows.weights if rows.frequency else np.ones(change.shape)
        equation = index_check(change, multiplicity, tolerance)
        if equation.reason:
            raise FloatingPointError(equation.reason)
        completed = True
    finally:
        refinements, pivoted = 0, 0
        if isinstance(backend, BlockFactor):
            metadata = backend.current_record(metadata)
            refinements = backend.refinements - before_refinements
            pivoted = int(before_backend == "diagonal_schur"
                          and backend.backend != "diagonal_schur")
            completed = completed and backend.backend != "refused"
        steps.append(WorkStep(
            "Newton check factor", "completed" if completed else "refused",
            "observed forward action",
            (("reused original scores", int(reused_score)),
             ("reused joint layouts", int(layout is not None)),
             ("ordinary factor requests", 1), ("forward action requests", 1),
             ("accepted factor refinements", refinements),
             ("pivoted factor attempts", pivoted)),
        ))
    return correction, equation, NewtonFactor(raw, scale, metadata, backend)


def _with_expected_bread(
    action: JointNewtonCheck,
    offer: Callable[[], tuple[FloatArray, bool] | None] | None,
) -> JointNewtonCheck:
    """Carry reusable bread work on the action before issuing it."""
    if offer is None or action.factor is None or not action.equation.passed:
        return action
    try:
        expected = offer()
        if expected is None:
            return action
        weights, same = expected
        return replace(
            action, factor=action.factor if same else None, expected_curvature=weights
        )
    except MemoryError:
        # The completed action still serves the original inference path.
        return action


def joint_check(
    point: AdmittedPoint,
    basis: CertificateBasis,
    rows: FreshRows,
    tolerance: float,
    *,
    final: object = None,
    native: NativeProjection | None = None,
    score: FloatArray | None = None,
    layout: JointLayout | None = None,
    offer_expected: Callable[[], tuple[FloatArray, bool] | None] | None = None,
) -> JointNewtonCheck:
    """Measure one original-Jacobian correction without changing the point."""
    inner, sample = point.inner, point.sample
    design = np.empty((sample.count, 0)) if sample.design is None else sample.design.matrix
    steps: list[WorkStep] = []
    projection, gram = None, None
    factor = None
    reused_score = score is not None
    try:
        try:
            owned = _owned_final_action(point, basis, rows, final, tolerance)
            if owned is not None:
                return _with_expected_bread(owned, offer_expected)
        except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError) as error:
            # A declined optional offer leaves the original current action.
            steps.append(WorkStep("Newton check final factor", "refused", str(error), None))
        score = moment(design, rows.b, basis) if score is None else score
        correction = None
        change = None
        equation = None
        eligible = (rows.curvature >= 0).all() and (
            np.any(score) or (rows.curvature > 0).all()
        )
        workspace = None
        if eligible and isinstance(final, (FinalWork, IndexFinal)):
            try:
                projection, gram = _final_projection(point, rows, final)
                if isinstance(final, IndexFinal):
                    workspace = _workspace(point, basis, native)
                    correction = _final_response(
                        point, basis, rows, final, projection, gram, workspace[1]
                    )
                if correction is not None:
                    steps.append(WorkStep(
                        "Newton check final RHS", "completed", "reused original final X and nuisance response",
                        (("reused nuisance responses", 1),),
                    ))
            except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError) as error:
                steps.append(WorkStep("Newton check implicit action", "refused", str(error), None))
        # Borrow a checked final projection first. A cold endpoint pays for
        # the ordinary factor before starting an optional grouped iteration.
        routes = (
            ("absorption", "factor") if projection is not None
            else ("factor", "absorption")
        )
        for route in routes:
            if correction is not None:
                break
            try:
                if route == "factor":
                    correction, equation, factor = _observed_action(
                        design, basis, rows, score, tolerance,
                        layout=layout, steps=steps, reused_score=reused_score,
                    )
                elif eligible:
                    if workspace is None:
                        workspace = _workspace(point, basis, native)
                    projection_solver, coordinate_map = workspace
                    prepared = prepare_weights(basis.grouping, rows.curvature)
                    offer = solve(
                        projection_solver, design, basis, prepared, rows.b,
                        tolerance=inner.tolerance, max_sweeps=inner.max_sweeps,
                        acceleration=inner.acceleration, projection=projection, gram=gram,
                        coordinate_map=coordinate_map, score=score,
                    )
                    steps.append(WorkStep(
                        "Newton check absorption", "completed" if offer.step is not None else "refused",
                        offer.reason,
                        None if offer.work is None else (
                            ("slope sweeps", offer.work.slopes.sweeps),
                            ("slope visits", offer.work.slopes.visits),
                            ("nuisance solves", offer.work.dual.solves),
                            ("nuisance sweeps", offer.work.dual.sweeps),
                            ("nuisance matvecs", offer.work.dual.matvecs),
                            ("reused slope projections", int(projection is not None)),
                        ),
                    ))
                    if offer.step is not None:
                        correction, change = offer.step.solved, offer.step.change
                        projection, gram = offer.projection, offer.gram
            except (
                ArithmeticError, ValueError, MemoryError, RuntimeError, np.linalg.LinAlgError
            ) as error:
                steps.append(WorkStep(
                    f"Newton check {route} action", "refused", str(error), None
                ))
        if correction is None:
            raise FloatingPointError("no original Newton action was available")
        if equation is None:
            if not np.isfinite(correction).all():
                raise FloatingPointError("the original Newton action is not finite")
            if change is None:
                change = index_change(design, basis, correction)
            multiplicity = rows.weights if rows.frequency else np.ones(change.shape)
            equation = index_check(change, multiplicity, tolerance)
        action = JointNewtonCheck(
            equation, immutable_array(correction), projection, gram, factor, tuple(steps),
            rows.curvature if eligible else None,
        )
        return _with_expected_bread(action, offer_expected)
    except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError) as error:
        steps.append(WorkStep(
            "Newton check action", "failed", f"{type(error).__name__}: {error}", None
        ))
        return JointNewtonCheck(
            failed(tolerance, "original Newton action unavailable"),
            None, work=tuple(steps),
        )
