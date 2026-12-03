"""Fresh original equations of a native-converged joint fixed-effect point.

The final solver/recovery history supplies the native stop and its decrement.
One fresh row evaluation is shared by the original level checks, the native score
replay and requested inference. No certificate geometry or score direction is
formed here.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from powermean.fe.absorb_numeric import checked_quotient, group_sums
from powermean.fe.certificate_basis import owned_basis
from powermean.model.variance import score_unit
from powermean.solve.absorbed_certificate import CandidateAudit, FEGate, _fresh
from powermean.solve.absorbed_certificate_geometry import moment
from powermean.solve.absorbed_certificate_history import index_history, profiled_history
from powermean.solve.absorbed_certificate_inner import _recovery_checks
from powermean.solve.absorbed_certificate_point import (
    _admit_numeric_point,
    admit_prepared_point,
    problem_of,
    WorkStep,
)
from powermean.solve.absorbed_convergence_records import FEConvergencePoint
from powermean.solve.absorbed_direction import IndexPoint
from powermean.solve.assessment import certificate_controls
from powermean.solve.convergence import ConvergenceCheck, EquationCheck
from powermean.solve.newton_absorbed import IndexCandidate, IndexFinal
from powermean.solve.newton_profiled import ProfiledCandidate
from powermean.solve.profiled_trigger import WholePoint
from powermean.solve.profiled_loss import FinalWork
from powermean.solve.absorbed_root_records import RootPoint
from powermean.solve.reduced_nonlinear import ConditionalPoint
from powermean.systems.profiled import PointProfile

if TYPE_CHECKING:
    from powermean.fe.certificate_basis import CertificateBasis
    from powermean.model.rows import RowEvaluation
    from powermean.model.variance import FloatArray
    from powermean.solve.absorbed_certificate_history import CandidateHistory
    from powermean.solve.absorbed_certificate_point import AdmittedPoint, FreshRows
    from powermean.solve.absorbed_certificate_scale import FEScaleProvider
    from powermean.solve.m1_options import AbsorbedOptions
    from powermean.solve.compact_assembly import JointLayout
    from powermean.solve.options import SolverOptions
    from powermean.systems.profiled import ProfiledProblem
    from powermean.solve.warm_joint_native import NativeProjection


def _maximum(values: FloatArray) -> float:
    """A measured infinity norm, including a genuine empty slope restriction."""
    return float(np.max(np.abs(values))) if values.size else 0.0


def _native_gradient(
    point: AdmittedPoint, rows: FreshRows, *, full_gradient: bool
) -> FloatArray:
    """Replay the native averaging order: ``X' ((-a*r)/A)``, then all levels.

    Original level equations use sums divided by each level's weight and score
    unit. Those different required checks cannot be substituted algebraically
    for the engine's averaged score, whose division precedes summation.
    """
    sample = point.sample
    design = sample.design
    values = np.zeros((sample.count, 0)) if design is None else design.matrix
    total = float(np.sum(rows.weights))
    if not math.isfinite(total) or total <= 0:
        raise FloatingPointError("the native raw-weight total is not positive finite")
    v = checked_quotient(-rows.b, np.asarray(total), "averaged original score")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        slopes = values.T @ v
    parts = [slopes]
    if full_gradient:
        grouping = sample.grouping
        assert grouping is not None
        parts.extend(group_sums(v, block.codes, block.n_levels) for block in grouping.blocks)
    found = np.concatenate(parts)
    if not np.isfinite(found).all():
        raise FloatingPointError("the fresh native gradient is not representable")
    return found


def replay_joint_point(
    whole: WholePoint[PointProfile | ConditionalPoint | IndexPoint | RootPoint],
    options: SolverOptions,
    absorbed: AbsorbedOptions,
    *,
    native_reason: str,
    native_converged: bool,
    basis: CertificateBasis | None = None,
    numeric: ProfiledProblem | None = None,
    native_projection: NativeProjection | None = None,
    layout: JointLayout | None = None,
) -> FEConvergencePoint:
    """Admit the actual index, then perform its applicable fresh native checks."""
    point, prepared = (
        _admit_numeric_point(whole, absorbed, numeric)
        if numeric is not None and type(whole.point) is not RootPoint
        else admit_prepared_point(whole, absorbed)
    )
    basis = owned_basis(point.sample) if basis is None else basis
    if basis.grouping is not point.sample.grouping:
        raise ValueError("the replay basis belongs to another sample")
    if layout is not None and layout.basis is not basis:
        raise ValueError("the replay layout belongs to another basis")
    if not native_converged:
        return FEConvergencePoint(
            ConvergenceCheck(native_reason, False, ()), point, basis, None, None, ()
        )
    errors: dict[FEGate, str] = {}
    root_score = None
    steps: list[WorkStep] = []
    evaluated: list[RowEvaluation | None] = [None]
    rows, effects = _fresh(
        point,
        errors,
        steps,
        prepared,
        _evaluation=evaluated,
        _allow_root_rows=point.selected_root,
    )
    checks: list[EquationCheck] = [
        EquationCheck(name, math.nan, "original transformed equations", None, reason)
        for name, reason in errors.items()
    ]
    if effects is not None:
        checks.append(
            EquationCheck(
                "all original fixed-effect levels",
                effects.maximum,
                "sum_g(a*r)/(score_unit*sum_g(a))",
                options.tol,
            )
        )
    if rows is not None:
        try:
            unit = score_unit(point.sample.problem.response, rows.weights, whole.variance)
            bound = unit * options.gradient_tol
            if point.selected_root:
                design = point.sample.design
                matrix = (
                    np.zeros((point.sample.count, 0)) if design is None else design.matrix
                )
                score = moment(matrix, rows.b, basis)
                root_score = score
                checks.append(
                    EquationCheck("joint root score", _maximum(score), "B' (a*r)", bound)
                )
            elif point.n_slopes:
                gradient = _native_gradient(
                    point, rows, full_gradient=point.kind in ("index", "reduced")
                )
                checks.append(
                    EquationCheck(
                        "native averaged joint score",
                        _maximum(gradient),
                        "native scaled coordinates, (-a*r)/sum(a)",
                        bound,
                    )
                )
            if (
                effects is not None
                and point.inner.profile_tol is not None
                and not point.selected_root
            ):
                maximum = effects.maximum
                if type(point.record) is ConditionalPoint:
                    maximum = _maximum(effects.means[point.record.block])
                checks.append(
                    EquationCheck(
                        "final profile equations",
                        maximum,
                        "original profiled-level score/(score_unit*level weight)",
                        point.inner.profile_tol,
                    )
                )
            if type(point.record) is IndexPoint:
                recovery = point.record.recovered
                if recovery is None:
                    raise FloatingPointError("the returned index has no final recovery")
                problem = numeric or problem_of(point.sample, whole.variance)
                for check in _recovery_checks(problem, point, recovery, options.tol):
                    if check.applicable:
                        checks.append(
                            EquationCheck(
                                check.name,
                                math.nan if check.value is None else check.value,
                                "original final recovery and normalization",
                                min(check.bounds) if check.bounds else None,
                                check.reason,
                            )
                        )
        except (FloatingPointError, ValueError) as error:
            checks.append(
                EquationCheck(
                    "native equation replay", math.nan, "original solver units", None, str(error)
                )
            )
    replay_check = ConvergenceCheck(native_reason, True, tuple(checks))
    return FEConvergencePoint(
        replay_check, point, basis, rows, effects, tuple(steps), evaluation=evaluated[0],
        _native=native_projection, _score=root_score, _layout=layout,
    )


def at_newton_stall(record: FEConvergencePoint) -> FEConvergencePoint:
    """Keep the actual raw score as a diagnostic for the target's Newton stop."""
    if not record.point.selected_root:
        raise ValueError("a Newton stall requires a selected joint root")
    equations = tuple(
        replace(
            eq, name="joint root score at line-search stall", bound=None,
            reason=f"Diagnostic raw score; ordinary native bound {eq.bound!r}. "
            "The original-index Newton step decides this stall.",
        ) if eq.name == "joint root score" else eq
        for eq in record.check.equations
    )
    return replace(record, check=replace(record.check, equations=equations))


def native_history_converged(history: CandidateHistory) -> bool:
    """Read actual native/final evidence, never a full-certificate override."""
    final = history.final
    if (
        not isinstance(final, (FinalWork, IndexFinal))
        or not final.complete
        or history.point is None
    ):
        return False
    if not history.sample.active.size:
        return history.reason == "profile_only" or (
            history.reason == "native_stop" and history.native == "native_stop"
        )
    if (
        history.retained is not None
        and type(history.candidate) is ProfiledCandidate
        and history.candidate.attempts[history.retained].native_converged
    ):
        return True
    if history.reason != "native_stop":
        return False
    if history.native == "native_stop":
        return True
    # A same-point false alarm may interrupt a native-converged iteration before
    # it writes its native alias. Its original explicit convergence bit remains.
    candidate = history.candidate
    alarm = getattr(candidate, "polished_alarm", None)
    return alarm is not None and bool(alarm.converged)


def audit_joint_candidate(
    candidate: ProfiledCandidate | IndexCandidate,
    *,
    scale: FEScaleProvider,
    numeric: ProfiledProblem | None = None,
    basis: CertificateBasis | None = None,
    replay: FEConvergencePoint | None = None,
) -> CandidateAudit:
    """One selected native endpoint and fresh replay, then its requested inference."""
    from powermean.inference.absorbed_convergence import apply_inference, apply_newton_check

    history = (
        profiled_history(candidate, _problem=numeric)
        if type(candidate) is ProfiledCandidate
        else index_history(candidate, _problem=numeric)
    )
    controls = certificate_controls(candidate.options)
    if history.point is None:
        return CandidateAudit(history, controls, None)
    if not isinstance(history.point, (PointProfile, ConditionalPoint, IndexPoint)):
        raise TypeError("a convex joint audit requires its actual nonlinear point")
    native_converged = native_history_converged(history)
    if (
        replay is not None
        and replay.point.record is history.point
        and replay.point.sample is history.sample
        and replay.point.variance == candidate.variance
        and replay.check.native_converged == native_converged
    ):
        record = (
            replay
            if replay.check.native_reason == history.reason
            else replace(replay, check=replace(replay.check, native_reason=history.reason))
        )
    else:
        record = replay_joint_point(
            WholePoint(history.sample, candidate.variance, history.point),
            candidate.options,
            candidate.absorbed,
            native_reason=history.reason,
            native_converged=native_converged,
            basis=basis,
            numeric=numeric,
        )
    record = apply_newton_check(record, candidate.options.tol, final=history.final)
    record = apply_inference(record, scale, final=history.final)
    return CandidateAudit(history, controls, None, convergence=record)
