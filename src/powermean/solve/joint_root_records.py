"""The records of a joint root solve outside ``tau in [1, 2]``: start, stages, result.

``design/02_computation.md``, Sections 5.3, 6 (starting values and the continuation
path, recorded) and 9 (provenance: the resolved solver, options and start, and the
trace); ``DESIGN.md``, Section 6.3 ("the start that produced the reported solution is
stored").  The solve itself is :mod:`powermean.solve.joint_root`.  These records hold
what ran and what it cost; none certifies anything: the conclusion's certificate
decides, and a candidate is never a certified solution.

- :class:`JointRootInitializer`: the start of the root solve, the caller's (accepted
  and recorded as given, never certified) or the nearest convex fit of the same system
  (PPML below ``tau = 1``, Gamma above ``tau = 2``), with the convex solver's own
  candidate and native convergence, its status and native reason (R41);
- :class:`StageSummary`: the gates and quantities of a stage point's certificate,
  without its evaluation;
- :class:`JointRootStage`: one variance stage, its attempts (the
  :class:`~powermean.solve.cancelled_records.RootAttemptRecord` of the shared kernel)
  and the summary of its retained point;
- :class:`JointRootCandidate`: the whole solve: start, resolved options and root
  options, initializer, merit metric and its fixed factor, stages, the stage of the
  target, continuation, the candidate point, the native reason of the conclusion, the
  counted work and the time, the initializer's included.

The solve-layer types are read for annotations only, so that
:mod:`powermean.solve.status` can name the candidate without an import cycle; arrays
are stored as owned bytes and handed out as fresh read-only views.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from powermean.systems.joint import JointReplay, JointSystem
    from powermean.fe._cancel_storage import FloatStorage
    from powermean.fe.admission_records import AdmissionWork
    from powermean.model.variance import FloatArray, PowerVariance
    from powermean.solve.cancelled_records import (
        MeritMetric,
        RootAttemptRecord,
        RootOptions,
    )
    from powermean.solve.certificate import Certificate, GateName, Level, ScoreMetric
    from powermean.solve.convergence import ConvergenceCheck
    from powermean.solve.newton_trace import NativeReason, NewtonCandidate, Timing
    from powermean.solve.options import SolverOptions
    from powermean.solve.starts import Start
    from powermean.solve.status import Status

InitializerKind = Literal["ppml_tau1", "gamma_tau2", "user_start"]


@dataclass(frozen=True, eq=False)
class JointRootInitializer:
    """The start of the root solve and how it was obtained.

    Attributes
    ----------
    kind : {"ppml_tau1", "gamma_tau2", "user_start"}
        The nearest convex fit below ``tau = 1`` or above ``tau = 2``, or the caller's
        start.
    variance : PowerVariance or None
        The convex working variance of the initializer fit; ``None`` for a caller's
        start.
    converged : bool
        Whether the same-sample convex fit reached its native stop at a finite
        evaluated point. A caller's start has no such claim.
    status, reason : str or None
        The status of the convex fit and the native reason of its retained attempt;
        ``None`` for a caller's start.
    newton : NewtonCandidate or None
        The convex solver's candidate and trace.
    certificate : Certificate or None
        Always ``None`` under R41; only the selected result is certified.
    """

    kind: InitializerKind
    variance: PowerVariance | None
    converged: bool
    status: Status | Literal["converged"] | None
    reason: NativeReason | None
    _point: FloatStorage
    newton: NewtonCandidate | None
    certificate: Certificate | None

    @property
    def certified(self) -> bool:
        """R41 reserves certification for the selected result."""
        return False

    @property
    def point(self) -> FloatArray:
        """The starting point of the root solve, a fresh read-only view."""
        return self._point.view()

    @property
    def iterations(self) -> int:
        """The convex solve's accepted Newton steps, charged to ``max_iter``."""
        return 0 if self.newton is None else self.newton.iterations

    @property
    def evaluations(self) -> int:
        """The convex solve's loss calls, charged to ``max_evaluations``."""
        return 0 if self.newton is None else self.newton.evaluations.total


@dataclass(frozen=True, eq=False)
class StageSummary:
    """The certificate of a stage point, read without its evaluation."""

    level: Level | None
    strict: tuple[GateName, ...]
    secondary: tuple[GateName, ...]
    scaled_score: float
    index_correction: float
    rcond: float
    positive_definite: bool
    conditioned: bool
    score_metric: ScoreMetric
    errors: Mapping[GateName, str]


@dataclass(frozen=True, eq=False)
class JointRootStage:
    """One variance stage of the root solve: its attempts and its certified point."""

    variance: PowerVariance
    attempts: tuple[RootAttemptRecord, ...]
    retained: int
    summary: StageSummary | None
    status: Status
    iterations: int
    evaluations: int
    convergence: ConvergenceCheck | None = None


@dataclass(frozen=True, eq=False)
class RootConditionEstimate:
    """The successful LAPACK estimate on the exact observed bread of a root solve.

    A full certificate already retains its immutable bread. A continuation summary
    discards the evaluation, so retain only a digest for that intermediate matrix.
    """

    estimate: float
    minimum: float
    bread: FloatArray | bytes

    @classmethod
    def capture(
        cls, certificate: Certificate, *, intermediate: bool = False
    ) -> RootConditionEstimate | None:
        """Capture only a successful factorization, at its original threshold."""
        evaluation = certificate.evaluation
        if not certificate.conditioned or evaluation is None:
            return None
        bread = evaluation.bread
        return cls(
            certificate.rcond,
            certificate.controls.rcond_min,
            hashlib.sha256(bread).digest() if intermediate else bread.view(),
        )

    def matches(self, retained: float, fresh: Certificate) -> bool:
        """Authenticate the stored estimate and replay the strict gate on its bread."""
        if (
            retained != self.estimate
            or self.minimum != fresh.controls.rcond_min
            or not fresh.conditioned
            or not fresh.rcond > self.minimum
        ):
            return False
        if fresh.rcond == retained:
            return True
        evaluation = fresh.evaluation
        if evaluation is None:
            return False
        bread = evaluation.bread
        if isinstance(self.bread, bytes):
            return self.bread == hashlib.sha256(bread).digest()
        return bool(np.array_equal(self.bread.view(np.uint64), bread.view(np.uint64)))


@dataclass(frozen=True, eq=False)
class JointRootCandidate:
    """The candidate of one joint root solve and its trace; not a certified solution.

    Attributes
    ----------
    start : Start
        The start of the fit in the solver's coordinates: the caller's (source
        ``"user"``) or the automatic start of the convex initializer fit.
    options, root_options
        The resolved options and root-Newton options with which the solve ran.
    initializer : JointRootInitializer
        The start of the root solve.
    merit_metric : {"gamma", "gram"}
        The fixed merit metric requested; its lower factor where it was formed.
    stages : tuple of JointRootStage
        The stages of the path in the power, in order, the target stage last
        (:func:`~powermean.solve.root_kernel.run_path`); empty where no root stage
        opened; a stage may accept an exact zero-step root.
    target_stage : int or None
        The stage whose retained attempt gives the native reason; ``None`` without
        stages.
    continuation_used : bool
        Whether a continuation stage ran.
    reason : str
        The native reason of the conclusion.
    work : AdmissionWork
        The counted operations of the solve, begun and completed.
    timing : Timing
        The time of the whole solve, the initializer's included.
    path_end : str
        How the path in the power ended
        (:data:`~powermean.solve.root_kernel.PathEnd`); empty where no root stage
        opened.
    """

    start: Start
    options: SolverOptions
    root_options: RootOptions
    initializer: JointRootInitializer
    merit_metric: MeritMetric
    _merit_cholesky: FloatStorage | None
    stages: tuple[JointRootStage, ...]
    target_stage: int | None
    continuation_used: bool
    _point: FloatStorage
    reason: NativeReason
    work: AdmissionWork
    timing: Timing
    path_end: str = ""
    # Present only between the native solve and its checked owned-row handoff.
    _native_system: JointSystem | None = field(default=None, repr=False, compare=False)
    # Only solve_joint_root records these before handoff. A reconstructed candidate
    # has no producer evidence and must reproduce every scalar on fresh evaluation.
    _native_endpoint: JointReplay | None = field(default=None, init=False, repr=False)
    _condition_estimates: Mapping[str | StageSummary, RootConditionEstimate] = field(
        init=False, repr=False, default_factory=lambda: MappingProxyType({})
    )

    @property
    def coefficients(self) -> FloatArray:
        """The candidate point, a fresh read-only view."""
        return self._point.view()

    @property
    def merit_cholesky(self) -> FloatArray | None:
        """The lower factor ``L_M`` of the fixed merit metric, where it was formed."""
        return None if self._merit_cholesky is None else self._merit_cholesky.view()

    @property
    def root_iterations(self) -> int:
        """The accepted root-Newton steps of every stage."""
        return sum(stage.iterations for stage in self.stages)

    @property
    def root_evaluations(self) -> int:
        """The equation evaluations of every stage's attempts."""
        return sum(stage.evaluations for stage in self.stages)

    @property
    def iterations(self) -> int:
        """Every accepted step, the initializer's included, charged to ``max_iter``."""
        return self.initializer.iterations + self.root_iterations

    @property
    def evaluations(self) -> int:
        """Every evaluation, the initializer's included."""
        return self.initializer.evaluations + self.root_evaluations
