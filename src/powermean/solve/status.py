"""The status of a solve: the certificate of its candidate beside its native reason.

``design/02_computation.md``, Sections 1 (rule 3) and 7 (the statuses); ``DESIGN.md``,
Section 4.6; decisions D41 and D45.  After the solver returns, :func:`conclude`
certifies the retained candidate afresh (:func:`powermean.solve.certificate.certify`,
with the controls of the solve's options) and composes the status of the solve from
that certificate and the native reason of the retained attempt, which it keeps beside
the certificate.  The certificate assesses the candidate alone and receives no native
detail; the status needs both, and neither stands for the other.

    verified             the certificate passes at the strict level
    verified_secondary   it passes at the secondary level only
    nonfinite            otherwise, the candidate is not finite or its evaluation is
                         not representable (the gate ``evaluation``)
    singular_system      otherwise, the observed curvature is not positive definite or
                         the equilibrated system fails its test of conditioning (the
                         gates ``curvature`` and ``conditioning``)
    iteration_limit      otherwise, the native reason ``iteration_limit`` or
                         ``evaluation_limit``
    line_search_failure  otherwise, the native reason ``line_search_failure``
    solver_error         otherwise: a native stop, or a failed Newton step of the
                         solver (``factorization_failure``, ``non_descent_direction``,
                         ``numerical_breakdown``), at a finite and regular candidate
                         that misses the score, the index or the coefficient gate

How the native reasons are kept apart from the gates:

- A native stop never verifies a root: whatever the native reason, only the
  certificate gives ``verified`` and ``verified_secondary``, and a native stop at a
  candidate that the certificate rejects is ``solver_error``.  The solver's own test
  stopped where the certificate does not certify; S1 named this
  ``premature_native_stop`` or, after its retry, ``precision_stagnation``, which are
  not statuses of the package.
- ``iteration_limit`` and ``line_search_failure`` come from the native reason only,
  never from failed quantities.
- ``evaluation_limit`` is a native reason and not a status: a spent budget of
  evaluations is reported as ``iteration_limit``, the status of a spent budget, as
  SciPy's L-BFGS-B reports both of its budgets with one flag and names them in its
  message; the reason itself stays in :attr:`Conclusion.reason`.
- ``nonfinite`` and ``singular_system`` describe the candidate, and come from its gates
  before the native reason: a design that is still rank deficient after the
  interface's collinearity analysis ends with the status of the certificate
  (D41, rulings 109 and 110).  In the convex systems that the solver of the first
  milestone accepts, ``C`` is positive semidefinite, so a curvature that is not
  positive definite is a singular one.
- ``no_finite_root`` needs an existence certificate (Section 4), which the first
  milestone does not form (D41): it is never assigned here.

A failure of the coefficient gate alone, including missing, negative or nonfinite
standard errors (D49), takes the status of the native reason; the certificate shows
which coefficient failed and why.  No status is added: :data:`STATUSES` are those of
file 02, Section 7, which ``ConvergenceError``, ``ExistenceError`` and
``NumericalWarning`` carry as they are (task M0.3).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Literal, get_args

from powermean.data.retained import OrderSample
from powermean.model.represented_point import represented_system
from powermean.model.variance import FloatArray
from powermean.solve.assessment import (
    Assessment,
    CertificateControls,
    certificate_controls,
)
from powermean.solve.certificate import Certificate, assessment, certify
from powermean.solve.iols.candidate import IolsCandidate
from powermean.solve.joint_root_records import JointRootCandidate
from powermean.solve.newton_convex import solve
from powermean.solve.newton_trace import NativeReason, NewtonCandidate
from powermean.solve.options import SolverOptions
from powermean.solve.original_newton import refine_original
from powermean.solve.reported import ReportedScaleProvider
from powermean.solve.starts import Start
from powermean.systems.joint import JointSystem

# The candidates of a conclusion: the convex Newton solver's, the optional no-FE IOLS
# solver's, and the joint root solve's outside ``tau in [1, 2]``, which concludes
# itself (:mod:`powermean.solve.joint_root`) and is never passed to :func:`conclude`.
AnyNonlinearCandidate = NewtonCandidate | IolsCandidate | JointRootCandidate

Status = Literal[
    "converged",
    "equation_check_failed",
    "verified",
    "verified_secondary",
    "line_search_failure",
    "iteration_limit",
    "singular_system",
    "nonfinite",
    "no_finite_root",
    "solver_error",
]
STATUSES: tuple[Status, ...] = get_args(Status)
# The status of a certificate that fails at a finite and regular candidate, by the
# native reason of the attempt that produced the candidate.
_BY_REASON: dict[NativeReason, Status] = {
    "native_stop": "solver_error",
    "iteration_limit": "iteration_limit",
    "evaluation_limit": "iteration_limit",
    "line_search_failure": "line_search_failure",
    "factorization_failure": "solver_error",
    "non_descent_direction": "solver_error",
    "numerical_breakdown": "solver_error",
}
NATIVE_STATUS: Mapping[NativeReason, Status] = MappingProxyType(_BY_REASON)


def compose_status(certificate: Certificate, reason: NativeReason) -> Status:
    """The status of a candidate's certificate and its attempt's native reason.

    The table of the module: the level of the certificate, then the gates that
    describe the candidate, then the native reason.
    """
    if certificate.level == "strict":
        return "verified"
    if certificate.level == "secondary":
        return "verified_secondary"
    if "evaluation" in certificate.strict:
        return "nonfinite"
    if "curvature" in certificate.strict or "conditioning" in certificate.strict:
        return "singular_system"
    return NATIVE_STATUS[reason]


@dataclass(frozen=True, eq=False)
class Conclusion:
    """The status of a solve, with the candidate, certificate and reason it rests on.

    ``candidate`` is the solver's record, ``certificate`` that of its retained
    coefficients, ``reason`` the native reason of the retained attempt and ``status``
    one of :data:`STATUSES`.
    """

    candidate: AnyNonlinearCandidate
    certificate: Certificate
    reason: NativeReason
    status: Status


def conclude(
    system: JointSystem,
    candidate: NewtonCandidate | IolsCandidate,
    *,
    reported: ReportedScaleProvider | None,
    frequency: bool,
) -> Conclusion:
    """Certify the retained candidate of a solve afresh and compose its status.

    Parameters
    ----------
    system : JointSystem
        The system that was solved.
    candidate : NewtonCandidate or IolsCandidate
        The solver's candidate and trace; its options give the controls.
    reported : ReportedScaleProvider or None
        The reported scale and the standard errors at the candidate.
    frequency : bool
        Whether the weights of the system are frequency weights.

    Returns
    -------
    Conclusion
        The certificate, the native reason and the status.
    """
    controls = certificate_controls(candidate.options)
    certificate = certify(
        system,
        candidate.coefficients,
        controls,
        reported=reported,
        frequency=frequency,
    )
    return _conclusion(candidate, certificate)


def _conclusion(
    candidate: NewtonCandidate | IolsCandidate, certificate: Certificate
) -> Conclusion:
    """Combine the certificate with the retained attempt's native reason."""
    reason = (
        candidate.reason
        if isinstance(candidate, IolsCandidate)
        else candidate.attempts[candidate.retained].reason
    )
    status = compose_status(certificate, reason)
    return Conclusion(candidate, certificate, reason, status)


def solve_convex_conclusion(
    system: JointSystem,
    sample: OrderSample,
    start: Start,
    options: SolverOptions,
    *,
    reported: ReportedScaleProvider | None,
    frequency: bool,
    _warm_opening: bool = False,
) -> Conclusion:
    """Use the retry assessment's certificate if it certifies the retained point."""
    accepted: Certificate | None = None

    def assess(
        equation: JointSystem,
        gamma: FloatArray,
        controls: CertificateControls,
        /,
    ) -> Assessment:
        nonlocal accepted
        certificate = certify(
            equation, gamma, controls, reported=reported, frequency=frequency
        )
        result = assessment(certificate)
        # The retry comparison passes the original start vector itself. Its
        # row arrays must not stay live while the second attempt runs.
        if result.accepted and equation is system and gamma is not start.coefficients:
            accepted = certificate
        return result

    refine = partial(
        refine_original, system, sample, options=options,
        reported=reported, frequency=frequency,
    )
    candidate = solve(
        system, start, options, assess=assess, _refine_original=refine,
        _warm_opening=_warm_opening,
    )
    precise = candidate.state.represented_point
    if (
        precise is None
        and accepted is not None
        and accepted.gamma.tobytes() == candidate.coefficients.tobytes()
        and accepted.controls == certificate_controls(candidate.options)
    ):
        return _conclusion(candidate, accepted)
    # Release the provisional rows before independently evaluating the
    # retained point. Rounded coefficients cannot name a compensated point.
    accepted = None
    return conclude(
        represented_system(system, sample, precise), candidate,
        reported=reported, frequency=frequency,
    )
