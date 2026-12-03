"""The private joint FE fit outside ``tau in [1, 2]``: initializer, root solve, audit.

``design/02_computation.md``, Sections 4 (outside ``[1, 2]`` the existence of a
finite root is not characterized: rank checks only, the solver and the certificate
decide, ``CoverageWarning``), 5.3, 6 and 7; ``DESIGN.md``, Sections 3.4 and 6.3;
decisions D51 and D57; the human approval of 31 October 2026 of the nearest convex
start on the same sample.  The interface layer of
:func:`~powermean.solve.absorbed_root.solve_absorbed_root`, called by the normal joint
FE dispatch (:mod:`powermean.interface.fe_dispatch`) for a power variance outside
``[1, 2]`` at ``omega != 0``.

The sample.  The joint dispatch composed it, as for every joint fit, from its
explicit request: for such a variance the rank-only route
(:func:`~powermean.interface.sample_records._cone`): the closure of steps 5 and 6
and the collinearity analysis, no existence analysis and no deletion for it.  It is
the authoritative sample of the fit and of its initializer alike.

The initializer (:func:`convex_runner`).  The nearest convex member of the family on
that very sample object, by the requested organization and its native convergence
controls. R41 removes certification and its assessment-driven polish retry from the
start; the recorded initializer options therefore have retry=0. Only the selected
root result is certified. Its trigger
(:class:`SameSampleTrigger`) is the coordinator's recorded recomposition call of the
fit's own outcome with the family's TIGHTER controls: the rank-only request of the
target refuses existence controls before any analysis, and that refusal is the
call's recorded failure.  Nothing is recomposed, adopted or dropped; the solver
reads the record as it reads any trigger's, and an alarm leaves the initializer
unconverged, so that no root stage opens.

The coverage (:func:`coverage_warning`).  ``tau < 1``, or ``tau > 2`` with a zero
outcome on the composed sample, emits the existing ``coverage.outside_bbp`` warning
once, before the solve, at the caller's line.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from functools import partial

import numpy as np

from powermean.data.sample_fe_state import FESample
from powermean.errors import CoverageWarning
from powermean.inference.absorbed import AbsorbedScale
from powermean.interface.sample import (
    SampleOutcome,
    admitted_outcome,
    reprepare_recorded,
)
from powermean.interface.sample_records import RecordedTrace, SampleRecorder
from powermean.model.variance import FloatArray, PowerVariance
from powermean.solve import newton_absorbed, newton_profiled
from powermean.solve.absorbed_certificate import CandidateAudit, audit_root_candidate
from powermean.solve.absorbed_certificate_history import index_history, profiled_history
from powermean.solve.absorbed_certificate_scale import FEScaleProvider
from powermean.solve.absorbed_root import (
    _OWNED_TERMINAL_COVARIANCE,
    ConvexFit,
    ConvexRunner,
    solve_absorbed_root,
)
from powermean.solve.cancelled_records import RootOptions
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.newton_absorbed import IndexCandidate
from powermean.solve.newton_profiled import ProfiledCandidate
from powermean.solve.options import SolverOptions, root_initializer_options
from powermean.solve.profiled_trigger import TriggerRequest
from powermean.solve.convergence import Certification


class SameSampleTrigger:
    """The convex initializer's trigger: one recorded recomposition call of the fit.

    The call of the coordinator (:func:`~powermean.interface.sample.
    reprepare_recorded`) from the fit's own outcome with the request's controls,
    recorded.  A refusal that propagates before the call entered the walk is
    recorded on the outcome's own request, as the call's failure; nothing is
    analyzed, recomposed or adopted (module docstring).
    """

    def __init__(self, origin: SampleOutcome) -> None:
        self._origin = origin

    def __call__(self, request: TriggerRequest, /) -> RecordedTrace:
        """The frozen record of the call, a propagated failure included."""
        origin = self._origin
        recorder = SampleRecorder(origin)
        try:
            reprepare_recorded(
                origin,
                support=request.support,
                recession=request.recession,
                recorder=recorder,
            )
        except Exception as error:  # the trace keeps it: the Trigger protocol's record
            try:
                return recorder.failed(error)
            except ValueError:
                recorder.bind(origin, origin.request)
                return recorder.failed(error)
        return recorder.snapshot()


def convex_runner(
    sample: FESample,
    options: SolverOptions,
    absorbed: AbsorbedOptions,
    scale: FEScaleProvider,  # noqa: ARG001 -- retain the private callback signature
    outcome: SampleOutcome,
    *,
    owned: ConvexRunner | None = None,
) -> ConvexRunner:
    """The same-sample convex fit of the requested organization (module docstring).

    The native convex solve on ``sample`` with :class:`SameSampleTrigger` of
    ``outcome``. R41 retains its native convergence and history, without certificate
    assessments or their retry. A profiled initializer keeps its same final profile
    and equation/alarm checks without the result-only cold slope projection (R43).
    """
    if owned is not None:
        return owned
    initializer_options = root_initializer_options(options)

    def run(variance: PowerVariance) -> ConvexFit:
        trigger = SameSampleTrigger(outcome)
        candidate: IndexCandidate | ProfiledCandidate
        if absorbed.absorbed == "index":
            candidate = newton_absorbed.solve(
                sample,
                variance,
                initializer_options,
                absorbed,
                trigger=trigger,
                admit=admitted_outcome,
            )
        else:
            candidate = newton_profiled.solve(
                sample,
                variance,
                initializer_options,
                absorbed,
                trigger=trigger,
                admit=admitted_outcome,
                _final_work_purpose="root_initializer",
                _root_initializer_restart=options.retry == 1,
            )
        history = (
            index_history(candidate)
            if type(candidate) is IndexCandidate
            else profiled_history(candidate, purpose="root_initializer")
        )
        return candidate, history

    return run


_CONVEX_RUNNER = convex_runner
_ROOT_SOLVER = solve_absorbed_root


def coverage_warning(
    sample: FESample,
    variance: PowerVariance,
    *,
    stacklevel: int,
    certification: Certification = "full",
) -> None:
    """The ``CoverageWarning`` of an equation whose finite root BBP leaves open.

    ``tau < 1``, or ``tau > 2`` with a zero outcome on a row of positive weight of the
    composed sample; emitted once, before the solve, ``stacklevel`` frames up.
    """
    active = sample.data.weight_values > 0
    zeros = bool(np.any(sample.problem.response[active] == 0))
    if variance.tau > 2.0 and not zeros:
        return
    rows = "with zero outcomes" if zeros else "without zero outcomes"
    admission = (
        "the certificate decides"
        if certification == "full"
        else "the solver checks its convergence rule"
    )
    case = (
        f"The joint fit with absorbed fixed effects at tau = {variance.tau!r} {rows}, "
        "whose existence of a finite root is not characterized "
        f"(rank checks only; {admission}),"
    )
    warnings.warn(
        CoverageWarning("coverage.outside_bbp", {"case": case}),
        stacklevel=stacklevel,
    )


def root_audit(  # noqa: PLR0913 -- explicit same-sample initializer at this boundary
    sample: FESample,
    variance: PowerVariance,
    options: SolverOptions,
    absorbed: AbsorbedOptions,
    root_options: RootOptions,
    *,
    scale: FEScaleProvider,
    outcome: SampleOutcome,
    start: FloatArray | None,
    owned_convex: ConvexRunner | None = None,
    _terminal_covariance: object = None,
    certification: Certification = "full",
    variance_pilot: ConvexFit | None = None,
) -> CandidateAudit:
    """Solve the joint FE equation outside ``[1, 2]`` and audit its candidate.

    The caller's mapped slopes, or the same-sample convex initializer; the root
    solve; :func:`~powermean.solve.absorbed_certificate.audit_root_candidate`.
    """
    convex = None
    if start is None and variance_pilot is None:
        if owned_convex is not None and convex_runner is _CONVEX_RUNNER:
            convex = convex_runner(
                sample, options, absorbed, scale, outcome, owned=owned_convex
            )
        else:
            convex = convex_runner(sample, options, absorbed, scale, outcome)
    solve = solve_absorbed_root
    if variance_pilot is not None:
        solve = partial(solve, _variance_pilot=variance_pilot)
    if (
        _terminal_covariance is _OWNED_TERMINAL_COVARIANCE
        and start is None
        and owned_convex is not None
        and convex_runner is _CONVEX_RUNNER
        and solve is _ROOT_SOLVER
        and type(scale) is AbsorbedScale
        and scale.request.kind == "robust"
        and scale.preflight is not None
        and scale.preflight.psd is None
    ):
        solve = partial(solve, _terminal_covariance=_OWNED_TERMINAL_COVARIANCE)
    candidate = solve(
        sample,
        variance,
        options,
        root_options,
        absorbed,
        scale=scale,
        convex=convex,
        start=start,
        certification=certification,
    )
    if certification == "convergence":
        from powermean.inference.absorbed_convergence import apply_inference, apply_newton_check
        from powermean.solve.absorbed_certificate_history import root_history
        from powermean.solve.assessment import certificate_controls

        record = candidate.convergence
        if record is not None:
            record = apply_newton_check(record, candidate.options.tol, scale=scale)
            seed = candidate._expected_slope_seed
            if seed is not None:
                candidate = replace(candidate, _expected_slope_seed=None)
            record = apply_inference(record, scale, expected_slope_seed=seed)
        return CandidateAudit(
            root_history(candidate),
            certificate_controls(candidate.options),
            None,
            convergence=record,
        )
    return audit_root_candidate(candidate)
