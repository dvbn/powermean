"""Refine failed continuation intervals from their last certified parameter."""

from __future__ import annotations

import math

from powermean.model.variance import CancelledFamily, NB2Variance, PowerVariance
from powermean.solve.cancelled_records import iter_continuation_variances

# R27 caps extra bisections at two. Retain the existing path-wide count: this
# also bounds consecutive halvings, without resetting after an accepted midpoint.
# There is no public option for a deeper default search.
MAX_REFINEMENTS = 2
MAX_REFINED_STAGES = 48


class ContinuationPath:
    """The power schedule, or its NB2 parameter counterpart, with failure bisection.

    A direct target attempt has already failed. Successful scheduled stages retain
    their exact parameters and order. A failed stage is retried after a certified
    midpoint; an unsuccessful midpoint is itself bisected. No failed point becomes
    an origin. The caller limits actual stages with the shared solve allowances.
    """

    def __init__(
        self,
        target: CancelledFamily,
        step: float,
        max_stages: int,
        *,
        origin: float | NB2Variance,
        refine: bool = True,
        direct_failed: bool = True,
        max_refinements: int | None = None,
        per_step: bool = False,
    ) -> None:
        """Open from a certified tau, or an NB2 origin in kappa coordinates.

        ``direct_failed`` (the default, the fallback order) says that a direct
        attempt at the target has already failed.  Without it (the path as the outer
        algorithm, :func:`~powermean.solve.root_kernel.run_path`) a target within
        one step of the origin is the path's first and only scheduled stage.
        ``max_refinements`` bounds the halvings (:data:`MAX_REFINEMENTS`, read at
        each opening, where not given); with ``per_step`` the bound holds
        for each failed scheduled step (the count restarts once a scheduled stage is
        accepted) instead of the whole path.
        """
        self._factory = type(target)
        parameter = self._parameter(target)
        previous = origin.kappa if isinstance(origin, NB2Variance) else origin
        self._schedule = (
            self._factory(item.tau)
            for item in iter_continuation_variances(
                PowerVariance(parameter), step, max_stages, origin=previous
            )
        )
        self._previous = previous
        self._allow_refinement = refine
        self._max_refinements = (
            MAX_REFINEMENTS if max_refinements is None else max_refinements
        )
        self._per_step = per_step
        self._midpoints: set[float] = set()
        self._refinements = 0
        self._pending: list[CancelledFamily] = []
        self.refined = False
        first = next(self._schedule, None)
        if first is not None:
            self._pending.append(first)
        elif not direct_failed:
            if max_stages > 0:
                self._pending.append(target)
        elif (
            refine
            and max_stages > 0
            and math.isfinite(step)
            and step > 0.0
            and math.isfinite(previous)
            and parameter != previous
        ):
            # No nominal intermediate lies inside the interval. The failed direct
            # target is already recorded, so begin with its midpoint.
            self.rejected(target)

    @staticmethod
    def _parameter(variance: CancelledFamily) -> float:
        return variance.tau if isinstance(variance, PowerVariance) else variance.kappa

    def next_variance(self) -> CancelledFamily | None:
        """Take a pending refinement before the next original scheduled stage."""
        if self._pending:
            return self._pending.pop()
        return next(self._schedule, None)

    def accepted(self, variance: CancelledFamily) -> None:
        """Move the parameter origin only after independent certification."""
        self._previous = self._parameter(variance)
        if self._per_step and self._previous not in self._midpoints:
            self._refinements = 0

    def rejected(self, variance: CancelledFamily) -> bool:
        """Queue a midpoint and the rejected endpoint, or report no subdivision."""
        if not self._allow_refinement or self._refinements >= self._max_refinements:
            return False
        parameter = self._parameter(variance)
        middle = self._previous / 2.0 + parameter / 2.0
        if not math.isfinite(middle) or middle in (self._previous, parameter):
            return False
        self.refined = True
        self._refinements += 1
        self._midpoints.add(middle)
        self._pending.extend((variance, self._factory(middle)))
        return True
