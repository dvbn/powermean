"""The fixed cancelled root merit, with an absorbed inverse on positive Gamma rows."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
from scipy.linalg import cho_solve

from powermean.fe._cancel_storage import FloatStorage, finite_product
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancel import to_sorted
from powermean.model.variance import FloatArray, PowerVariance
from powermean.solve.cancelled_certificate import build_merit_cholesky, whitened_score
from powermean.solve.cancelled_gamma import (
    INVERSE_ERRORS,
    GammaInverse,
    inverse_available,
)
from powermean.solve.cancelled_gamma_support import GammaSupport
from powermean.solve.cancelled_records import MeritMetric, RootInitializerRecord
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.quantities import euclidean_norm
from powermean.solve.root_kernel import Whitened
from powermean.systems.admitted import CapturedFit
from powermean.systems.identified import IdentifiedState


class _GammaAbsorption:
    """Row embedding of the fixed merit on strictly positive Gamma curvature."""

    def __init__(
        self, gamma: IdentifiedState, max_sweeps: int, support: GammaSupport
    ) -> None:
        self.gamma = gamma
        rows = gamma.full_state
        weight = rows.pi * rows.group_t[rows.design.structure.sorted_codes]
        self.inverse = GammaInverse(
            gamma.design, rows.k, max_sweeps, weight=weight, support=support
        )
        self.sqrt = np.sqrt(rows.k)

    @classmethod
    def bind(
        cls,
        capture: CapturedFit,
        start: FloatArray,
        controls: AbsorbedOptions,
        support: GammaSupport,
    ) -> _GammaAbsorption | None:
        geometry = capture.admission.geometry
        layout = geometry.design.structure
        if not inverse_available(geometry, controls) or not support.proven:
            return None
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                weights = capture.obs_weights
                if weights is not None:
                    ordered = to_sorted(layout, weights)
                    if not np.array_equal(
                        ordered, ordered[layout.starts][layout.sorted_codes]
                    ):
                        return None
                gamma = capture.equations(start, variance=PowerVariance(2.0))
                return cls(gamma, controls.absorb_max_sweeps, support)
        except INVERSE_ERRORS:
            return None

    def embedding(self, change: FloatArray) -> Whitened:
        """An isometric representation of the same merit as triangular whitening."""
        with np.errstate(over="raise", invalid="raise"):
            embedded = finite_product(self.sqrt * self.inverse.index(change))
            norm = euclidean_norm(embedded)
            phi = 0.5 * norm * norm
        if not np.isfinite(phi):
            raise FloatingPointError("merit value overflowed double precision")
        return embedded, norm, phi

    def offer(self, score: FloatArray) -> Whitened | None:
        change = self.inverse.solve(score, self.gamma.jac_vec)
        if change is None:
            return None
        try:
            return self.embedding(change)
        except INVERSE_ERRORS:
            return None


class FixedMerit:
    """One immutable metric for all attempts and continuation stages of a fit."""

    def __init__(
        self,
        make_lower: Callable[[], FloatArray],
        absorbed: _GammaAbsorption | None,
        work: WorkLog,
    ) -> None:
        self._make_lower: Callable[[], FloatArray] | None = make_lower
        self._lower: FloatStorage | None = None
        self._absorbed = absorbed
        self._work = work

    @classmethod
    def bind(
        cls,
        capture: CapturedFit,
        initializer: RootInitializerRecord,
        initializer_lower: FloatArray | None,
        *,
        kind: MeritMetric,
        controls: AbsorbedOptions,
        work: WorkLog,
        support: GammaSupport | None,
    ) -> FixedMerit:
        """Bind the existing metric at the initializer's exact point."""
        absorbed = (
            work.run(
                "merit_absorbed_setup",
                lambda: _GammaAbsorption.bind(
                    capture, initializer.point, controls, support
                ),
            )
            if kind == "gamma" and initializer_lower is None and support is not None
            else None
        )
        bound = cls(
            partial(
                build_merit_cholesky,
                capture,
                initializer.point,
                kind,
                work,
                initializer.certificate,
                lower=initializer_lower,
            ),
            absorbed,
            work,
        )
        if absorbed is None:
            bound.lower()
        return bound

    def lower(self) -> FloatArray:
        """Materialize the original Cholesky lazily on a declined absorbed action."""
        if self._lower is None:
            assert self._make_lower is not None
            self._lower = FloatStorage.store(self._make_lower())
            self._make_lower = None
        return self._lower.view()

    def whiten(self, score: FloatArray) -> Whitened:
        """Return a whitened score and its fixed quadratic merit."""
        absorbed = self._absorbed
        if absorbed is None:
            return whitened_score(score, self.lower(), self._work)
        offered = self._work.run("merit_absorbed_solve", lambda: absorbed.offer(score))
        if offered is not None:
            return offered
        # Keep the same row representation so the line search can compare this
        # value directly with a preceding absorbed value.
        change = self._work.run(
            "merit_absorbed_fallback",
            lambda: cho_solve((self.lower().T, False), score, check_finite=False),
        )
        return absorbed.embedding(change)
