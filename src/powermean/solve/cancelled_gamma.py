"""Matrix-free inverse of the positive Gamma curvature in the mixed chart."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg, gmres

from powermean.fe.cancel import segment_sum
from powermean.fe.geometry_design import NumericalGeometry
from powermean.model.variance import FloatArray
from powermean.solve.cancelled_gamma_support import GammaSupport
from powermean.solve.m1_options import AbsorbedOptions

INVERSE_ERRORS = (FloatingPointError, MemoryError, ValueError, np.linalg.LinAlgError)
_CG_TOLERANCE = 1e-12
_ORIGINAL_TOLERANCE = 1e-10
_CG_LIMIT = 150
GMRES_RESTART = 24


def inverse_available(geometry: NumericalGeometry, controls: AbsorbedOptions) -> bool:
    """The checked inverse needs exact retained coordinates and symmetric sweeps."""
    return bool(
        geometry.design.structure.block_sizes
        and geometry.selected_columns is not None
        and controls.absorb_acceleration
        and controls.absorb_max_sweeps >= 2
    )


def bounded_gmres(
    operator: LinearOperator,
    rhs: FloatArray,
    preconditioner: LinearOperator,
    *,
    rtol: float,
    limit: int,
    initial: FloatArray | None = None,
) -> tuple[FloatArray, int, int]:
    """Use a fixed restart size and count the limit in inner Krylov steps."""
    iterations = 0

    def counted(_: object) -> None:
        nonlocal iterations
        iterations += 1

    change, status = gmres(
        operator,
        rhs,
        x0=initial,
        M=preconditioner,
        rtol=rtol,
        maxiter=limit,
        restart=GMRES_RESTART,
        callback=counted,
        callback_type="legacy",
    )
    return change, status, iterations


class GammaInverse:
    """Inverse of B' diag(t) B with a symmetric weighted demeaning preconditioner.

    The sweep sees the actual grouped RHS and a zero RHS for cancelled effects.
    It works on the augmented additive design and factors only the slope block.
    """

    def __init__(
        self,
        geometry: NumericalGeometry,
        diagonal: FloatArray,
        max_sweeps: int,
        *,
        weight: FloatArray | None = None,
        support: GammaSupport | None = None,
    ) -> None:
        self.geometry = geometry
        self.design = geometry.design
        layout = self.design.structure
        self.codes = (layout.sorted_codes, *layout.retained_sorted_codes)
        self.sizes = (layout.n_groups, *layout.block_sizes)
        self.retained_slots = tuple(
            slice(start, start + size)
            for start, size in zip(
                self.design.block_starts, layout.block_sizes, strict=True
            )
        )
        self.diagonal = diagonal
        if not np.isfinite(diagonal).all() or (diagonal < 0.0).any():
            raise FloatingPointError("the Gamma weights are invalid")
        if (diagonal == 0.0).any() and (
            support is None or not support.matches(diagonal)
        ):
            raise FloatingPointError("positive Gamma curvature lacks a rank witness")
        self.weight = (
            (segment_sum(layout, diagonal) / layout.counts)[self.codes[0]]
            if weight is None
            else weight
        )
        if not np.isfinite(self.weight).all() or (self.weight <= 0.0).any():
            raise FloatingPointError("the Gamma preconditioner weights are invalid")
        self.masses = tuple(
            np.bincount(code, weights=self.weight, minlength=size)
            for code, size in zip(self.codes, self.sizes, strict=True)
        )
        if any(not np.isfinite(a).all() or (a <= 0.0).any() for a in self.masses):
            raise FloatingPointError(
                "the Gamma preconditioner group weights are invalid"
            )
        self.order = (*range(len(self.codes)), *range(len(self.codes) - 2, -1, -1))
        self.kept = self.geometry.kept_slope_indices
        centered = self.design.centered_slopes
        self.x = (
            centered
            if np.array_equal(self.kept, np.arange(centered.shape[1]))
            else centered[:, self.kept]
        )
        self.slope_factor = (
            cho_factor(self.x.T @ (self.weight[:, None] * self.x))
            if self.kept.size
            else None
        )
        self.limit = min(_CG_LIMIT, max_sweeps // 2)
    def index(self, change: FloatArray) -> FloatArray:
        """Map an admitted direction to its sorted row index."""
        return self.design.matvec_sorted(self.geometry.expand(change))

    def _apply(self, change: FloatArray) -> FloatArray:
        normal = self.design.rmatvec_sorted(self.diagonal * self.index(change))
        return self.geometry.expand_transpose(normal)

    def sweep(self, rhs: FloatArray) -> FloatArray:
        """Apply one symmetric block sweep to P' rhs, returning P times the update."""
        full = self.geometry.reduce_transpose(rhs)
        change = np.zeros_like(full)
        slope_factor = self.slope_factor
        if slope_factor is None:
            fitted = np.zeros(self.design.structure.n_rows)
        else:
            slope_rhs = full[self.kept]
            first = cho_solve(slope_factor, slope_rhs, check_finite=False)
            fitted = self.x @ first

        for block in self.order:
            code = self.codes[block]
            total = np.bincount(
                code, weights=self.weight * fitted, minlength=self.sizes[block]
            )
            if block == 0:
                update = -total / self.masses[block]
            else:
                slot = self.retained_slots[block - 1]
                update = (full[slot] - total) / self.masses[block]
                change[slot] += update
            fitted += update[code]

        if slope_factor is not None:
            last = cho_solve(
                slope_factor,
                slope_rhs - self.x.T @ (self.weight * fitted),
                check_finite=False,
            )
            change[self.kept] = first + last
        return self.geometry.reduce(change)

    def solve(
        self,
        score: FloatArray,
        original: Callable[[FloatArray], FloatArray],
        *,
        action: Literal["gram", "symmetric", "general"] = "gram",
        trial_action: Callable[[FloatArray], FloatArray] | None = None,
    ) -> FloatArray | None:
        """Offer the inverse after checking the original action in its own units."""
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                scale = float(np.max(np.abs(score), initial=0.0))
                if scale == 0.0:
                    return np.zeros_like(score)
                rhs = score / scale
                shape = (score.size, score.size)
                matvec = self._apply if action == "gram" else trial_action or original
                operator = LinearOperator(shape, matvec=matvec, dtype=np.float64)
                preconditioner = LinearOperator(
                    shape, matvec=self.sweep, dtype=np.float64
                )
                if action == "general":
                    change, status, _ = bounded_gmres(
                        operator,
                        rhs,
                        preconditioner,
                        rtol=_CG_TOLERANCE,
                        limit=self.limit,
                    )
                else:
                    change, status = cg(
                        operator,
                        rhs,
                        M=preconditioner,
                        rtol=_CG_TOLERANCE,
                        maxiter=self.limit,
                    )
                if status != 0:
                    return None
                residual = original(change) - rhs
                if not np.max(np.abs(residual)) <= _ORIGINAL_TOLERANCE:
                    return None
                return change * scale
        except INVERSE_ERRORS:
            return None


def matching_inverse(
    inverse: GammaInverse | None,
    geometry: NumericalGeometry,
    diagonal: FloatArray,
    max_sweeps: int,
    *,
    weight: FloatArray | None = None,
) -> GammaInverse | None:
    """Reuse one point's preconditioner only for its exact metric and allowance."""
    if inverse is None or inverse.geometry is not geometry:
        return None
    actual_weight = (
        (segment_sum(geometry.design.structure, diagonal)
         / geometry.design.structure.counts)[geometry.design.structure.sorted_codes]
        if weight is None else weight
    )
    if (
        inverse.limit == min(_CG_LIMIT, max_sweeps // 2)
        and np.array_equal(inverse.diagonal.view(np.uint64), diagonal.view(np.uint64))
        and np.array_equal(inverse.weight.view(np.uint64), actual_weight.view(np.uint64))
    ):
        return inverse
    return None
