"""Bounded conditional FE projection with one large categorical block eliminated."""

from __future__ import annotations

import numpy as np
from scipy import linalg, sparse

from powermean.fe.absorb_direct import _factored_occupied, _grounded_action
from powermean.fe.absorb_numeric import checked_product

_CONDITIONAL_RCOND = 1e-10


class SparseScoreProjection:
    """One PM-023 factor with the current metric's minimum-mass gauge."""

    def __init__(self, system, mass):
        self.system = system
        labels = system.labels
        count = system.sizes[0].size
        component_scale = np.zeros(count)
        for block, totals in zip(labels, mass, strict=True):
            np.maximum.at(component_scale, block, totals)
        scaled = tuple(m / component_scale[g] for m, g in zip(mass, labels, strict=True))
        total = sum(np.bincount(g, m, minlength=count)
                    for g, m in zip(labels, scaled, strict=True))
        self.share = tuple(m / total[g] for m, g in zip(scaled, labels, strict=True))

    @classmethod
    def prepare(cls, geometry, mass, weight, *, request_limit=None):
        cell_mass = np.bincount(geometry.row_cells, weight)
        if not np.all(np.isfinite(cell_mass) & (cell_mass > 0)):
            return None
        system = _factored_occupied(
            len(mass[0]), np.concatenate(mass),
            (geometry.left, geometry.right, cell_mass), sparse, labels=geometry.labels,
            request_limit=request_limit,
        )
        return None if system is None else cls(system, mass)

    def coordinates(self, values, groups, weight):
        weighted = checked_product(weight, values, "weighted FE score RHS")
        return self.correction([np.bincount(group, weighted) for group in groups])

    def correction(self, margins):
        delta = _grounded_action(self.system, np.concatenate(margins)[:, None])[:, 0]
        self.to_gauge(delta)
        return delta

    def to_gauge(self, coordinates):
        """Move fresh coordinates to this metric's gauge without changing their lift."""
        left_labels, right_labels = self.system.labels
        left = coordinates[:left_labels.size]
        right = coordinates[left_labels.size:]
        count = self.system.sizes[0].size
        shift = (
            np.bincount(right_labels, self.share[1] * right, minlength=count)
            - np.bincount(left_labels, self.share[0] * left, minlength=count)
        )
        left += shift[left_labels]
        right -= shift[right_labels]


def factor_two_way(cross, left_mass, right_mass, free, *, check_condition=False):
    """Eliminate the left block and factor the grounded right block."""
    normalized = cross / left_mass[:, None]
    reduced = (np.diag(right_mass) - cross.T @ normalized)[np.ix_(free, free)]
    if not reduced.size:
        return normalized, None
    # Measure small grounded pivots against the uncancelled right-block mass too.
    norm = max(linalg.norm(reduced, 1), right_mass[free].max()) if check_condition else None
    factor = linalg.cho_factor(reduced)
    if norm is not None:
        rcond, info = linalg.lapack.dpocon(factor[0], norm, uplo="U")
        if info or not np.isfinite(rcond) or rcond < _CONDITIONAL_RCOND:
            raise linalg.LinAlgError("poorly conditioned component Schur factor")
    return normalized, factor


class DisconnectedProjection:
    """Independent small factors on one shared occupied-cell layout."""

    def __init__(self, geometry, mass, weight):
        cell_mass = np.bincount(geometry.row_cells, weight)
        blocks = []
        for block in geometry.blocks:
            left_mass, right_mass = mass[0][block.left], mass[1][block.right]
            cross = np.bincount(
                block.packed, cell_mass[block.occupied],
                minlength=len(left_mass) * len(right_mass),
            ).reshape(len(left_mass), len(right_mass))
            free = np.arange(1, len(right_mass))
            normalized, factor = factor_two_way(
                cross, left_mass, right_mass, free, check_condition=True
            )
            scale = max(left_mass.max(), right_mass.max())
            left_share, right_share = left_mass / scale, right_mass / scale
            total = left_share.sum() + right_share.sum()
            left_share /= total
            right_share /= total
            blocks.append((block, normalized, factor, left_mass, left_share, right_share))
        self.blocks = tuple(blocks)

    @staticmethod
    def _shift(left, right, left_share, right_share):
        return right_share @ right - left_share @ left

    def to_gauge(self, coordinates, n_left):
        """Shift a fresh level vector to this metric's minimum-mass gauge."""
        for block, _, _, _, left_share, right_share in self.blocks:
            right = n_left + block.right
            shift = self._shift(coordinates[block.left], coordinates[right], left_share, right_share)
            coordinates[block.left] += shift
            coordinates[right] -= shift

    def coordinates(self, left_margin, right_margin):
        result = np.empty(len(left_margin) + len(right_margin))
        left = result[:len(left_margin)]
        right = result[len(left_margin):]
        for block, cross, factor, left_mass, left_share, right_share in self.blocks:
            u = left_margin[block.left]
            b = np.zeros(len(block.right))
            if factor is not None:
                rhs = right_margin[block.right] - cross.T @ u
                b[1:] = linalg.cho_solve(factor, rhs[1:])
            a = u / left_mass - cross @ b
            shift = self._shift(a, b, left_share, right_share)
            left[block.left] = a + shift
            right[block.right] = b - shift
        return result


class ConditionalProjection:
    """Store only group cross-products and a small grounded Schur factor."""

    def __init__(
        self, *, primary, others, coupling, factor, free, bounds, scales, shares
    ):
        self.primary = primary
        self.others = others
        self.coupling = coupling
        self.transpose = coupling.T
        self.factor = factor
        self.free = free
        self.bounds = bounds
        self.scales = scales
        self.shares = shares

    @classmethod
    def prepare(cls, groups, mass, weight, *, fallbacks):
        """Offer this geometry only when its memory bound and factor are suitable."""
        sizes = [len(m) for m in mass]
        primary = int(np.argmax(sizes))
        others = [j for j in range(len(groups)) if j != primary]
        count = sum(sizes[j] for j in others)
        if count > 1536 or len(groups) > 6 or len(weight) < 10_000:
            fallbacks.append(
                "conditional factor outside existing size bounds; using grouped LSMR"
            )
            return None
        scales = [1 / np.sqrt(m) for m in mass]
        bounds = np.cumsum([0, *(sizes[j] for j in others)])

        def cross(i, j):
            joint = sparse.csr_matrix(
                (weight, (groups[i], groups[j])), shape=(sizes[i], sizes[j])
            )
            return joint.multiply(scales[i][:, None]).multiply(scales[j]).tocsr()

        coupling = sparse.hstack([cross(primary, j) for j in others], format="csr")
        # Bound multiplication work using occupied neighbours of each primary level.
        degrees = np.diff(coupling.indptr).astype(np.int64)
        if degrees @ degrees > 110_000_000:
            fallbacks.append("conditional factor assembly over budget; using grouped LSMR")
            return None
        schur = (coupling.T @ coupling).toarray()
        np.negative(schur, out=schur)
        schur.flat[:: count + 1] += 1
        free = np.ones(count, dtype=bool)
        for slot, j in enumerate(others):
            row = slice(bounds[slot], bounds[slot + 1])
            free[bounds[slot] + np.argmax(mass[j])] = False
            for k in range(slot):
                col = slice(bounds[k], bounds[k + 1])
                block = cross(j, others[k]).toarray()
                schur[row, col] += block
                schur[col, row] += block.T
        # Ground one arbitrary constant per other block. Additional dependencies
        # or poor conditioning decline this acceleration before the first RHS.
        grounded = np.asfortranarray(schur[np.ix_(free, free)])
        del schur
        if not grounded.size:
            fallbacks.append("empty conditional factor; using grouped LSMR")
            return None
        try:
            norm = linalg.norm(grounded, 1)
            factor = linalg.cho_factor(
                grounded, lower=True, overwrite_a=True, check_finite=False
            )
        except (FloatingPointError, linalg.LinAlgError, ValueError):
            fallbacks.append("conditional factor failed; using grouped LSMR")
            return None
        rcond, info = linalg.lapack.dpocon(factor[0], norm, uplo="L")
        if info or not np.isfinite(rcond) or rcond < _CONDITIONAL_RCOND:
            fallbacks.append("conditional factor poorly conditioned; using grouped LSMR")
            return None
        return cls(
            primary=primary,
            others=others,
            coupling=coupling,
            factor=factor,
            free=free,
            bounds=bounds,
            scales=scales,
            shares=tuple(m / m.sum() for m in mass),
        )

    def coordinates(self, groups, weighted, *, rank_gauge=False):
        """Solve all identified level equations for this weighted response."""
        margins = [
            np.bincount(g, weighted) * scale
            for g, scale in zip(groups, self.scales, strict=True)
        ]
        first = margins[self.primary]
        rhs = (
            np.concatenate([margins[j] for j in self.others]) - self.transpose @ first
        )
        rest = np.zeros_like(rhs)
        rest[self.free] = linalg.cho_solve(
            self.factor, rhs[self.free], check_finite=False
        )
        margins[self.primary] = (first - self.coupling @ rest) * self.scales[
            self.primary
        ]
        for slot, j in enumerate(self.others):
            margins[j] = (
                rest[self.bounds[slot] : self.bounds[slot + 1]] * self.scales[j]
            )
        means = np.array([a @ v for a, v in zip(self.shares, margins, strict=True)])
        if rank_gauge:
            # The first block in formula order owns the intercept of the cold walk.
            margins[0] += means[1:].sum()
            for v, mean in zip(margins[1:], means[1:], strict=True):
                v -= mean
        else:
            target = means.mean()
            for v, mean in zip(margins, means, strict=True):
                v[:] += target - mean
        return np.concatenate(margins)
