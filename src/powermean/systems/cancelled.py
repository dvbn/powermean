"""Fresh cancelled/mixed group moments and nonsymmetric Jacobian actions.

File 01 Section 5.2 (D12), ``eq:fe-growing-cancel-score``; file 03 Sections 3.1--3.4.
For already transformed z and centered transformed offset c, q=B theta+c, with
B=M_C[X,F_R] and ordinary unweighted M_C:

    w=a m²/V, t=a mz/V, pi=w/W_g, rho=t-pi T_g, S=B' rho,
    k=(e-1)t+(2-e)(T_g/W_g)w, H=-dS/dtheta'.

H v=B'[k Bv-pi sum_g(k Bv)]; H' v=B'[k(Bv-sum_g(pi Bv))].
These actions are distinct. Future inference must solve with the true transpose,
not a working-regression curvature. This module evaluates raw D12 moments; it
defines no convex criterion or frequency-weight/zero-weight statistical policy.
``assembled_jacobian`` forms the same H in supplied coordinates from the rows.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from powermean.fe._cancel_storage import (
    BuilderRecord,
    FloatStorage,
    IndexArray,
    IndexStorage,
    finite_product,
    finite_vector,
)
from powermean.fe.cancel import (
    PAIR_TILE_SIZE,
    CancelStructure,
    center_sorted,
    pair_position_tiles,
    pair_positions,
    segment_sum,
    to_original,
    to_sorted,
)
from powermean.fe.retained import CenteredDesign
from powermean.model.variance import FloatArray, PowerVariance, Variance
from powermean.systems._cancel_rows import group_residuals, row_components

BoolArray = NDArray[np.bool_]

# ``assembled_jacobian`` is taken only while its bound on every intermediate value
# of the assembly and of the column products is at most this, so neither overflows.
ASSEMBLY_MAGNITUDE = 1e300


class CsrArray(Protocol):
    """Typed view of the CSR array from :meth:`CancelledState.group_scores_sparse`."""

    @property
    def shape(self) -> tuple[int, int]:
        """Matrix dimensions."""
        ...

    @property
    def nnz(self) -> int:
        """Number of stored entries."""
        ...

    @property
    def data(self) -> FloatArray:
        """Stored values."""
        ...

    @property
    def indices(self) -> NDArray[np.int32] | NDArray[np.int64]:
        """Column indices of stored entries."""
        ...

    @property
    def indptr(self) -> NDArray[np.int32] | NDArray[np.int64]:
        """Row pointers of stored entries."""
        ...

    def toarray(self) -> FloatArray:
        """Dense array copy."""
        ...

    def __getitem__(self, key: tuple[slice, IndexArray], /) -> CsrArray:
        """Slice columns of the CSR matrix."""
        ...

    def __matmul__(self, other: FloatArray, /) -> FloatArray:
        """Dense matrix or vector product."""
        ...


class CooArray(Protocol):
    """Typed view of a SciPy COO array before CSR conversion."""

    def tocsr(self) -> CsrArray:
        """Convert to CSR format."""
        ...


class Sparse(Protocol):
    """The object of ``scipy.sparse`` used here."""

    def coo_array(
        self,
        arg1: tuple[FloatArray, tuple[ArrayLike, ArrayLike]],
        /,
        *,
        shape: tuple[int, int],
    ) -> CooArray:
        """A COO array of ``(data, (rows, cols))``."""
        ...


sparse = cast("Sparse", importlib.import_module("scipy.sparse"))


class CancelledRows(NamedTuple):
    """Detached q, w, t, pi, rho and k in input positional row order.

    No mean is exponentiated just for reporting: a finite q may have an
    unrepresentable exp(q) even when all requested moment terms are finite.
    """

    q: FloatArray
    w: FloatArray
    t: FloatArray
    pi: FloatArray
    rho: FloatArray
    k: FloatArray


class CancelledAccounting(NamedTuple):
    """Detached group flags in code order; no row or group is deleted."""

    n_rows: int
    n_groups: int
    singleton_groups: BoolArray
    all_zero_groups: BoolArray
    n_singleton_groups: int
    n_all_zero_groups: int
    n_rows_in_singleton_groups: int
    n_rows_in_all_zero_groups: int


@dataclass(frozen=True, eq=False, init=False)
class CancelledState(BuilderRecord):
    """An owned current-point evaluation, built by :func:`cancelled_equations`.

    Row-array properties are in sorted order and have detached view metadata.
    ``rows`` restores input positional order. No input point, weights or variance
    object is retained for later evaluation, and no cross-call cache is used.
    """

    __slots__ = (
        "_group_t",
        "_group_w",
        "_k",
        "_pi",
        "_positive_counts",
        "_q",
        "_rho",
        "_score",
        "_t",
        "_theta",
        "_w",
        "design",
    )

    design: CenteredDesign
    _theta: FloatStorage
    _q: FloatStorage
    _w: FloatStorage
    _t: FloatStorage
    _pi: FloatStorage
    _rho: FloatStorage
    _k: FloatStorage
    _group_w: FloatStorage
    _group_t: FloatStorage
    _positive_counts: IndexStorage
    _score: FloatStorage

    @property
    def theta(self) -> FloatArray:
        """Owned coefficients in full-column order."""
        return self._theta.view()

    @property
    def q(self) -> FloatArray:
        """Sorted transformed index."""
        return self._q.view()

    @property
    def w(self) -> FloatArray:
        """Sorted D12 information weights."""
        return self._w.view()

    @property
    def t(self) -> FloatArray:
        """Sorted D12 weighted relative outcomes, exactly zero where z is zero."""
        return self._t.view()

    @property
    def pi(self) -> FloatArray:
        """Sorted within-group w shares."""
        return self._pi.view()

    @property
    def rho(self) -> FloatArray:
        """Sorted cancelled residuals."""
        return self._rho.view()

    @property
    def k(self) -> FloatArray:
        """Sorted exact negative-Jacobian row weights."""
        return self._k.view()

    @property
    def group_w(self) -> FloatArray:
        """W_g in cancelled code order."""
        return self._group_w.view()

    @property
    def group_t(self) -> FloatArray:
        """T_g in cancelled code order."""
        return self._group_t.view()

    @property
    def positive_counts(self) -> IndexArray:
        """Number of positive transformed outcomes in each group."""
        return self._positive_counts.view()

    @property
    def score(self) -> FloatArray:
        """Unnormalized S=sum_g psi_g, in full-column coordinates."""
        return self._score.view()

    def _image(self, values: ArrayLike) -> FloatArray:
        """Checked Bv in segment order."""
        return self.design.matvec_sorted(values)

    def jac_vec(self, values: ArrayLike) -> FloatArray:
        """H v, where H=-dS/dtheta', including the group outer-product term."""
        structure = self.design.structure
        with np.errstate(over="raise", invalid="raise"):
            ku = self.k * self._image(values)
            sums = segment_sum(structure, ku)
            return self.design.rmatvec_sorted(
                ku - self.pi * sums[structure.sorted_codes]
            )

    def jac_t_vec(self, values: ArrayLike) -> FloatArray:
        """H' v, the actual adjoint, without a symmetry assumption."""
        structure = self.design.structure
        with np.errstate(over="raise", invalid="raise"):
            image = self._image(values)
            means = segment_sum(structure, self.pi * image)
            return self.design.rmatvec_sorted(
                self.k * (image - means[structure.sorted_codes])
            )

    def jac_symmetric_vec(self, values: ArrayLike) -> FloatArray:
        """Apply (H + H') / 2 with one pair of row-design products."""
        structure = self.design.structure
        codes = structure.sorted_codes
        with np.errstate(over="raise", invalid="raise"):
            image = self._image(values)
            k, pi = self.k, self.pi
            weighted = k * image
            direct = weighted - pi * segment_sum(structure, weighted)[codes]
            adjoint = k * (image - segment_sum(structure, pi * image)[codes])
            return self.design.rmatvec_sorted(0.5 * direct + 0.5 * adjoint)

    def group_score_dot(self, values: ArrayLike) -> FloatArray:
        """psi_g' v for each cancelled group, in code order."""
        with np.errstate(over="raise", invalid="raise"):
            return segment_sum(self.design.structure, self.rho * self._image(values))

    def group_jacobian_form(self, left: ArrayLike, right: ArrayLike) -> FloatArray:
        """Left' H_g right for each group, retaining the nonsymmetric term."""
        structure = self.design.structure
        with np.errstate(over="raise", invalid="raise"):
            bu, bv = self._image(left), self._image(right)
            sums = segment_sum(structure, self.k * bv)
            means = segment_sum(structure, self.pi * bu)
            return finite_product(
                segment_sum(structure, self.k * bu * bv) - means * sums
            )

    def row_term_dot(self, values: ArrayLike) -> FloatArray:
        """rho_i (B_i-Bbar_g)' v at input rows (03 Section 3.4)."""
        structure = self.design.structure
        with np.errstate(over="raise", invalid="raise"):
            image = self._image(values)
            means = segment_sum(structure, self.pi * image)
            terms = finite_product(self.rho * (image - means[structure.sorted_codes]))
        return to_original(structure, terms)

    def group_scores_sparse(self) -> CsrArray:
        """Detached G by d group scores using at most G K + n r entries.

        Retained group/level cells are discovered from integer pairs, avoiding
        mixed-radix integer overflow and any row-by-retained-level allocation.
        """
        structure = self.design.structure
        groups, slopes = structure.n_groups, self.design.n_slopes
        with np.errstate(over="raise", invalid="raise"):
            slope_part = segment_sum(
                structure, self.rho[:, None] * self.design.centered_slopes
            )
            rows = [np.repeat(np.arange(groups), slopes)]
            cols = [np.tile(np.arange(slopes), groups)]
            values = [slope_part.reshape(-1)]
            rho_sums = segment_sum(structure, self.rho)
            for codes, start in zip(
                structure.retained_sorted_codes,
                self.design.block_starts,
                strict=True,
            ):
                pairs = np.column_stack((structure.sorted_codes, codes))
                cells, inverse = np.unique(pairs, axis=0, return_inverse=True)
                group = cells[:, 0]
                counts = np.bincount(inverse)
                rows.append(group)
                cols.append(start + cells[:, 1])
                values.append(
                    np.bincount(inverse, weights=self.rho)
                    - counts / structure.counts[group] * rho_sums[group]
                )
        data = finite_product(np.concatenate(values))
        return sparse.coo_array(
            (data, (np.concatenate(rows), np.concatenate(cols))),
            shape=(groups, self.design.n_columns),
        ).tocsr()

    def rows(self) -> CancelledRows:
        """Fresh detached row quantities in input positional order."""
        structure = self.design.structure
        return CancelledRows(
            *(
                to_original(structure, array)
                for array in (
                    self.q,
                    self.w,
                    self.t,
                    self.pi,
                    self.rho,
                    self.k,
                )
            )
        )

    def accounting(self) -> CancelledAccounting:
        """Count singleton and all-zero groups separately, retaining every row."""
        structure = self.design.structure
        singleton = structure.counts == 1
        all_zero = self.positive_counts == 0
        return CancelledAccounting(
            structure.n_rows,
            structure.n_groups,
            singleton,
            all_zero,
            int(singleton.sum()),
            int(all_zero.sum()),
            int(structure.counts[singleton].sum()),
            int(structure.counts[all_zero].sum()),
        )


def _retained_block(
    design: CenteredDesign, k: FloatArray, pi: FloatArray | None, out: FloatArray
) -> None:
    """Write ``F_R' M_C D M_C F_R`` into ``out``, with ``D = diag(k) - pi k_g'``.

    Within a group of ``c`` rows, ``M_C D M_C`` has the entries
    ``k_i [i = j] - (k_i + k_j - mean k) / c - (pi_i - mean pi)(k_j - mean k)``.
    Each is added at the levels of rows ``i`` and ``j`` for every pair of retained
    blocks; no row-by-level array is formed.
    """
    structure = design.structure
    counts = structure.counts
    left, right = pair_positions(structure)
    group = structure.sorted_codes[left]
    k_mean = (segment_sum(structure, k) / counts)[group]
    weight = (k_mean - k[left] - k[right]) / counts[group]
    if pi is not None:
        pi_mean = (segment_sum(structure, pi) / counts)[group]
        weight -= (pi[left] - pi_mean) * (k[right] - k_mean)
    weight += np.where(left == right, k[left], 0.0)
    codes, sizes = structure.retained_sorted_codes, structure.block_sizes
    starts = [start - design.n_slopes for start in design.block_starts]
    for row_codes, row, rows in zip(codes, starts, sizes, strict=True):
        scaled = row_codes[left]
        for col_codes, col, cols in zip(codes, starts, sizes, strict=True):
            cells = np.bincount(
                scaled * cols + col_codes[right], weights=weight, minlength=rows * cols
            )
            out[row : row + rows, col : col + cols] = cells.reshape(rows, cols)


def _add_retained_jacobian_tiles(
    design: CenteredDesign, k: FloatArray, pi: FloatArray | None, out: FloatArray
) -> None:
    structure = design.structure
    counts = structure.counts
    codes = structure.sorted_codes
    mean_k = segment_sum(structure, k) / counts
    mean_pi = None if pi is None else segment_sum(structure, pi) / counts
    blocks = tuple(
        zip(
            structure.retained_sorted_codes,
            (start - design.n_slopes for start in design.block_starts),
            structure.block_sizes,
            strict=True,
        )
    )
    out.fill(0.0)
    flat, stride = _flat_cells(out)
    for left, right in pair_position_tiles(structure):
        group = codes[left]
        k_mean = mean_k[group]
        weight = (k_mean - k[left] - k[right]) / counts[group]
        if pi is not None and mean_pi is not None:
            weight -= (pi[left] - mean_pi[group]) * (k[right] - k_mean)
        weight += np.where(left == right, k[left], 0.0)
        for row_codes, row, _ in blocks:
            i = (row + row_codes[left]) * stride
            for col_codes, col, _ in blocks:
                # One-dimensional indices take NumPy's buffered ufunc.at loop;
                # each cell still adds its pairs in pair order, as bincount does.
                np.add.at(flat, i + (col + col_codes[right]), weight)


def _flat_cells(out: FloatArray) -> tuple[FloatArray, int]:
    """A one-dimensional view of the cells of ``out`` and its row stride, in cells.

    ``out`` is a block of a C-ordered matrix (unit column stride); the view spans
    its first to its last cell, so cell ``(a, b)`` is entry ``a * stride + b``.
    """
    itemsize = out.itemsize
    if out.ndim != 2 or out.strides[1] != itemsize or out.strides[0] % itemsize:
        raise ValueError("the retained block must have a unit column stride")
    stride = out.strides[0] // itemsize
    rows, cols = out.shape
    span = (rows - 1) * stride + cols if rows and cols else 0
    flat: FloatArray = np.lib.stride_tricks.as_strided(
        out, shape=(span,), strides=(itemsize,), writeable=True
    )
    return flat, stride


def _slope_blocks(
    design: CenteredDesign, k: FloatArray, pi: FloatArray | None, out: FloatArray
) -> None:
    """Write ``X'DX``, ``F_R' M_C D X`` and ``X'D M_C F_R`` into ``out``.

    ``X`` is the stored centered slopes; ``D u = k u - pi sum_g(k u)`` and
    ``D' u = k (u - sum_g(pi u))`` as in ``jac_vec`` and ``jac_t_vec``.
    """
    structure, x, slopes = design.structure, design.centered_slopes, design.n_slopes
    forward = k[:, None] * x
    adjoint = forward
    if pi is not None:
        codes = structure.sorted_codes
        adjoint = k[:, None] * (x - segment_sum(structure, pi[:, None] * x)[codes])
        forward = forward - pi[:, None] * segment_sum(structure, forward)[codes]
    out[:slopes, :slopes] = x.T @ forward
    if not structure.block_sizes:
        return
    forward = center_sorted(structure, forward)
    adjoint = forward if pi is None else center_sorted(structure, adjoint)
    for codes, start, size in zip(
        structure.retained_sorted_codes,
        design.block_starts,
        structure.block_sizes,
        strict=True,
    ):
        for column in range(slopes):
            out[start : start + size, column] = np.bincount(
                codes, weights=forward[:, column], minlength=size
            )
            out[column, start : start + size] = np.bincount(
                codes, weights=adjoint[:, column], minlength=size
            )


def _assembly_applies(
    design: CenteredDesign,
    k: FloatArray,
    pi: FloatArray | None,
    basis: FloatArray | None,
) -> Literal["pairs", "grouped"] | None:
    """Which row assembly may replace the column products for these inputs, if any.

    Structure: ``"pairs"`` while the ordered pairs of rows of one cancelled group
    number at most ``p**2``, the entries of the full matrix, which bounds that
    assembly's workspace. Otherwise ``"grouped"`` when the grouped reducer is
    available and there is a retained block whose group-by-level cells number
    ``m <= n + p**2`` with ``m`` times the retained levels at most ``64 n p``.

    Magnitude: ``8 (n + p)^2 p^2 t^2 x^2 max|k| (1 + max|pi|)``, with ``t`` and ``x``
    the largest absolute entries of the basis and of the centered slopes, or one if
    larger, bounds every intermediate value of either assembly and of the ``d``
    column products. While it is at most ``ASSEMBLY_MAGNITUDE`` no evaluation can
    overflow, so the products would return a finite matrix. A non-finite input fails
    this test.
    """
    structure = design.structure
    counts = structure.counts
    p = design.n_columns
    route: Literal["pairs", "grouped"] = "pairs"
    if float(np.dot(counts, counts.astype(np.float64))) > float(p) * p:
        row_mod = importlib.import_module("powermean.systems._cancel_rows")
        grouped_work = getattr(row_mod, "GROUPED_WORK", None)
        n, levels = float(structure.n_rows), float(sum(structure.block_sizes))
        cells = float(structure.n_groups) * levels
        if not (
            isinstance(grouped_work, int)
            and levels
            and cells <= n + float(p) * p
            and cells * levels <= grouped_work * n * p
        ):
            return None
        route = "grouped"
    span = float(structure.n_rows + p) * p
    t = 1.0 if basis is None else float(np.max(np.abs(basis), initial=1.0))
    x = float(np.max(np.abs(design.centered_slopes), initial=1.0))
    weight = float(np.max(np.abs(k), initial=0.0))
    share = 0.0 if pi is None else float(np.max(np.abs(pi), initial=0.0))
    bound = 8.0 * span * span * t * t * x * x * weight * (1.0 + share)
    return route if bound <= ASSEMBLY_MAGNITUDE else None


def assembled_jacobian(
    design: CenteredDesign,
    k: FloatArray,
    pi: FloatArray | None,
    basis: FloatArray | None,
    columns: IndexArray | None = None,
) -> FloatArray | None:
    """``T'B'[diag(k) - pi sum_g(k .)]B T`` assembled from the rows, or None.

    Parameters
    ----------
    design : CenteredDesign
        The full-column implicit design ``B``.
    k, pi : ndarray, ndarray or None
        Sorted row weights of the negative Jacobian; ``pi=None`` omits the group
        term, which leaves the symmetric ``B'diag(k)B``.
    basis : ndarray or None
        The p-by-d coordinate map ``T``.
    columns : ndarray, optional
        The columns that ``basis`` selects, from its owner, which built it from
        them: ``T'HT`` is then their principal submatrix. Without them the two
        dense products with ``basis`` are formed.

    Returns
    -------
    ndarray or None
        The d-by-d matrix whose column ``j`` equals, in exact arithmetic, the
        product ``T'H(T e_j)`` of ``CancelledState.jac_vec``; the sums are taken
        in another order, so the entries agree to rounding, not bit for bit. None
        where ``_assembly_applies`` is false or a value is not representable:
        the caller then forms the columns, which decide and raise as before.

    Notes
    -----
    The full p-by-p matrix is built from the rows, slopes by grouped reductions
    and retained levels by one term per pair of rows of a group, then mapped by
    two dense products. The workspace is one p-by-p and one p-by-d array, a few
    n-by-K arrays and a few vectors with one entry per pair of rows of a group
    (at most ``p**2``); no row-by-level or row-by-coordinate array is formed.
    """
    if basis is None and columns is None:
        return None
    route = _assembly_applies(design, k, pi, basis)
    if route is None:
        return None
    slopes, p = design.n_slopes, design.n_columns
    row_mod = importlib.import_module("powermean.systems._cancel_rows")
    if route == "pairs":
        counts = design.structure.counts
        block = (
            _add_retained_jacobian_tiles
            if float(np.dot(counts, counts.astype(np.float64))) > PAIR_TILE_SIZE
            else _retained_block
        )
    else:
        block = getattr(row_mod, "_grouped_block", _retained_block)
    try:
        with np.errstate(over="raise", invalid="raise"):
            full = np.empty((p, p), dtype=np.float64)
            _slope_blocks(design, k, pi, full)
            if design.structure.block_sizes:
                block(design, k, pi, full[slopes:, slopes:])
            if columns is not None:
                return finite_product(full[np.ix_(columns, columns)])
            assert basis is not None
            return finite_product(basis.T @ (full @ basis))
    except FloatingPointError:
        return None


def _log_weights(structure: CancelStructure, weights: ArrayLike | None) -> FloatArray:
    """D12 positive a, sorted; zero-weight centering policy is not supplied."""
    if weights is None:
        return np.zeros(structure.n_rows)
    array = finite_vector(weights, structure.n_rows, "obs_weights")
    if np.any(array <= 0):
        raise ValueError(
            "obs_weights must be positive; zero-weight policy is unresolved"
        )
    return np.log(to_sorted(structure, array))


def gamma_score(design: CenteredDesign, log_t: FloatArray, t: FloatArray) -> FloatArray:
    """Form B't from sorted masses in a unit-weight, centred Gamma equation."""
    structure = design.structure
    codes = structure.sorted_codes
    positive = t > 0
    upper = np.maximum.reduceat(log_t, structure.starts)
    lower = np.minimum.reduceat(np.where(positive, log_t, np.inf), structure.starts)
    selected = ((lower + 0.5 >= upper) & np.isfinite(upper))[codes]
    close = positive & selected
    if not close.any():
        return design.rmatvec_sorted(t)
    with np.errstate(over="raise", invalid="raise"):
        # Use separate contractions so the small exponential differences are
        # still present when the contribution of the common mass cancels.
        baseline = np.where(selected, 0.0, t)
        baseline[close] = np.exp(upper[codes[close]])
        difference = np.zeros_like(t)
        difference[close] = baseline[close] * np.expm1(
            log_t[close] - upper[codes[close]]
        )
        return finite_product(
            design.rmatvec_sorted(baseline) + design.rmatvec_sorted(difference)
        )


def cancelled_equations(
    design: CenteredDesign,
    z: ArrayLike,
    theta: ArrayLike,
    *,
    variance: Variance,
    centered_offset: ArrayLike | None = None,
    obs_weights: ArrayLike | None = None,
) -> CancelledState:
    """Evaluate a fresh D12 point without solving, mapping order or selecting rows.

    Parameters
    ----------
    design : CenteredDesign
        Full-column implicit design from ``centered_design``.
    z : array_like
        Already transformed, finite nonnegative outcomes in input row order.
    theta : array_like
        Finite full-column coefficients; identified callers must map into these.
    variance : Variance
        Current package protocol (``log_value``, not ``log_variance``).
    centered_offset : array_like, optional
        Already transformed and unweighted-centered offset, input row order.
        Added exactly once. The caller owns its centering/order precondition.
    obs_weights : array_like, optional
        Positive D12 equation multipliers, default one; no replication semantics.

    Returns
    -------
    CancelledState
        Owned arrays and true forward/transpose negative-Jacobian actions. A new
        call always evaluates new inputs; only the immutable design is shared.
    """
    if type(design) is not CenteredDesign:
        raise TypeError("design must come from centered_design")
    structure = design.structure
    coefficients = design.checked_coefficients(theta).copy()
    outcomes = to_sorted(structure, finite_vector(z, structure.n_rows, "z"))
    if np.any(outcomes < 0):
        raise ValueError("z must be nonnegative")
    log_weights = _log_weights(structure, obs_weights)
    q = design.matvec_sorted(coefficients)
    if centered_offset is not None:
        offset = finite_vector(centered_offset, structure.n_rows, "centered_offset")
        with np.errstate(over="raise", invalid="raise"):
            q = finite_product(q + to_sorted(structure, offset))
    rows = row_components(outcomes, q, log_weights, variance)
    group_w, group_t = segment_sum(structure, rows.w), segment_sum(structure, rows.t)
    pi, rho, k = group_residuals(rows, group_w, group_t, structure.sorted_codes)
    codes = structure.sorted_codes
    if (
        obs_weights is None
        and type(variance) is PowerVariance
        and variance.tau == 1.0
        and pi[0] * group_t[codes[0]] == outcomes[0]
        and np.array_equal(pi * group_t[codes], outcomes)
    ):
        # A log-share round trip can leave nonzero noise even though every
        # fitted mean equals its outcome at the representable exact fit.
        rho.fill(0.0)
    # Exact algebraic zero; logarithmic round trips must not create singleton noise.
    rho[structure.counts[structure.sorted_codes] == 1] = 0.0
    positive_counts = np.add.reduceat((outcomes > 0).astype(np.intp), structure.starts)
    score = (
        gamma_score(design, rows.log_t, rows.t)
        if obs_weights is None
        and type(variance) is PowerVariance
        and variance.tau == 2.0
        else design.rmatvec_sorted(rho)
    )
    record = object.__new__(CancelledState)
    object.__setattr__(record, "design", design)
    object.__setattr__(record, "_theta", FloatStorage.store(coefficients))
    object.__setattr__(record, "_q", FloatStorage.store(q))
    object.__setattr__(record, "_w", FloatStorage.store(rows.w))
    object.__setattr__(record, "_t", FloatStorage.store(rows.t))
    object.__setattr__(record, "_pi", FloatStorage.store(pi))
    object.__setattr__(record, "_rho", FloatStorage.store(rho))
    object.__setattr__(record, "_k", FloatStorage.store(k))
    object.__setattr__(record, "_group_w", FloatStorage.store(group_w))
    object.__setattr__(record, "_group_t", FloatStorage.store(group_t))
    object.__setattr__(record, "_positive_counts", IndexStorage.store(positive_counts))
    object.__setattr__(record, "_score", FloatStorage.store(score))
    return record
