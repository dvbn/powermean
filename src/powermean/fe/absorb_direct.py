"""A direct sparse correction of a two-block absorption, offered to the fresh check.

PM-023 (sparse two-way designs on weak graphs).  When the bipartite level graph of two
blocks is a poor expander (a ring of origins, each trading with a few neighbouring
destinations, say), the lifted symmetric conjugate gradient of
:mod:`powermean.fe.absorb_acceleration` contracts by a factor close to one per
operator: hundreds or thousands of operators, each a pass over every row, for a system
whose sparse factor is tiny.  This module solves the weighted normal equations of the
two indicator blocks directly and hands the corrected coefficients back to the
absorber's own fresh check.  Nothing it computes is trusted: the candidate, its
residual and its status are formed and decided exactly as for every other candidate.

The system.  With block totals ``d_0``, ``d_1`` and the weighted cross-tabulation
``B[g, h] = sum_{c_0(i) = g, c_1(i) = h} w_i``, a correction ``delta`` of the
coefficients at a candidate ``z`` solves ``A delta = r``, with
``A = [[diag d_0, B], [B', diag d_1]]`` and ``r_b[g] = sum_{c_b(i) = g} w_i z_i`` (the
level sums whose quotients by ``d_b`` are the fresh check's means).  ``A`` is positive
semidefinite with one null vector per connected component of the positive-weight
bipartite graph (``+1`` on its first-block levels, ``-1`` on its second-block levels;
:mod:`powermean.fe.connectivity`), and ``r`` is orthogonal to each (both blocks of a
component sum the same rows).  One second-block level per component, the one with the
largest total, is held at zero, which leaves a positive definite principal submatrix.
It is scaled symmetrically to a unit diagonal, ordered by reverse Cuthill-McKee, and
factored by SuperLU in that order with diagonal pivots, so that the factor stays
inside the envelope of the ordering.  The envelope is computed before any
factorization and a graph whose envelope exceeds :data:`MAX_ENVELOPE` entries is
declined.  SuperLU takes a diagonal pivot only when it is nonzero: a Schur diagonal
that rounds to zero makes it pivot off the diagonal, outside the envelope.  An edge
that leaves one is declined before the factorization; a factor whose pivots or fill
left the envelope anyway (a longer chain rounding a Schur diagonal to zero) is
declined after it.  So every admitted factor, as exported, lies in the envelope.  Before
factoring, the symbolic Cholesky envelope of the structural normal pattern
``A'A = A**2`` in the actual column order bounds the entries of the mathematical
factor under any row pivoting.  From it and the matrix's entries
:func:`superlu_request_estimate` estimates the bytes SuperLU requests; the estimate
selects the route against :data:`MAX_FACTOR_BYTES`.  It is a routing estimate
calibrated by measurement, not a proved bound on SuperLU's native buffers (its
``LUSUP`` buffer packs rectangular supernodes with both triangles and may pad
relaxed ones).  What enforces the admitted factor is the check after the
factorization: natural pivot and column order and the counts of the exported
CSC factors.  The workspace of an offer is recorded, never checked, in
``Work.optional_workspace``
(:class:`~powermean.fe.absorb_acceleration.OptionalWorkspace`): the estimate of
the factorization's request; the factor's logical bytes
(:func:`logical_factor_bytes`: its entries, not its native allocation; SuperLU
keeps the capacity-sized buffers it allocated, which Python cannot read, so the
native capacity is recorded as unavailable); the CSC export
(:func:`csc_export_bytes`); and a selected-buffer subtotal of the correction's
scratch on top of the retained factor (:func:`correction_buffers_bytes`), not its
peak.  Not covered: the arrays of this module before the factorization
(edge-sized, :func:`max_edges`), the trial's candidate, and memory the allocator
keeps after SuperLU frees.
Each correction is balanced within its component (a multiple of the null vector,
whose lift is zero in real arithmetic) so that the two blocks keep coefficients of
one scale.

When.  Only through :func:`probed_gradient`, which runs the absorber's conjugate
gradient unchanged and offers the correction once, after :data:`PROBE_OPERATORS`
operators have left a column above the tolerance (or a single-column caller's
requirement unmet), on two blocks with at least :data:`MIN_ROWS` rows and at most
:data:`MAX_LEVELS` levels (:func:`eligible`).  A call that finishes within the probe,
and a call whose system is declined, is the original realization bit for bit: the same
recurrence, candidates and work.  An offered correction is accepted only through
:func:`~powermean.fe.absorb_acceleration.evaluate_point` (and
:func:`~powermean.fe.absorb_acceleration.satisfied` when a requirement is given): a
candidate whose fresh check and requirement pass ends the call ``converged``.  Any
other correction (one that improves without passing, one that does not improve, a
refused one) is discarded, and the probe's recurrence, kept alive through the offer,
continues from the probe's point.  The offer is made only when the probe's sweeps
and the correction's two still fit within the budget.  Each factor and every array
of its system are local to the correction and released before its candidate is
formed; nothing outlives the offer.

The budget (a stated property).  ``max_sweeps`` counts the sweeps of the original
realization only.  The correction's work is recorded apart from it
(:class:`~powermean.fe.absorb_acceleration.Work` ``optional_*``) and never charged,
so an offer that does not pass leaves the call exactly the original realization at
every budget: the same candidates, point, status and budgeted counts, with the
offer's work visible beside them.  A call therefore reads its rows at most
``max_sweeps + 2`` times.  Charging the offer would instead make a bounded call
return ``budget`` where the original converges (the original finishing within the
two charged sweeps, or any later operator they displace).

Work.  A correction reads every row twice, once to cross-tabulate the levels of its
system and once to form the level sums of every block: two optional sweeps and
``2 G`` optional visits; its fresh check's evaluations are optional passes.  No
operator is counted.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from powermean.fe import absorb_acceleration as _acceleration
from powermean.fe.absorb_acceleration import (
    CONVERGED,
    OptionalWorkspace,
    Outcome,
    Point,
    Progress,
    Requirement,
    failing,
    satisfied,
)
from powermean.fe.absorb_numeric import (
    Coefficients,
    InputReductions,
    PreparedWeights,
    added,
    checked_product,
    group_sums,
    replaced_columns,
    select_columns,
)
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray

PROBE_OPERATORS = 8
"""Operators of the original conjugate gradient before the correction is offered."""

MIN_ROWS = 4096
"""The fewest rows for which the correction is offered."""

MAX_LEVELS = 65536
"""The most levels of the two blocks together for which the correction is offered."""

MAX_ENVELOPE = 1 << 20
"""The largest envelope of the ordered system, in entries, that is factored."""

MAX_FACTOR_BYTES = 256 << 20
"""The routing allowance for the estimated SuperLU request of one correction.

Compared before the factorization with :func:`superlu_request_estimate`, an
estimate rather than a bound; a system above it takes the original recurrence."""

SUPERLU_FILL = 30
"""SuperLU's initial fill multiplier (``sp_ienv(6)``) in SciPy's bundled SuperLU."""

SUPERLU_EXPAND = 1.5
"""The factor by which SuperLU grows a full buffer, holding old and new at once."""

SUPERLU_FIXED_BYTES = 40 << 20
"""Workspace beyond the four factor buffers, independent of the system's size, as
measured with page-rounded allocations (about 34 to 35 MiB, rounded up)."""


def superlu_request_estimate(nnz: int, n_free: int, pivoted: int) -> int:
    """An estimate of the bytes SuperLU requests to factor the ordered system.

    SciPy's ``splu`` runs SuperLU's complete LU with ``lwork = 0``: four buffers
    (two of doubles, two of 32-bit indices, 24 bytes per entry) are first allocated
    for :data:`SUPERLU_FILL` times the matrix's ``nnz`` entries each.  A buffer
    that fills is regrown by :data:`SUPERLU_EXPAND`, the old one alive during the
    copy; the estimate takes ``pivoted + n_free``, which bounds the entries of each
    side of the mathematical factor under any row pivoting (:func:`_ordered_csc`),
    as the size of a regrown buffer.  Beside the buffers: ``128`` bytes per
    coordinate of panel and index workspace and :data:`SUPERLU_FIXED_BYTES`.

    A routing estimate, not a proved bound on the native requests (supernode
    packing and padding are not modelled).  Calibration: the growth of the virtual
    peak (``VmPeak``) over one ``splu`` call with every allocation an ``mmap``
    (page-rounded), Linux, glibc, SciPy 1.18.1, measured over estimate: ring
    6250/10 (12,499 coordinates, 137,479 entries) 134.4 / 142.5 MB (0.94);
    jittered ring 6250/10, 122.1 / 129.8 MB (0.94); ring 2000/10, 65.9 / 74.1 MB
    (0.89); ring 1200/4, 43.0 / 50.9 MB (0.84).  No regrowth occurred on these
    shapes, so the regrowth term is not calibrated.
    """
    factor = pivoted + n_free
    entries = max(SUPERLU_FILL * nnz, int((1.0 + SUPERLU_EXPAND) * factor) + 1)
    return 24 * entries + 128 * n_free + SUPERLU_FIXED_BYTES


def logical_factor_bytes(factor_nnz: int) -> int:
    """The logical bytes of a SuperLU factor's entries: ``12 * factor.nnz``.

    A float64 value and a 32-bit row index per entry counted by ``factor.nnz``.  A
    record of the factor's entries, not of its native allocation: the returned
    factor keeps the capacity-sized buffers SuperLU allocated for the
    factorization (at least its initial request, see
    :func:`superlu_request_estimate`), which Python cannot read.  On the reviewer's
    macOS measurement of a 500,000-row weak-graph offer (12,499 coordinates,
    137,479 input entries) the live allocator delta after the factorization was
    about 99.45 MB against about 6.1 MB of logical entries.
    """
    return 12 * factor_nnz


def csc_export_bytes(factor_nnz: int, n_free: int) -> int:
    """The bytes of the CSC export of a SuperLU factor, retained with it.

    The two CSC factors that the first read of ``factor.L`` constructs and caches:
    their six backing arrays hold ``12 * factor.nnz + 8 * (n + 1)`` bytes for a
    float64 factor in this SciPy build (backing allocations; the exposed views are
    smaller after SuperLU drops explicit zeros).  They stay attached, beside the
    native factor, through the correction's solve.
    """
    return 12 * factor_nnz + 8 * (n_free + 1)


def correction_buffers_bytes(n_rows: int, levels: int, n_free: int, k: int) -> int:
    """A selected-buffer subtotal of the correction's scratch, in bytes; not a peak.

    Counted, all float64: one weighted column of ``n_rows``; the stacked level
    sums and their correction, ``levels`` by ``k`` each; the right-hand side and
    the solution, ``n_free`` by ``k`` each.  Not counted: other live temporaries of
    the correction (index and finiteness masks, products formed while weighting,
    SuperLU's solve work array, the balancing arrays) and the trial's candidate.
    On that same offer the reviewer traced a peak of about 12.45 MB inside the
    correction against a subtotal of about 5.20 MB.
    """
    return 8 * (n_rows + 2 * (levels + n_free) * k)


EDGE_TILE = 1 << 15
"""Row slice size for low-memory ``int32`` bipartite edge deduplication."""

Int32Array = NDArray[np.int32]

SPLU: dict[str, object] = {
    "permc_spec": "NATURAL",
    "diag_pivot_thresh": 0.0,
    "options": {"SymmetricMode": True, "Equil": False},
}
"""The SuperLU call: the given order, diagonal pivots, no equilibration."""


@dataclass(frozen=True, eq=False)
class DirectSystem:
    """The factored grounded system for one weight metric.

    Attributes
    ----------
    factor : SuperLU
        The factor of the scaled, ordered, grounded matrix.
    free : array of int
        For each coordinate of the factor, its stacked level (``0 .. L_0 - 1`` the
        first block, ``L_0 ..`` the second).
    scale : array of float
        For each coordinate of the factor, its unit-diagonal scale ``d ** -0.5``.
    labels : tuple of two arrays of int
        The component of each level of each block.
    sizes : tuple of two arrays of float
        The number of levels of each block in each component.
    envelope : int
        The envelope of the ordered system, a bound on the entries of each factor
        side strictly below (or above) its diagonal.
    request_estimate : int
        The estimate of SuperLU's request (:func:`superlu_request_estimate`); a
        record here, the route reads its own copy before the factorization.
    logical_factor_bytes, csc_export_bytes : int
        The factor's logical entries (:func:`logical_factor_bytes`, not its native
        allocation) and its CSC export (:func:`csc_export_bytes`); records.
    """

    factor: Any
    free: IndexArray
    scale: FloatArray
    labels: tuple[IndexArray, IndexArray]
    sizes: tuple[FloatArray, FloatArray]
    envelope: int
    request_estimate: int = 0
    logical_factor_bytes: int = 0
    csc_export_bytes: int = 0


def eligible(prepared: PreparedWeights) -> bool:
    """Whether :func:`probed_gradient` may offer the correction for this call."""
    blocks = prepared.grouping.blocks
    return (
        len(blocks) == 2
        and prepared.n_rows >= MIN_ROWS
        and blocks[0].n_levels + blocks[1].n_levels <= MAX_LEVELS
    )


def max_edges(n_first: int) -> int:
    """The most unique positive-weight edges of a graph whose system can be factored.

    Every component holds exactly one second-block level at zero, and each
    first-block level has at most one edge to the held level of its component, so
    at most ``n_first`` edges touch a held level.  Every other edge with a nonzero
    scaled weight is an entry strictly below the diagonal of the ordered system,
    inside the envelope of its row.  A graph with more than ``MAX_ENVELOPE +
    n_first`` unique edges therefore has an envelope above :data:`MAX_ENVELOPE`
    (or scaled weights rounded to zero) and is declined before its graph is built.

    What the cap bounds: the accumulated unique edges, hence every edge-sized array
    after them (triplets, shifted endpoints, adjacency, RCM pattern, the CSC), each
    of at most this many entries.  What it does not bound: the factor (whose
    request is estimated from the envelopes of :func:`_ordered_csc`) and SuperLU's
    own working storage, which SuperLU sizes and allocates itself.
    """
    return MAX_ENVELOPE + n_first


def _unique_edges(
    prepared: PreparedWeights, sparse: Any
) -> tuple[Int32Array, Int32Array, FloatArray] | None:
    """Deduplicated positive-weight ``(row, col, weight)`` pairs in ``int32``.

    ``None`` (declined) as soon as the accumulated unique edges exceed
    :func:`max_edges`: no more than that many plus one tile are ever held.
    """
    first, second = prepared.grouping.blocks
    n_first, n_second = first.n_levels, second.n_levels
    weights, rows, columns = prepared.weights, first.codes, second.codes
    limit = max_edges(n_first)
    cross: Any = None
    for start in range(0, prepared.n_rows, EDGE_TILE):
        stop = min(start + EDGE_TILE, prepared.n_rows)
        w_tile = weights[start:stop]
        r_tile = rows[start:stop]
        c_tile = columns[start:stop]
        if not (w_tile > 0).all():
            pos = w_tile > 0
            if not pos.any():
                continue
            w_tile, r_tile, c_tile = w_tile[pos], r_tile[pos], c_tile[pos]
        tile = sparse.csr_array(
            (
                w_tile,
                (
                    r_tile.astype(np.int32, copy=False),
                    c_tile.astype(np.int32, copy=False),
                ),
            ),
            shape=(n_first, n_second),
        )
        tile.sum_duplicates()
        tile.prune()
        if cross is None:
            cross = tile
        else:
            cross = cross + tile
            cross.prune()
        del tile
        if cross.nnz > limit:
            return None
    if cross is None or cross.nnz == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, np.empty(0, dtype=np.float64)
    nnz = int(cross.indptr[-1])
    u0 = np.repeat(np.arange(n_first, dtype=np.int32), np.diff(cross.indptr))
    u1 = np.array(cross.indices[:nnz], dtype=np.int32, copy=True)
    uw: FloatArray = np.array(cross.data[:nnz], dtype=np.float64, copy=True)
    del cross
    return u0, u1, uw


def _pattern_csr(
    n_nodes: int,
    left: Int32Array,
    right: Int32Array,
    sparse: Any,
    *,
    diagonal: bool = False,
) -> Any:
    """Compact ``int8``/``int32`` symmetric CSR pattern for graph traversal."""
    if diagonal:
        diag = np.arange(n_nodes, dtype=np.int32)
        rows = np.concatenate((diag, left, right))
        cols = np.concatenate((diag, right, left))
    else:
        rows = np.concatenate((left, right))
        cols = np.concatenate((right, left))
    ones = np.ones(rows.size, dtype=np.int8)
    return sparse.csr_array((ones, (rows, cols)), shape=(n_nodes, n_nodes))


def _ordered_csc(
    n_free: int,
    fl: Int32Array,
    fr: Int32Array,
    off_vals: FloatArray,
    *,
    order: IndexArray,
    sparse: Any,
    request_limit: int | None = None,
) -> tuple[Any, int, int, int] | None:
    """Check the RCM envelopes and the request estimate; assemble the CSC.

    Returns the unit-diagonal CSC, the envelope of ``A``, the envelope of ``A**2``
    and the estimated SuperLU request (``int32`` index work throughout).

    Two envelopes of the ordered pattern are checked before anything is factored:
    that of ``A`` (``leading[i]``, the first column of row ``i``), which bounds a
    factor with diagonal pivots, and that of ``A**2`` (row ``i`` starts at the least
    ``leading[j]`` over ``j`` adjacent to ``i`` or ``i`` itself).  The second
    bounds a factor under any row pivoting: with the column order fixed, the
    structures of ``L`` and ``U`` of Gaussian elimination with partial pivoting lie
    in the Cholesky structure of ``A'A`` (George and Ng), here ``A**2``, and a
    Cholesky factor lies in the envelope of its matrix.  Each side of the
    mathematical factor then holds at most that envelope plus ``n_free`` entries;
    SuperLU's native buffers (packed, possibly padded supernodes) are only
    estimated from it (:func:`superlu_request_estimate`).
    """
    inv_order = np.empty(n_free, dtype=np.int32)
    inv_order[order] = np.arange(n_free, dtype=np.int32)
    ol = inv_order[fl]
    or_ = inv_order[fr]
    del inv_order
    leading = np.arange(n_free, dtype=np.int32)
    np.minimum.at(leading, ol, or_)
    np.minimum.at(leading, or_, ol)
    rows = np.arange(n_free, dtype=np.int64)
    envelope = int(np.sum(rows - leading))
    if envelope > MAX_ENVELOPE:
        return None
    squared = leading.copy()
    np.minimum.at(squared, ol, leading[or_])
    np.minimum.at(squared, or_, leading[ol])
    del leading
    pivoted = int(np.sum(rows - squared))
    del squared, rows
    request = superlu_request_estimate(n_free + 2 * ol.size, n_free, pivoted)
    allowance = MAX_FACTOR_BYTES if request_limit is None else min(MAX_FACTOR_BYTES, request_limit)
    if request > allowance:
        return None
    diag = np.arange(n_free, dtype=np.int32)
    rows = np.concatenate((diag, ol, or_))
    cols = np.concatenate((diag, or_, ol))
    vals = np.concatenate((np.ones(n_free, dtype=np.float64), off_vals, off_vals))
    del diag, ol, or_
    csc = sparse.csc_array((vals, (rows, cols)), shape=(n_free, n_free))
    del rows, cols, vals
    csc.sort_indices()
    return csc, envelope, pivoted, request


def _pairwise_singular(off_vals: FloatArray) -> bool:
    """Whether a scaled edge leaves a zero-rounded (or negative) Schur diagonal.

    Eliminating either end of an edge of scaled weight ``v`` from the unit diagonal
    leaves ``1 - v**2`` at the other end.  When that rounds to zero or below, the
    system is singular to working precision on that edge and SuperLU, which takes a
    diagonal pivot only when it is nonzero, would pivot off the diagonal and leave
    the envelope.  This screens the two-level case before any factorization; the
    pivots of longer chains are checked after it (:func:`_inside_envelope`).
    """
    schur = 1.0 - off_vals * off_vals
    return not bool((schur > 0.0).all())


def _inside_envelope(factor: Any, envelope: int, n_free: int) -> bool:
    """Whether SuperLU took the diagonal pivots and stayed inside the envelope.

    The check that enforces the admitted factor: natural row and column orders,
    and each exported CSC factor side (``factor.L``, ``factor.U``; the first read
    builds and caches both, see :func:`csc_export_bytes`) within
    ``envelope + n_free`` entries.  A factor that pivoted off the diagonal is not the
    one the envelope bounds and is declined.
    """
    natural = np.arange(n_free)
    if not (
        np.array_equal(factor.perm_r, natural)
        and np.array_equal(factor.perm_c, natural)
    ):
        return False
    bound = envelope + n_free
    return bool(factor.L.nnz <= bound and factor.U.nnz <= bound)


def _grounded(labels: IndexArray, totals: FloatArray, n_first: int) -> IndexArray:
    """The free stacked levels: all but one second-block level per component.

    The level held at zero in a component is its second-block level of largest
    total, the first such level on ties.
    """
    second = labels[n_first:]
    order = np.lexsort((-totals[n_first:], second))
    head = np.ones(order.size, dtype=bool)
    head[1:] = second[order][1:] != second[order][:-1]
    keep = np.ones(labels.size, dtype=bool)
    keep[n_first + order[head]] = False
    found: IndexArray = np.flatnonzero(keep)
    return found


def factored(prepared: PreparedWeights) -> DirectSystem | None:
    """The factored grounded system of a two-block grouping, or ``None`` (declined).

    Declined when the unique edges exceed :func:`max_edges` (before the graph is
    built), when the system has no free level, when a scaled edge leaves a
    zero-rounded Schur diagonal, the ordered envelope exceeds :data:`MAX_ENVELOPE`
    or SuperLU's estimated request (:func:`superlu_request_estimate`, from the envelope
    of the square) exceeds :data:`MAX_FACTOR_BYTES` (all before any factorization), when
    SuperLU refuses, or
    when its factor pivoted off the diagonal or left the envelope (after it).
    SciPy's sparse modules are imported on the first offer only.
    """
    sparse: Any = importlib.import_module("scipy.sparse")
    n_first = prepared.grouping.blocks[0].n_levels
    edges = _unique_edges(prepared, sparse)
    if edges is None:
        return None
    return _factored_occupied(n_first, np.concatenate(prepared.totals), edges, sparse)


def _factored_occupied(
    n_first: int,
    totals: FloatArray,
    edges: tuple[Int32Array, Int32Array, FloatArray],
    sparse: Any,
    *,
    labels: IndexArray | None = None,
    request_limit: int | None = None,
) -> DirectSystem | None:
    """Share PM-023 admission on unique positive-weight pairs and level totals."""
    csgraph: Any = importlib.import_module("scipy.sparse.csgraph")
    n_total = totals.size
    u0, u1, uw = edges
    del edges
    if u0.size > max_edges(n_first):
        return None
    if labels is None:
        adj = _pattern_csr(n_total, u0, u1 + np.int32(n_first), sparse)
        count, found = csgraph.connected_components(adj, directed=False)
        del adj
        labels = np.asarray(found, dtype=np.intp)
    else:
        count = int(labels.max()) + 1
    free = _grounded(labels, totals, n_first)
    if not free.size:
        return None
    scale = 1.0 / np.sqrt(totals[free])
    free_pos = np.full(n_total, -1, dtype=np.int32)
    free_pos[free] = np.arange(free.size, dtype=np.int32)
    fl = free_pos[u0]
    fr = free_pos[u1 + np.int32(n_first)]
    del u0, u1, free_pos
    keep = (fl >= 0) & (fr >= 0)
    fl, fr, uw = fl[keep], fr[keep], uw[keep]
    del keep
    off_vals: FloatArray = uw * scale[fl] * scale[fr]
    del uw
    if not (off_vals != 0.0).all():
        nz = off_vals != 0.0
        fl, fr, off_vals = fl[nz], fr[nz], off_vals[nz]
        del nz
    if _pairwise_singular(off_vals):
        return None
    pattern = _pattern_csr(free.size, fl, fr, sparse, diagonal=True)
    order = np.asarray(
        csgraph.reverse_cuthill_mckee(pattern, symmetric_mode=True), dtype=np.intp
    )
    del pattern
    built = _ordered_csc(
        free.size, fl, fr, off_vals, order=order, sparse=sparse,
        request_limit=request_limit,
    )
    del fl, fr, off_vals
    if built is None:
        return None
    csc, envelope, _, request = built
    del built
    linalg: Any = importlib.import_module("scipy.sparse.linalg")
    try:
        factor = linalg.splu(csc, **SPLU)
    except RuntimeError:
        return None
    del csc
    if not _inside_envelope(factor, envelope, free.size):
        return None
    one = np.bincount(labels[:n_first], minlength=count).astype(np.float64)
    two = np.bincount(labels[n_first:], minlength=count).astype(np.float64)
    return DirectSystem(
        factor,
        free[order],
        scale[order],
        (labels[:n_first], labels[n_first:]),
        (one, two),
        envelope,
        request,
        logical_factor_bytes(int(factor.nnz)),
        csc_export_bytes(int(factor.nnz), int(free.size)),
    )


def _balanced(system: DirectSystem, delta: FloatArray, n_first: int) -> Coefficients:
    """The two blocks of ``delta`` with a null vector added per component.

    The multiple equalizes the mean correction of the two blocks within each
    component; its lift is zero in real arithmetic.
    """
    first, second = delta[:n_first], delta[n_first:]
    (one, two), (size_one, size_two) = system.labels, system.sizes
    count = size_one.size
    shift = np.empty((count, delta.shape[1]))
    for j in range(delta.shape[1]):
        mean_one = np.bincount(one, weights=first[:, j], minlength=count) / size_one
        mean_two = np.bincount(two, weights=second[:, j], minlength=count) / size_two
        shift[:, j] = 0.5 * (mean_two - mean_one)
    return first + shift[one], second - shift[two]


def _level_sums(
    residual: FloatArray, prepared: PreparedWeights, columns: IndexArray
) -> FloatArray:
    """The stacked weighted level sums of both blocks for ``columns`` of ``residual``.

    One weighted column is alive at a time, never an ``n``-by-``k`` product or a
    gathered copy of the columns.
    """
    blocks = prepared.grouping.blocks
    stacked = np.empty((sum(b.n_levels for b in blocks), columns.size))
    for k, j in enumerate(columns.tolist()):
        weighted = checked_product(
            prepared.weights[:, None], residual[:, j : j + 1], "weighted product"
        )
        start = 0
        for block in blocks:
            sums = group_sums(weighted, block.codes, block.n_levels)
            stacked[start : start + block.n_levels, k] = sums[:, 0]
            start += block.n_levels
        del weighted
    return stacked


def correction(
    system: DirectSystem,
    residual: FloatArray,
    prepared: PreparedWeights,
    columns: IndexArray,
) -> Coefficients:
    """The balanced direct correction of the coefficients of ``columns``.

    ``residual`` is the candidate's full residual; the correction has one column per
    entry of ``columns``.  Raises ``FloatingPointError`` when a level sum or the
    solution is not finite.
    """
    stacked = _level_sums(residual, prepared, columns)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            delta = _grounded_action(system, stacked)
            n_first = prepared.grouping.blocks[0].n_levels
            balanced = _balanced(system, delta, n_first)
        except FloatingPointError as error:
            raise FloatingPointError(f"direct correction: {error}") from error
    if not all(np.isfinite(part).all() for part in balanced):
        raise FloatingPointError("direct correction: the solution is not finite")
    return balanced


def _grounded_action(system: DirectSystem, stacked: FloatArray) -> FloatArray:
    """Solve stacked weighted level margins in the factor's grounded gauge."""
    rhs = np.asfortranarray(stacked[system.free] * system.scale[:, None])
    solved = np.asarray(system.factor.solve(rhs), dtype=np.float64)
    delta = np.zeros_like(stacked)
    delta[system.free] = solved.reshape(rhs.shape) * system.scale[:, None]
    return delta


def _evaluated(
    values: FloatArray,
    coefficients: Coefficients,
    prepared: PreparedWeights,
    inputs: InputReductions | None,
) -> Point:
    """The candidate of ``coefficients`` and its fresh check."""
    if inputs is None:
        return _acceleration.evaluate_point(values, coefficients, prepared)
    return _acceleration.evaluate_point(values, coefficients, prepared, _inputs=inputs)


REFUSALS = (ArithmeticError, MemoryError, Warning)
"""Refusals of the optional route read as a decline: a range refusal (an
overflowing, invalid or dividing operation, raised by the route's own
``np.errstate``), an allocation refusal, or a warning that the caller's own filters
turned into an exception inside the route."""


@contextmanager
def _own_state() -> Iterator[None]:
    """The optional route's own floating-point state; warning filters untouched.

    Overflow, invalid operations and division raise ``FloatingPointError``, and
    underflow is ignored (a scaled edge or level sum may be subnormal; the
    factor's checks and the fresh check of the candidate decide).  ``np.errstate``
    is context-local, so neither the caller's NumPy state nor another thread's is
    changed, and no NumPy floating-point condition inside the route can surface as
    a ``RuntimeWarning``.  The route never modifies the process-wide warning filters
    (``warnings.catch_warnings`` is not thread-safe): any other warning raised
    inside (a library's deprecation or efficiency warning, say) is emitted as
    Python emits it under the caller's filters, and if those filters turn it into
    an exception it is a refusal (:data:`REFUSALS`), read as a decline, and the
    original recurrence resumes.  (This replaces the suppression of 9ea3b33.)
    """
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        yield


def _factored_or_none(prepared: PreparedWeights) -> DirectSystem | None:
    """:func:`factored` in the route's own state, any refusal read as a decline.

    The route is optional: whatever its setup refuses, the original recurrence
    continues as if it had never been offered, and no frame of the refused setup
    outlives this call.
    """
    try:
        with _own_state():
            return factored(prepared)
    except REFUSALS:
        return None


def _step(
    values: FloatArray,
    prepared: PreparedWeights,
    point: Point,
    active: IndexArray,
    inputs: InputReductions | None,
    *,
    held: list[DirectSystem],
) -> Point | None:
    """One correction at ``point`` and its checked candidate; ``None`` when declined.

    The factor is formed for this correction alone and released before the
    candidate is formed, so it never coexists with the candidate's row arrays.
    """
    system = held.pop() if held else _factored_or_none(prepared)
    if system is None:
        return None
    with _own_state():
        delta = correction(system, point.residual, prepared, active)
        del system  # Release the factor before the candidate's rows are formed.
        current = select_columns(point.coefficients, active)
        updated = replaced_columns(point.coefficients, active, added(current, delta))
        return _evaluated(values, updated, prepared, inputs)


def _offered(
    values: FloatArray,
    prepared: PreparedWeights,
    preserved: list[Progress],
    held: list[DirectSystem],
    *,
    tolerance: float,
    requirement: Requirement | None,
    inputs: InputReductions | None,
) -> Outcome | Progress:
    """The offer at the probe: ``converged`` at the correction, or the probe again.

    One correction is formed at the probe's point.  When its candidate passes the
    fresh check (and the requirement), the call ends ``converged`` there.  Any
    other correction, a refused one included, is discarded: the probe's own
    progress (``preserved``, its only reference) continues, its point,
    recurrence and budgeted work unchanged, so that the rest of the call is the
    original realization.  The offer's work is recorded as optional work.
    """
    probe = preserved.pop()
    check = probe.point.check
    assert check is not None  # a progress point always holds its check
    active = failing(check, tolerance)
    if not active.size:
        active = np.arange(values.shape[1], dtype=np.intp)
    system = held[0]
    levels = sum(b.n_levels for b in prepared.grouping.blocks)
    # Records only, read by no check or route; the native capacity of the factor is
    # not readable from Python and is recorded as unavailable.
    memory = OptionalWorkspace(
        request_estimate=system.request_estimate,
        logical_factor_bytes=system.logical_factor_bytes,
        native_capacity_bytes=None,
        csc_export_bytes=system.csc_export_bytes,
        correction_buffers_bytes=correction_buffers_bytes(
            prepared.n_rows, levels, int(system.free.size), int(active.size)
        ),
    )
    del system
    work = probe.work.optional(2, 2 * prepared.n_blocks, memory=memory)
    try:
        trial = _step(values, prepared, probe.point, active, inputs, held=held)
    except REFUSALS:
        # A refused correction (range, or the allocation of its level sums or
        # candidate) declines the offer.  Leaving this handler drops the
        # traceback, and with it the frame that held the factor.
        held.clear()
        return Progress(probe.point, probe.recurrence, work)
    if trial is None:
        return Progress(probe.point, probe.recurrence, probe.work)
    work = work.optional(0, 0, trial.passes)
    if (
        trial.check is not None
        and trial.check.passing(tolerance).all()
        and _trial_satisfies(trial, requirement)
    ):
        return Outcome(trial, CONVERGED, "", work)
    del trial
    return Progress(probe.point, probe.recurrence, work)


def _trial_satisfies(trial: Point, requirement: Requirement | None) -> bool:
    """The caller's requirement at the optional trial, inside the route's boundary.

    The requirement is asked as the original recurrence asks it (owned read-only
    copies, a boolean answer) under the route's floating-point state and the
    caller's own warning filters.  A range or allocation refusal, or a warning the
    caller's filters turn into an exception (:data:`REFUSALS`), declines the offer,
    so that the original recurrence resumes and asks the requirement at its own
    candidates, as without the route.  A warning the caller's filters let through
    is emitted as at any candidate.  A malformed answer (``ValueError``) or another
    exception of the callback still propagates.
    """
    if requirement is None:
        return True
    try:
        with _own_state():
            return satisfied(trial, requirement)
    except REFUSALS:
        return False


def probed_gradient(
    values: FloatArray,
    prepared: PreparedWeights,
    coefficients: Coefficients,
    *,
    tolerance: float,
    max_sweeps: int,
    requirement: Requirement | None = None,
    _inputs: InputReductions | None = None,
) -> Outcome:
    """The conjugate gradient of the absorber, offered one direct correction.

    The loop of :func:`~powermean.fe.absorb_acceleration.conjugate_gradient`, bit
    for bit, except that once :data:`PROBE_OPERATORS` operators have run without
    finishing, and the probe's sweeps and the correction's two fit within the
    budget, the direct correction is offered (module docstring); its work is
    recorded apart and not charged against ``max_sweeps``.
    """
    inputs = _inputs
    if inputs is not None and (
        _acceleration._start is not _acceleration._INPUT_START
        or _acceleration._iterate is not _acceleration._INPUT_ITERATE
    ):
        inputs = None
    progress = (
        _acceleration._start(
            values,
            prepared,
            coefficients,
            tolerance=tolerance,
            max_sweeps=max_sweeps,
            requirement=requirement,
        )
        if inputs is None
        else _acceleration._start(
            values,
            prepared,
            coefficients,
            tolerance=tolerance,
            max_sweeps=max_sweeps,
            requirement=requirement,
            _inputs=inputs,
        )
    )
    offered = False
    while not isinstance(progress, Outcome):
        if not offered and progress.work.operators >= PROBE_OPERATORS:
            offered = True
            # The offer's sweeps are optional work, recorded apart and never
            # charged: the original realization keeps its whole budget.
            if progress.work.sweeps + 2 <= max_sweeps:
                system = _factored_or_none(prepared)
                if system is not None:
                    preserved, held = [progress], [system]
                    del system, progress
                    progress = _offered(
                        values,
                        prepared,
                        preserved,
                        held,
                        tolerance=tolerance,
                        requirement=requirement,
                        inputs=inputs,
                    )
                    del preserved, held
                    continue
        progress = (
            _acceleration._iterate(
                values,
                prepared,
                progress,
                tolerance=tolerance,
                max_sweeps=max_sweeps,
                requirement=requirement,
            )
            if inputs is None
            else _acceleration._iterate(
                values,
                prepared,
                progress,
                tolerance=tolerance,
                max_sweeps=max_sweeps,
                requirement=requirement,
                _inputs=inputs,
            )
        )
    return progress


__all__ = [
    "MAX_ENVELOPE",
    "MAX_FACTOR_BYTES",
    "MAX_LEVELS",
    "MIN_ROWS",
    "PROBE_OPERATORS",
    "DirectSystem",
    "correction",
    "correction_buffers_bytes",
    "csc_export_bytes",
    "eligible",
    "factored",
    "logical_factor_bytes",
    "max_edges",
    "probed_gradient",
    "superlu_request_estimate",
]
