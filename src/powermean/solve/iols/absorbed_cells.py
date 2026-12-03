"""Fit-owned occupied-cell geometry for two fixed-effect blocks."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from powermean.fe.absorb_direct import MAX_LEVELS, max_edges

_TWO_WAY_DENSE_LIMIT = 262144

def occupied_pairs(left, right, n_left, n_right, *, inverse=False):
    """Return occupied pairs and their row map or counts without key overflow."""
    if n_left * n_right - 1 <= np.iinfo(np.int64).max:
        keys, aux = np.unique(
            left * np.int64(n_right) + right,
            return_inverse=inverse,
            return_counts=not inverse,
        )
        u, v = np.divmod(keys, n_right)
    else:
        pairs, aux = np.unique(
            np.column_stack((left, right)),
            axis=0,
            return_inverse=inverse,
            return_counts=not inverse,
        )
        u, v = pairs.T
    return u, v, aux


@dataclass
class ComponentCells:
    left: np.ndarray
    right: np.ndarray
    occupied: np.ndarray
    packed: np.ndarray


@dataclass
class DisconnectedCells:
    row_cells: np.ndarray
    blocks: tuple[ComponentCells, ...]
    retained_entries: int
    setup_entries: int


@dataclass
class SparseScoreCells:
    row_cells: np.ndarray
    left: np.ndarray
    right: np.ndarray
    labels: np.ndarray


@dataclass
class CellGraph:
    cells: np.ndarray | None
    rank: int
    # None denotes overlapping cycle constraints. Empty arrays denote a forest.
    cycle_edges: tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[()] | None
    dense_cycles: np.ndarray | None = None
    free_right: np.ndarray | None = None
    components: DisconnectedCells | None = None
    sparse_score: SparseScoreCells | None = None

    @classmethod
    def prepare(cls, left, right, n_left, n_right, *, factor_fe=False, sparse_score=False):
        u, v, cells = occupied_pairs(left, right, n_left, n_right, inverse=True)
        v += n_left
        size = n_left + n_right
        graph = sparse.csr_matrix((np.ones(len(u)), (u, v)), shape=(size, size))
        graph = graph + graph.T
        components, labels = csgraph.connected_components(graph, directed=False)
        rank = size - components
        constraints = (
            np.bincount(labels[u], minlength=components) - np.bincount(labels) + 1
        )
        if np.any(constraints > 1):
            if not factor_fe:
                return cls(None, rank, None)
            ncycles = len(u) - rank
            if ncycles <= 8 and len(u) * ncycles <= 1_000_000:
                cycles = _dense_cycles(graph, u, v, ncycles)
                return cls(cells, rank, None, dense_cycles=cycles)
            if n_right <= 128 and n_left * n_right <= _TWO_WAY_DENSE_LIMIT:
                free = np.ones(n_right, dtype=bool)
                free[np.unique(labels[n_left:], return_index=True)[1]] = False
                return cls(None, rank, None, free_right=free)
            if components > 1:
                layout = _disconnected_cells(u, v - n_left, cells, labels, n_left)
                if layout is not None:
                    return cls(None, rank, None, components=layout)
            if (
                sparse_score and size <= MAX_LEVELS
                and len(u) <= max_edges(n_left)
            ):
                try:
                    layout = SparseScoreCells(
                        cells, u.astype(np.int32), v.astype(np.int32), labels
                    )
                    layout.right -= n_left
                except MemoryError:
                    pass
                else:
                    return cls(None, rank, None, sparse_score=layout)
            return cls(None, rank, None)
        if len(u) == rank:
            return cls(cells, rank, ())
        # Root each unicyclic spanning tree at its omitted edge's left endpoint.
        # One traversal gives paths for all components, each path visited once.
        tree = csgraph.minimum_spanning_tree(graph)
        tree = tree + tree.T
        chords = np.flatnonzero(np.asarray(tree[u, v]).ravel() == 0)
        roots = sparse.csr_matrix(
            (np.ones(len(chords)), (u[chords], np.zeros_like(chords))), shape=(size, 1)
        )
        rooted = sparse.bmat([[tree, roots], [roots.T, None]], format="csr")
        _, parent = csgraph.breadth_first_order(rooted, size, directed=False)
        lookup = {
            (int(a), int(b)): j for j, (a, b) in enumerate(zip(u, v, strict=True))
        }
        edges, signs, owners = [], [], []
        for slot, chord in enumerate(chords):
            edges.append(chord)
            signs.append(1.0)
            owners.append(slot)
            node, end = int(v[chord]), int(u[chord])
            while node != end:
                nxt = int(parent[node])
                edges.append(lookup[min(node, nxt), max(node, nxt)])
                signs.append(1.0 if node < nxt else -1.0)
                owners.append(slot)
                node = nxt
        return cls(cells, rank, tuple(map(np.asarray, (edges, signs, owners))))

    def normalized_dual(self, mass):
        """One normalized inverse-mass vector per disjoint cycle."""
        assert self.cycle_edges
        edges, signs, owners = self.cycle_edges
        weights = mass[edges]
        minimum = np.full(owners[-1] + 1, np.inf)
        np.minimum.at(minimum, owners, weights)
        with np.errstate(under="ignore", divide="ignore", invalid="ignore"):
            relative = minimum[owners] / weights
            dual = relative / np.bincount(owners, relative)[owners]
        if not (np.isfinite(dual).all() and np.all(dual > 0)):
            return None
        return signs * dual


def _disconnected_cells(left, right, cells, labels, n_left):
    """Retain packed occupied pairs under a combined dense-workspace screen."""
    left_labels, right_labels = labels[:n_left], labels[n_left:]
    n_components = int(labels.max()) + 1
    n0 = np.bincount(left_labels, minlength=n_components)
    n1 = np.bincount(right_labels, minlength=n_components)
    if n0.min() == 0 or n1.min() == 0 or n1.max() > 128:
        return None
    cross = n0 * n1
    retained = cross.sum() + np.square(n1 - 1).sum() + 2 * (n0.sum() + n1.sum())
    scratch = np.max(2 * cross + 3 * np.square(n1))
    setup = int(retained + scratch + len(left))
    if setup > _TWO_WAY_DENSE_LIMIT:
        return None

    def partition(codes):
        cuts = np.bincount(codes, minlength=n_components).cumsum()[:-1]
        return np.split(np.argsort(codes, kind="stable"), cuts)

    blocks = []
    for g, h, occupied in zip(
        partition(left_labels), partition(right_labels), partition(left_labels[left]),
        strict=True,
    ):
        local_left = np.searchsorted(g, left[occupied])
        local_right = np.searchsorted(h, right[occupied])
        blocks.append(ComponentCells(g, h, occupied, local_left * len(h) + local_right))
    return DisconnectedCells(cells, tuple(blocks), int(retained), setup)


def _dense_cycles(graph, u, v, ncycles):
    """The existing bounded cycle system, assembled once on the retained rows."""
    tree = csgraph.minimum_spanning_tree(graph)
    tree = tree + tree.T
    extra = np.flatnonzero(np.asarray(tree[u, v]).ravel() == 0)
    edge = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(u, v, strict=True))}
    cycles = np.zeros((len(u), ncycles))
    for k, e in enumerate(extra):
        start, end = int(u[e]), int(v[e])
        _, parent = csgraph.breadth_first_order(tree, start, directed=False)
        cycles[e, k] = 1
        node = end
        while node != start:
            nxt = int(parent[node])
            a, b = min(node, nxt), max(node, nxt)
            cycles[edge[a, b], k] = 1 if node == a else -1
            node = nxt
    return cycles
