"""The direct two-block correction of the absorber (PM-023, sparse weak graphs)."""

import hashlib
import importlib
import sys
import threading
import warnings
import weakref
from types import FrameType
from typing import Any

import numpy as np
import pytest

from powermean.fe import absorb_acceleration, absorb_direct
from powermean.fe.absorb import AbsorptionResult, AbsorptionState, absorb
from powermean.fe.absorb_acceleration import OptionalWorkspace, Point
from powermean.fe.absorb_numeric import (
    InputReductions,
    PreparedWeights,
    fresh_check,
    prepare_weights,
)
from powermean.fe.groups import Grouping, encode_blocks
from powermean.model.variance import FloatArray

COLUMNS = ("a", "b", "c")
Ring = tuple[Grouping, PreparedWeights, FloatArray]


def _ring(
    countries: int,
    neighbors: int,
    dates: int,
    *,
    rings: int = 1,
    seed: int = 0,
    zeros: bool = False,
) -> Ring:
    """Rings of origins trading with their next destinations: a weak level graph."""
    origin = np.repeat(np.arange(countries), neighbors)
    dest = (origin + np.tile(np.arange(1, neighbors + 1), countries)) % countries
    origin, dest = np.repeat(origin, dates), np.repeat(dest, dates)
    origin = np.concatenate([origin + r * countries for r in range(rings)])
    dest = np.concatenate([dest + r * countries for r in range(rings)])
    rng = np.random.default_rng(seed)
    n = origin.size
    weights = rng.gamma(2.0, 1.0, n)
    if zeros:
        weights[rng.random(n) < 0.2] = 0.0
        weights[: countries * neighbors * dates : dates] = 1.0  # positive totals
    grouping = encode_blocks([origin, dest], names=("o", "d"))
    prepared = prepare_weights(grouping, weights)
    values = rng.standard_normal((n, 3)) + (origin % 7)[:, None] * 0.3
    return grouping, prepared, values


def _exact(
    grouping: Grouping, prepared: PreparedWeights, values: FloatArray
) -> FloatArray:
    """The weighted projection by a dense minimum-norm least-squares solve."""
    first, second = grouping.blocks
    n = grouping.n_rows
    design = np.zeros((n, first.n_levels + second.n_levels))
    design[np.arange(n), first.codes] = 1.0
    design[np.arange(n), first.n_levels + second.codes] = 1.0
    root = np.sqrt(prepared.weights)[:, None]
    solution = np.linalg.lstsq(design * root, values * root, rcond=None)[0]
    found: FloatArray = values - design @ solution
    return found


def _absorbed(
    prepared: PreparedWeights,
    values: FloatArray,
    *,
    tolerance: float = 2e-11,
    max_sweeps: int = 20000,
    state: AbsorptionState | None = None,
) -> AbsorptionResult:
    return absorb(
        values,
        prepared,
        COLUMNS,
        tolerance=tolerance,
        max_sweeps=max_sweeps,
        acceleration=True,
        state=state,
    )


def _original(
    monkeypatch: pytest.MonkeyPatch, prepared: PreparedWeights, values: FloatArray
) -> AbsorptionResult:
    with monkeypatch.context() as patch:
        patch.setattr(absorb_direct, "MIN_ROWS", 10**12)
        return _absorbed(prepared, values)


def _same(left: AbsorptionResult, right: AbsorptionResult) -> None:
    assert left.status == right.status
    assert np.array_equal(left.residual, right.residual)
    for a, b in zip(left.state.coefficients, right.state.coefficients, strict=True):
        assert np.array_equal(a, b)
    counts = ("sweeps", "visits", "operators", "diagnostic_passes")
    assert [getattr(left, c) for c in counts] == [getattr(right, c) for c in counts]


@pytest.mark.parametrize(
    ("rings", "zeros"), [(1, False), (2, False), (1, True)], ids=["one", "two", "zero"]
)
def test_correction_reaches_the_exact_projection(
    monkeypatch: pytest.MonkeyPatch, rings: int, zeros: bool
) -> None:
    grouping, prepared, values = _ring(1200 // rings, 4, 2, rings=rings, zeros=zeros)
    assert grouping.n_rows >= absorb_direct.MIN_ROWS
    result = _absorbed(prepared, values)
    assert result.converged
    assert result.maximum is not None
    assert result.maximum <= 2e-11
    assert result.operators == absorb_direct.PROBE_OPERATORS
    assert fresh_check(result.residual, prepared).maximum == result.maximum
    np.testing.assert_allclose(
        result.residual, _exact(grouping, prepared, values), rtol=0, atol=1e-9
    )
    original = _original(monkeypatch, prepared, values)
    assert original.converged
    assert original.operators > result.operators
    # The group means bound neither candidate pointwise on a weak graph: the
    # original recurrence stops farther from the exact projection than the
    # direct correction does.
    np.testing.assert_allclose(result.residual, original.residual, rtol=0, atol=1e-7)


def test_converging_within_the_probe_is_the_original_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(3)
    n = 6000
    first, second = rng.integers(0, 40, n), rng.integers(0, 30, n)
    grouping = encode_blocks([first, second], names=("o", "d"))
    prepared = prepare_weights(grouping, rng.gamma(2.0, 1.0, n))
    values = rng.standard_normal((n, 3))
    result = _absorbed(prepared, values)
    assert result.converged
    assert result.operators < absorb_direct.PROBE_OPERATORS
    _same(result, _original(monkeypatch, prepared, values))


def test_declined_system_is_the_original_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, prepared, values = _ring(1200, 4, 2)
    monkeypatch.setattr(absorb_direct, "MAX_ENVELOPE", 0)
    declined = _absorbed(prepared, values)
    assert declined.converged
    _same(declined, _original(monkeypatch, prepared, values))


@pytest.mark.parametrize(
    ("max_sweeps", "status", "sweeps", "optional"),
    [(17, "budget", 16, 0), (18, "converged", 16, 2), (20, "converged", 16, 2)],
)
def test_budget_is_reserved_before_each_correction(
    max_sweeps: int, status: str, sweeps: int, optional: int
) -> None:
    # The correction (two optional sweeps) is offered when the probe's sweeps and
    # its own fit within the budget; its work is recorded apart and not charged
    # (round 2 of discussion_r4715490476).
    _, prepared, values = _ring(1200, 4, 2)
    result = _absorbed(prepared, values, max_sweeps=max_sweeps)
    assert result.status == status
    assert (result.sweeps, result.operators) == (sweeps, 8)
    assert result.optional_sweeps == optional


def test_warm_state_and_new_weights() -> None:
    grouping, prepared, values = _ring(1200, 4, 2, seed=5)
    first = _absorbed(prepared, values, tolerance=1e-4)
    weights = np.random.default_rng(6).gamma(3.0, 1.0, grouping.n_rows)
    changed = prepare_weights(grouping, weights)
    result = _absorbed(changed, values, state=first.state)
    assert result.converged
    np.testing.assert_allclose(
        result.residual, _exact(grouping, changed, values), rtol=0, atol=1e-9
    )


def test_factor_stays_inside_the_ordered_envelope() -> None:
    grouping, prepared, _ = _ring(1200, 4, 2, rings=2)
    system = absorb_direct.factored(prepared)
    assert system is not None
    n_free = sum(block.n_levels for block in grouping.blocks) - 2  # one per component
    assert system.free.size == n_free
    assert system.factor.L.nnz <= system.envelope + n_free
    assert system.factor.U.nnz <= system.envelope + n_free
    assert np.array_equal(system.factor.perm_c, np.arange(n_free))
    assert np.array_equal(system.factor.perm_r, np.arange(n_free))


def test_single_column_requirement_is_satisfied_and_three_blocks_declined() -> None:
    grouping, prepared, values = _ring(1200, 4, 2)
    assert absorb_direct.eligible(prepared)
    exact = _exact(grouping, prepared, values[:, :1])

    def rebuilds(coefficients: tuple[FloatArray, ...]) -> bool:
        lifted = (
            coefficients[0][grouping.blocks[0].codes]
            + coefficients[1][grouping.blocks[1].codes]
        )
        return bool(np.max(np.abs((values[:, :1] - lifted) - exact)) <= 1e-10)

    result = absorb(
        values[:, :1],
        prepared,
        ("a",),
        tolerance=1e-2,
        max_sweeps=20000,
        acceleration=True,
        requirement=rebuilds,
    )
    assert result.converged
    assert result.operators == absorb_direct.PROBE_OPERATORS
    assert rebuilds(result.state.coefficients)
    blocks = [grouping.blocks[0].codes, grouping.blocks[1].codes]
    three = encode_blocks(
        [*blocks, np.arange(grouping.n_rows) % 3], names=("o", "d", "t")
    )
    assert not absorb_direct.eligible(prepare_weights(three, prepared.weights))


def test_tiled_edge_assembly_and_recurrence_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(absorb_direct, "EDGE_TILE", 257)
    grouping, prepared, values = _ring(1200, 4, 2, rings=2, zeros=True)
    seen_live: list[bool] = []
    orig_eval = absorb_direct._evaluated

    def spy_eval(
        vals: FloatArray,
        coefs: tuple[FloatArray, ...],
        prep: PreparedWeights,
        inputs: InputReductions | None,
    ) -> Point:
        frame: FrameType | None = sys._getframe(1)
        while frame is not None:
            if frame.f_code.co_name == "probed_gradient":
                seen_live.append("progress" in frame.f_locals)
            if frame.f_code.co_name == "_step":
                seen_live.append("system" in frame.f_locals)
            frame = frame.f_back
        return orig_eval(vals, coefs, prep, inputs)

    monkeypatch.setattr(absorb_direct, "_evaluated", spy_eval)
    result = _absorbed(prepared, values)
    assert result.converged
    assert seen_live == [False, False]
    np.testing.assert_allclose(
        result.residual, _exact(grouping, prepared, values), rtol=0, atol=1e-9
    )


# ---------------------------------------------------------------------------
# Codex review of PR #46 (2026-11-27): the witnesses of each finding.


def _cycle_plus(
    edges: list[tuple[int, int]], weights: list[float]
) -> tuple[PreparedWeights, FloatArray]:
    """The 4096-row repeated 16-by-16 unit-weight cycle plus one small component.

    Origin ``g`` trades with destinations ``g`` and ``g + 1 mod 16``, each edge on
    128 unit-weight rows; ``edges`` (on levels 16 and above of both blocks) carry
    ``weights``, one row each, and a zero response.
    """
    g = np.arange(16)
    origin = np.repeat(np.concatenate([g, g]), 128)
    dest = np.repeat(np.concatenate([g, (g + 1) % 16]), 128)
    extra = np.array(edges, dtype=np.intp).reshape(-1, 2) + 16
    origin = np.concatenate([origin, extra[:, 0]])
    dest = np.concatenate([dest, extra[:, 1]])
    rows = np.concatenate([np.ones(4096), np.asarray(weights, dtype=np.float64)])
    values = np.zeros((origin.size, 1))
    values[:4096, 0] = np.random.default_rng(0).standard_normal(4096)
    grouping = encode_blocks([origin, dest], names=("o", "d"))
    return prepare_weights(grouping, rows), values


def _single(
    prepared: PreparedWeights, values: FloatArray, max_sweeps: int = 20000
) -> AbsorptionResult:
    return absorb(
        values,
        prepared,
        ("a",),
        tolerance=2e-11,
        max_sweeps=max_sweeps,
        acceleration=True,
    )


def _single_original(
    monkeypatch: pytest.MonkeyPatch,
    prepared: PreparedWeights,
    values: FloatArray,
    max_sweeps: int = 20000,
) -> AbsorptionResult:
    with monkeypatch.context() as patch:
        patch.setattr(absorb_direct, "MIN_ROWS", 10**12)
        return _single(prepared, values, max_sweeps)


def test_strict_underflow_in_the_setup_declines_to_the_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # discussion_r4715490488: a zero-response three-edge component with normal
    # weights [9, tiny, 9] scales its tiny edge below the normal range.
    prepared, values = _cycle_plus(
        [(0, 0), (0, 1), (1, 1)], [9.0, float(np.finfo(float).tiny), 9.0]
    )
    with np.errstate(under="raise"):
        original = _single_original(monkeypatch, prepared, values)
        assert original.converged
        assert (original.sweeps, original.operators) == (18, 9)
        result = _single(prepared, values)
    _same(result, original)


def test_refused_correction_declines_and_releases_the_factor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # discussion_r4715490488: an allocation refusal of the correction's level sums
    # (fault-injected) declines the offer; the factor does not outlive it.
    _, prepared, values = _ring(1200, 4, 2)
    systems: list[weakref.ref[absorb_direct.DirectSystem]] = []
    factored = absorb_direct.factored

    def recorded(prep: PreparedWeights) -> absorb_direct.DirectSystem | None:
        system = factored(prep)
        assert system is not None
        systems.append(weakref.ref(system))
        return system

    def refused(*_: object) -> FloatArray:
        raise MemoryError("injected: level sums")

    alive_after: list[bool] = []
    evaluate = absorb_acceleration.evaluate_point

    def spy(*args: object, **kwargs: object) -> Point:
        if systems:
            alive_after.append(systems[0]() is not None)
        return evaluate(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(absorb_direct, "factored", recorded)
    monkeypatch.setattr(absorb_direct, "_level_sums", refused)
    monkeypatch.setattr(absorb_acceleration, "evaluate_point", spy)
    result = _absorbed(prepared, values)
    assert result.converged
    assert len(systems) == 1
    assert alive_after
    assert not any(alive_after)


def test_unique_edges_are_bounded_before_the_graph_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # discussion_r4715490485, scaled down: a complete 64-by-64 component with zero
    # response beside the slow 16-by-16 cycle; 4096 unique edges against an
    # envelope cap of 512.  The reviewer's complete 4096-by-4096 component is the
    # same graph at 16,777,216 edges and the cap of 2**20.
    complete = [(a, b) for a in range(64) for b in range(64)]
    prepared, values = _cycle_plus(complete, [1.0] * len(complete))
    original = _single_original(monkeypatch, prepared, values)
    monkeypatch.setattr(absorb_direct, "MAX_ENVELOPE", 512)
    monkeypatch.setattr(absorb_direct, "EDGE_TILE", 1024)

    def unbuilt(*_: object, **__: object) -> None:
        pytest.fail("the graph of a system with too many edges was built")

    monkeypatch.setattr(absorb_direct, "_pattern_csr", unbuilt)
    assert absorb_direct.factored(prepared) is None
    _same(_single(prepared, values), original)
    monkeypatch.undo()
    # The reviewer's graph: 4096 first-block levels of the complete component and
    # 16 of the cycle, 16,777,216 + 32 unique edges.
    assert 4096 * 4096 + 32 > absorb_direct.max_edges(4096 + 16) == (1 << 20) + 4112


def test_edge_cap_admits_the_sparse_weak_graphs() -> None:
    # PM-023 scaled down: ring graphs of 625 and 1200 origins with 10 and 4
    # neighbours keep their edges far below the cap and are still factored.
    for countries, neighbors in ((625, 10), (1200, 4)):
        grouping, prepared, _ = _ring(countries, neighbors, 4096 // countries + 1)
        edges = countries * neighbors
        assert edges < absorb_direct.max_edges(grouping.blocks[0].n_levels) // 100
        assert absorb_direct.factored(prepared) is not None


def _five_edges(weight: float) -> PreparedWeights:
    """The reviewer's five-edge component: ``[1, w, 1, w, 4]`` on a path."""
    edges = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]
    grouping = encode_blocks(
        [np.array([a for a, _ in edges]), np.array([b for _, b in edges])],
        names=("o", "d"),
    )
    return prepare_weights(grouping, [1.0, weight, 1.0, weight, 4.0])


def test_zero_rounded_schur_diagonal_is_declined_before_factorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # discussion_r4715490483: weights [1, 2**-60, 1, 2**-60, 4], right level 2
    # held; free coordinates ordered [3, 0, 4, 1, 2]; a scaled edge rounds to 1.
    linalg = importlib.import_module("scipy.sparse.linalg")
    splu = linalg.splu
    calls: list[int] = []

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return splu(*args, **kwargs)

    monkeypatch.setattr(linalg, "splu", counted)
    assert absorb_direct.factored(_five_edges(2.0**-60)) is None
    assert not calls


def test_factor_that_pivoted_off_the_diagonal_is_declined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # discussion_r4715490483: without the screen, SuperLU returns the row order
    # [0, 3, 1, 2, 4] and U.nnz 9 > envelope + dimension 8; the factor is declined.
    linalg = importlib.import_module("scipy.sparse.linalg")
    splu = linalg.splu
    seen: list[tuple[list[int], int, int]] = []

    def observed(matrix: Any, **kwargs: object) -> Any:
        factor = splu(matrix, **kwargs)
        seen.append((factor.perm_r.tolist(), factor.U.nnz, matrix.shape[0]))
        return factor

    monkeypatch.setattr(
        absorb_direct, "_pairwise_singular", lambda _: False, raising=False
    )
    monkeypatch.setattr(linalg, "splu", observed)
    assert absorb_direct.factored(_five_edges(2.0**-60)) is None
    assert seen == [([0, 3, 1, 2, 4], 9, 5)]


def test_pivoting_witness_beside_the_cycle_is_the_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # discussion_r4715490483 on an eligible call: the five-edge component beside
    # the 4096-row cycle declines, and the absorber is the original bit for bit.
    edges = [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]
    for weight in (2.0**-60, 2.0**-120):
        prepared, values = _cycle_plus(edges, [1.0, weight, 1.0, weight, 4.0])
        assert absorb_direct.factored(prepared) is None
        original = _single_original(monkeypatch, prepared, values)
        _same(_single(prepared, values), original)


def _worsened(shift: float) -> Any:
    """A correction whose first block is moved by ``shift`` (an injected fault)."""
    correction = absorb_direct.correction

    def worse(*args: Any, **kwargs: Any) -> tuple[FloatArray, ...]:
        first, second = correction(*args, **kwargs)
        return first + shift, second

    return worse


@pytest.mark.parametrize("max_sweeps", [18, 20, 22, 20000])
def test_rejected_correction_keeps_the_original_recurrence(
    monkeypatch: pytest.MonkeyPatch, max_sweeps: int
) -> None:
    # discussion_r4715490476: the 4096-row 16-by-16 cycle at tol 2e-11, whose
    # original recurrence converges at its ninth operator (18 sweeps), offered a
    # correction worse than the probe (fresh maximum about 1.12345, injected).
    prepared, values = _cycle_plus([], [])
    original = _single_original(monkeypatch, prepared, values, max_sweeps)
    assert original.converged
    assert (original.sweeps, original.operators) == (18, 9)
    offers: list[int] = []
    offered = absorb_direct.factored

    def counted(prep: PreparedWeights) -> absorb_direct.DirectSystem | None:
        offers.append(1)
        return offered(prep)

    monkeypatch.setattr(absorb_direct, "factored", counted)
    monkeypatch.setattr(absorb_direct, "correction", _worsened(1.12345))
    result = _single(prepared, values, max_sweeps)
    assert result.converged
    assert np.array_equal(result.residual, original.residual)
    for a, b in zip(
        result.state.coefficients, original.state.coefficients, strict=True
    ):
        assert np.array_equal(a, b)
    assert result.operators == 9
    assert offers == [1]
    _same(result, original)
    assert (result.optional_sweeps, result.optional_visits) == (2, 4)


@pytest.mark.parametrize("max_sweeps", [20, 22, 24, 26, 20000])
def test_correction_that_improves_without_passing_is_discarded(
    monkeypatch: pytest.MonkeyPatch, max_sweeps: int
) -> None:
    # Round 2 of discussion_r4715490476 (VERIFY-SPARSE half update): a correction
    # that improves on the probe without passing (half the solve) restarted the
    # gradient from its point, which on the cycle ended up to 1.7e11 times worse
    # than the original at the same budget.  It is discarded: the probe's
    # recurrence, alive through the offer, continues to the original's point.
    prepared, values = _cycle_plus([], [])
    original = _single_original(monkeypatch, prepared, values, max_sweeps)
    probes: list[weakref.ref[object]] = []
    alive: list[bool] = []
    offered = absorb_direct._offered
    evaluated = absorb_direct._evaluated
    correction = absorb_direct.correction

    def spy_offer(*args: Any, **kwargs: Any) -> Any:
        probes.append(weakref.ref(args[2][0].recurrence))
        return offered(*args, **kwargs)

    def spy_eval(*args: Any) -> Point:
        alive.append(probes[0]() is not None)
        return evaluated(*args)

    def half(*args: Any, **kwargs: Any) -> tuple[FloatArray, ...]:
        return tuple(0.5 * part for part in correction(*args, **kwargs))

    monkeypatch.setattr(absorb_direct, "_offered", spy_offer)
    monkeypatch.setattr(absorb_direct, "_evaluated", spy_eval)
    monkeypatch.setattr(absorb_direct, "correction", half)
    result = _single(prepared, values, max_sweeps)
    assert alive == [True]
    assert result.status == original.status == "converged"
    _same(result, original)
    assert result.optional_sweeps == 2


ERROR_STATES = [
    pytest.param({key: mode}, id=f"{key}-{mode}")
    for key in ("under", "over", "invalid", "divide")
    for mode in ("raise", "warn")
]


@pytest.mark.parametrize("state", ERROR_STATES)
def test_optional_route_ignores_the_callers_error_state(
    monkeypatch: pytest.MonkeyPatch, state: dict[str, str]
) -> None:
    # Round 2 of discussion_r4715490488 (repro46d_warn.py): under a caller's strict
    # error state, with warnings as errors, the route is declined or taken exactly
    # as under the default state; the original recurrence keeps the caller's state.
    tiny = float(np.finfo(float).tiny)
    witness = _cycle_plus([(0, 0), (0, 1), (1, 1)], [9.0, tiny, 9.0])
    _, ring_prepared, ring_values = _ring(1200, 4, 2)
    ring = (ring_prepared, ring_values[:, :1])
    default = [_single(*witness), _single(*ring)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(**state):  # type: ignore[arg-type]
            original = _single_original(monkeypatch, *witness)
            found = [_single(*witness), _single(*ring)]
    _same(found[0], original)
    _same(found[0], default[0])
    _same(found[1], default[1])
    assert found[1].operators == absorb_direct.PROBE_OPERATORS


def test_request_estimate_is_checked_before_factorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Round 2 of discussion_r4715490483: the routing estimate of SuperLU's request
    # is compared before SuperLU allocates; with the allowance at zero nothing is
    # factored.
    _, prepared, _ = _ring(1200, 4, 2)
    linalg = importlib.import_module("scipy.sparse.linalg")
    splu = linalg.splu
    calls: list[int] = []

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return splu(*args, **kwargs)

    monkeypatch.setattr(linalg, "splu", counted)
    monkeypatch.setattr(absorb_direct, "MAX_FACTOR_BYTES", 0, raising=False)
    assert absorb_direct.factored(prepared) is None
    assert not calls


def _chain(rng: np.random.Generator, kind: int) -> PreparedWeights:
    """The verifier's near-singular components (w46_pivot_e2.py)."""
    m = int(rng.integers(2, 12))
    edges: list[tuple[int, int]] = []
    weights: list[float] = []
    if kind == 0:
        for i in range(m):
            edges += [(i, i), (i, i + 1)]
            weights += [1.0, 2.0 ** -float(rng.integers(20, 70))]
        edges.append((m, m + 1))
        weights.append(float(rng.choice([1.0, 4.0, 1e3])))
    elif kind == 1:
        for i in range(m):
            edges += [(i, i), (i, i + 1)]
            weights += list(2.0 ** rng.integers(-80, 2, 2).astype(float))
    elif kind == 2:
        for i in range(m):
            edges += [(i, i), (i, (i + 1) % m)]
            weights += [1.0, 2.0 ** -float(rng.integers(25, 60))]
        edges.append((0, m))
        weights.append(2.0 ** -float(rng.integers(0, 60)))
    else:
        a, b = int(rng.integers(2, 8)), int(rng.integers(2, 8))
        pairs = {
            (int(rng.integers(0, a)), int(rng.integers(0, b))) for _ in range(a * b)
        }
        pairs |= {(i, i % b) for i in range(a)} | {(j % a, j) for j in range(b)}
        edges = sorted(pairs)
        weights = list(2.0 ** rng.integers(-60, 3, len(edges)).astype(float))
    grouping = encode_blocks(
        [np.array([e[0] for e in edges]), np.array([e[1] for e in edges])],
        names=("o", "d"),
    )
    return prepare_weights(grouping, weights)


def test_exported_factors_lie_inside_the_pivoted_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pivoting or not, each exported side (factor.L, factor.U counts) of SuperLU's
    # factor holds at most the envelope of the squared pattern plus the dimension
    # (George and Ng, on the mathematical factor; not a statement on SuperLU's
    # native buffers); pivoted factors are still declined after the factorization.
    linalg = importlib.import_module("scipy.sparse.linalg")
    splu = linalg.splu
    ordered = absorb_direct._ordered_csc
    bounds: list[int] = []
    factors: list[tuple[bool, int, int]] = []

    def observed_order(*args: Any, **kwargs: Any) -> Any:
        built = ordered(*args, **kwargs)
        if built is not None:
            bounds.append(built[2] + args[0])
        return built

    def observed(matrix: Any, **kwargs: object) -> Any:
        factor = splu(matrix, **kwargs)
        natural = np.arange(matrix.shape[0])
        pivoted = not np.array_equal(factor.perm_r, natural)
        factors.append((pivoted, factor.L.nnz, factor.U.nnz))
        return factor

    monkeypatch.setattr(absorb_direct, "_ordered_csc", observed_order)
    monkeypatch.setattr(linalg, "splu", observed)
    rng = np.random.default_rng(1)
    pivoted = 0
    for trial in range(1200):
        bounds.clear()
        factors.clear()
        system = absorb_direct.factored(_chain(rng, trial % 4))
        if not factors:
            continue
        (was_pivoted, l_nnz, u_nnz), bound = factors[0], bounds[0]
        assert max(l_nnz, u_nnz) <= bound
        if was_pivoted:
            pivoted += 1
            assert system is None
    assert pivoted > 50


def _cycle(size: int) -> tuple[PreparedWeights, FloatArray]:
    """The reviewer's unit cycle: edges (i, i), (i, i + 1 mod size), 128 rows each."""
    g = np.arange(size)
    origin = np.repeat(np.stack([g, g], axis=1).ravel(), 128)
    dest = np.repeat(np.stack([g, (g + 1) % size], axis=1).ravel(), 128)
    values = np.random.default_rng(0).normal(size=origin.size)[:, None]
    grouping = encode_blocks([origin, dest], names=("o", "d"))
    return prepare_weights(grouping, np.ones(origin.size)), values


def _unchanged(*args: Any, **kwargs: Any) -> tuple[FloatArray, ...]:
    """An injected direct update that changes nothing (after a real factor)."""
    return tuple(
        np.zeros_like(part) for part in absorb_direct_correction(*args, **kwargs)
    )


absorb_direct_correction = absorb_direct.correction


def test_rejected_offer_never_changes_the_status_at_any_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reviewer comment 7218530268 on PR 46. The 18x18 unit cycle, tolerance 2e-11,
    # an unchanged direct update after real factor construction.  At 20 sweeps the
    # original converges at 20 sweeps and 10 operators (maximum 3.98e-15) and
    # f11c7b8 returned budget at 9 operators (3.2e-3).  At every budget the call
    # is now the original.
    prepared, values = _cycle(18)
    assert prepared.n_rows == 4608
    original = _single_original(monkeypatch, prepared, values, 20)
    assert original.converged
    assert (original.sweeps, original.operators) == (20, 10)
    assert original.maximum is not None
    assert original.maximum < 1e-14
    monkeypatch.setattr(absorb_direct, "correction", _unchanged)
    for budget in [*range(1, 41), 20000]:
        expected = _single_original(monkeypatch, prepared, values, budget)
        found = _single(prepared, values, budget)
        _same(found, expected)
        assert found.optional_sweeps == (2 if budget >= 18 else 0)


def test_rejected_offer_on_rings_is_the_original_at_every_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, prepared, values = _ring(625, 10, 1)
    values = values[:, :1]
    monkeypatch.setattr(absorb_direct, "correction", _unchanged)
    original = _single_original(monkeypatch, prepared, values)
    assert original.converged
    for budget in [
        *range(14, 60),
        original.sweeps - 1,
        original.sweeps,
        original.sweeps + 1,
        20000,
    ]:
        _same(
            _single(prepared, values, budget),
            _single_original(monkeypatch, prepared, values, budget),
        )


def test_superlu_request_estimate_on_the_target_shape() -> None:
    # Reviewer comment 7219335725 on PR 46. On the frozen 500k draw each factor gets a
    # 12,499-coordinate CSC with 137,479 entries; SuperLU's first request for its
    # four buffers alone is 30 * 137,479 * 24 = 98,984,880 bytes.  The routing
    # estimate includes that initial capacity and stays within the allowance.
    request = absorb_direct.superlu_request_estimate(137_479, 12_499, 1_141_593)
    assert request >= 30 * 137_479 * 24 + absorb_direct.SUPERLU_FIXED_BYTES
    assert request <= absorb_direct.MAX_FACTOR_BYTES
    # A factor estimated to outgrow the initial capacity is charged a regrowth.
    grown = absorb_direct.superlu_request_estimate(1_000, 1_000, 10_000_000)
    assert grown >= 24 * int(2.5 * 10_001_000)
    _, prepared, _ = _ring(2000, 10, 1)
    assert absorb_direct.factored(prepared) is not None


@pytest.mark.parametrize(
    "category",
    [DeprecationWarning, PendingDeprecationWarning, FutureWarning, UserWarning],
)
def test_library_warning_in_the_route_follows_the_callers_filters(
    monkeypatch: pytest.MonkeyPatch, category: type[Warning]
) -> None:
    # Round 4: the route never changes the warning filters.  A library warning
    # raised while the factor is built is emitted under the caller's filters; when
    # they make it an exception, the offer is declined and the original resumes.
    _, prepared, values = _ring(1200, 4, 2)
    original = _original(monkeypatch, prepared, values)
    pattern = absorb_direct._pattern_csr

    def warned(*args: Any, **kwargs: Any) -> Any:
        warnings.warn("injected library warning", category, stacklevel=1)
        return pattern(*args, **kwargs)

    monkeypatch.setattr(absorb_direct, "_pattern_csr", warned)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        taken = _absorbed(prepared, values)
    assert seen
    assert {w.category for w in seen} == {category}
    assert taken.operators == absorb_direct.PROBE_OPERATORS
    assert taken.optional_sweeps == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        declined = _absorbed(prepared, values)
    _same(declined, original)


@pytest.mark.parametrize("state", ["ignore", "warn"])
def test_floating_point_condition_in_the_route_declines_without_a_warning(
    monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    # A real NumPy overflow inside the route is a FloatingPointError under the
    # route's own state, whatever the caller's state: a decline, never a bare
    # RuntimeWarning that escapes.
    _, prepared, values = _ring(1200, 4, 2)
    original = _original(monkeypatch, prepared, values)
    pattern = absorb_direct._pattern_csr

    def overflows(*args: Any, **kwargs: Any) -> Any:
        np.array([1e308]) * np.array([10.0])
        return pattern(*args, **kwargs)

    monkeypatch.setattr(absorb_direct, "_pattern_csr", overflows)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with np.errstate(over=state):  # type: ignore[arg-type]
            found = _absorbed(prepared, values)
    assert not seen
    _same(found, original)


def test_route_leaves_the_warning_filters_of_overlapping_calls_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reviewer comment 7221128699 on PR 46: two calls in two threads, each paused
    # inside the route; A finishes first, then B.  The caller's UserWarning-as-error
    # rule must hold before, during and after, with and without the route.
    prepared, values = _cycle(18)
    pattern = absorb_direct._pattern_csr
    entered = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]
    names = {"A": 0, "B": 1}

    def paused(*args: Any, **kwargs: Any) -> Any:
        k = names[threading.current_thread().name]
        entered[k].set()
        release[k].wait(10)
        return pattern(*args, **kwargs)

    def caller_rule_holds() -> bool:
        try:
            warnings.warn("caller only", UserWarning, stacklevel=1)
        except UserWarning:
            return True
        return False

    for route in (True, False):
        for event in (*entered, *release):
            event.clear()
        results: dict[str, AbsorptionResult] = {}
        with monkeypatch.context() as patch:
            patch.setattr(absorb_direct, "_pattern_csr", paused)
            if not route:
                patch.setattr(absorb_direct, "MIN_ROWS", 10**12)
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                before = list(warnings.filters)
                assert caller_rule_holds()

                def run(name: str, into: dict[str, AbsorptionResult] = results) -> None:
                    into[name] = _single(prepared, values, 20)

                threads = [
                    threading.Thread(target=run, args=(n,), name=n) for n in "AB"
                ]
                threads[0].start()
                if route:
                    assert entered[0].wait(10)
                threads[1].start()
                if route:
                    assert entered[1].wait(10)
                assert caller_rule_holds()
                assert list(warnings.filters) == before
                release[0].set()
                threads[0].join(10)
                assert caller_rule_holds()
                release[1].set()
                threads[1].join(10)
                assert caller_rule_holds()
                assert list(warnings.filters) == before
        expected = (16, 8, 2) if route else (20, 10, 0)
        assert sorted(results) == ["A", "B"]
        for found in results.values():
            assert found.converged
            assert (found.sweeps, found.operators, found.optional_sweeps) == expected


def _required(
    prepared: PreparedWeights,
    values: FloatArray,
    requirement: Any,
    max_sweeps: int = 20,
) -> AbsorptionResult:
    return absorb(
        values,
        prepared,
        ("a",),
        tolerance=2e-11,
        max_sweeps=max_sweeps,
        acceleration=True,
        requirement=requirement,
    )


def _at_trial(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """A flag that is set while the optional trial's requirement is asked."""
    flag = [False]
    satisfied = absorb_acceleration.satisfied

    def flagged(*args: Any) -> bool:
        flag[0] = True
        try:
            return satisfied(*args)
        finally:
            flag[0] = False

    monkeypatch.setattr(absorb_direct, "satisfied", flagged)
    return flag


@pytest.mark.parametrize("category", [RuntimeWarning, UserWarning])
def test_requirement_warning_at_the_trial_declines_the_offer(
    monkeypatch: pytest.MonkeyPatch, category: type[Warning]
) -> None:
    # Reviewer comment 7220335518 on PR 46: the 18x18 cycle, tolerance 2e-11,
    # 20 sweeps and a valid single-column requirement.  A warning the requirement
    # raises only at the optional trial left the absorber under warnings-as-errors;
    # it now declines the offer and the original converges at 20 sweeps and 10
    # operators (3.98e-15) with the offer's 2 optional sweeps recorded.
    prepared, values = _cycle(18)
    stamps: list[str] = []

    def plain(coefficients: tuple[FloatArray, ...]) -> bool:
        stamps.append(
            hashlib.sha256(b"".join(a.tobytes() for a in coefficients)).hexdigest()
        )
        return True

    with monkeypatch.context() as patch:
        patch.setattr(absorb_direct, "MIN_ROWS", 10**12)
        original = _required(prepared, values, plain)
    assert (original.status, original.sweeps, original.operators) == (
        "converged",
        20,
        10,
    )
    taken = _required(prepared, values, plain)
    assert (taken.sweeps, taken.operators, taken.optional_sweeps) == (16, 8, 2)
    flag = _at_trial(monkeypatch)

    def warns_at_trial(coefficients: tuple[FloatArray, ...]) -> bool:
        if flag[0]:
            warnings.warn("requirement at the trial", category, stacklevel=1)
        return plain(coefficients)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        declined = _required(prepared, values, warns_at_trial)
    _same(declined, original)
    assert declined.maximum is not None
    assert declined.maximum < 1e-14
    assert declined.optional_sweeps == 2


def test_requirement_warning_at_original_candidates_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The original recurrence's own callback behavior: a requirement that warns at
    # every candidate raises under warnings-as-errors, with or without the route.
    prepared, values = _cycle(18)

    def always_warns(_: tuple[FloatArray, ...]) -> bool:
        warnings.warn("requirement", RuntimeWarning, stacklevel=1)
        return True

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeWarning, match="requirement"):
            _required(prepared, values, always_warns, 20000)
        with monkeypatch.context() as patch:
            patch.setattr(absorb_direct, "MIN_ROWS", 10**12)
            with pytest.raises(RuntimeWarning, match="requirement"):
                _required(prepared, values, always_warns, 20000)


def test_offer_workspace_is_recorded_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reviewer comments 7221721326 and 7223154294 on PR 46: the request estimate,
    # the factor's logical entries (native capacity unavailable, not presented as
    # the native allocation), the CSC export and a selected-buffer subtotal of the
    # correction's scratch are recorded apart (records, not checks); without an
    # offer nothing is recorded.
    _, prepared, values = _ring(1200, 4, 2)
    system = absorb_direct.factored(prepared)
    assert system is not None
    n_free = system.free.size
    nnz = int(system.factor.nnz)
    assert system.logical_factor_bytes == absorb_direct.logical_factor_bytes(nnz)
    assert system.logical_factor_bytes == 12 * nnz
    assert system.csc_export_bytes == absorb_direct.csc_export_bytes(nnz, n_free)
    assert system.csc_export_bytes == 12 * nnz + 8 * (n_free + 1)
    result = _absorbed(prepared, values)
    record = result.optional_workspace
    assert isinstance(record, OptionalWorkspace)
    assert record.request_estimate == system.request_estimate
    assert record.request_estimate <= absorb_direct.MAX_FACTOR_BYTES
    assert record.logical_factor_bytes == system.logical_factor_bytes
    assert record.native_capacity_bytes is None
    assert record.csc_export_bytes == system.csc_export_bytes
    levels = sum(block.n_levels for block in prepared.grouping.blocks)
    subtotal = absorb_direct.correction_buffers_bytes(
        prepared.n_rows, levels, n_free, 3
    )
    assert subtotal == 8 * (prepared.n_rows + 2 * (levels + n_free) * 3)
    assert record.correction_buffers_bytes == subtotal
    assert _original(monkeypatch, prepared, values).optional_workspace is None


def test_workspace_record_names_what_it_counts() -> None:
    # Reviewer comment 7223154294 on PR 46: the documented meaning of each record
    # field, so that logical entries are not read as the native allocation and the
    # scratch subtotal is not read as the correction's peak.
    doc = OptionalWorkspace.__doc__ or ""
    assert "Not the native allocation" in doc
    assert "``None``: unavailable" in doc
    assert "selected-buffer subtotal" in doc
    assert "not its peak" in doc
    assert "not a peak" in (absorb_direct.correction_buffers_bytes.__doc__ or "")
    assert "not of its native allocation" in (
        absorb_direct.logical_factor_bytes.__doc__ or ""
    )
