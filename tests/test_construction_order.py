"""The exact basis costs the same whatever the order of the FE terms (PERFC).

With the block of most levels last (``ot + dt + pair``) the producer's row kernel
spent most of a fit eliminating each new later pivot at once from every later row
that held it: 4.5 million entry updates for 20,250 rows against 0.4 million with
``pair`` first, for final rows of a few thousand entries.  Without a work budget
the kernel now brings a later row up to date only when it reads it.  The reduced
row echelon form of the rows read so far is unique, so the rows, the echelon and
every fit are the same, bit for bit, in the formula's own order.

The fits below also check that the order of the terms changes no reported number
beyond rounding (1e-12 relative to the scale of each quantity), nor the status,
the warnings, the sample or the selected root.
"""

import contextlib
import itertools
import sys
import warnings
from collections import Counter
from collections.abc import Iterator
from importlib.util import find_spec
from types import FrameType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

import powermean as pm
from powermean.errors import ConvergenceError, ExistenceError
from powermean.fe import certificate_basis as cb
from powermean.fe.connectivity import components
from powermean.fe.groups import Grouping, encode_blocks
from powermean.interface import fe_dispatch
from powermean.model.variance import NB2Variance
from powermean.results.result import Result
from powermean.testing import threeway_data

type _Blocks = dict[str, npt.NDArray[np.int64]]

# The Python row kernel is the subject of the kernel and work tests below; the
# default runs the compiled kernel where it is installed (R36), so those fits name
# the Python kernel, and the replay tests run under both.
_PYTHON: dict[str, Any] = {
    "solver_options": {"absorbed_options": {"basis_backend": "python"}}
}
_COMPILED = find_spec(cb.NATIVE_ECHELON_MODULE_NAME) is not None
type _Kernel = tuple[npt.NDArray[np.intp], dict[int, Any], int, cb.Echelon]


def _gravity(
    rng: np.random.Generator,
    countries: int,
    dates: int,
    *,
    drop: float = 0.0,
    fourth: bool = False,
    repeat: bool = False,
) -> _Blocks:
    """Exporter-date, importer-date and pair blocks, some cells dropped or repeated."""
    o, d = np.meshgrid(np.arange(countries), np.arange(countries), indexing="ij")
    off = o != d
    o, d = o[off], d[off]
    t = np.tile(np.arange(dates), o.size)
    o, d = np.repeat(o, dates), np.repeat(d, dates)
    keep = rng.random(o.size) >= drop
    rows = np.flatnonzero(keep)
    if repeat:
        rows = np.sort(np.concatenate([rows, rng.choice(rows, rows.size // 4)]))
    blocks = {
        "pair": (o * countries + d)[rows],
        "ot": (o * dates + t)[rows],
        "dt": (d * dates + t)[rows],
    }
    if fourth:
        blocks["k"] = rng.integers(0, 3, rows.size)
    return blocks


def _grouping(blocks: _Blocks, order: tuple[str, ...]) -> Grouping:
    return encode_blocks({name: [f"{name}{v}" for v in blocks[name]] for name in order})


def _kernel_input(
    grouping: Grouping, *, every_row: bool = False
) -> tuple[tuple[npt.NDArray[np.intp], ...], int]:
    """The producer's input: each distinct row's E columns (or every row's)."""
    parts = components(grouping.blocks)
    columns = cb._columns(grouping, cb._references(grouping, parts))
    rows = (
        np.arange(grouping.n_rows, dtype=np.intp)
        if every_row
        else cb._first_rows(grouping)
    )
    mapped = tuple(
        column[block.codes[rows]]
        for column, block in zip(columns, grouping.blocks, strict=True)
    )
    return mapped, int(columns[0].size)


def _values(found: _Kernel) -> tuple[bytes, dict[int, dict[int, object]], cb.Echelon]:
    """The kernel's results as exact values (work aside): first rows, tails, echelon."""
    first_of, tails, _work, echelon = found
    exact = {p: dict(sorted(row.items())) for p, row in sorted(tails.items())}
    return first_of.tobytes(), exact, echelon


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_deferred_kernel_returns_the_eager_rows_in_every_order(seed: int) -> None:
    rng = np.random.default_rng(seed)
    checked = 0
    designs = [
        _gravity(rng, 4, 3),
        _gravity(rng, 6, 3, drop=0.3),
        _gravity(rng, 5, 2, drop=0.2, fourth=True),
        _gravity(rng, 5, 3, drop=0.1, repeat=True),
    ]
    for blocks in designs:
        for order in itertools.permutations(blocks):
            grouping = _grouping(blocks, order)
            for every_row in (False, True):
                mapped, count = _kernel_input(grouping, every_row=every_row)
                for audit in (False, True):
                    deferred = cb._deferred_rows(mapped, count, audit=audit)
                    eager = cb._operational_rows(mapped, count, 10**15, audit=audit)
                    routed = cb._operational_rows(mapped, count, None, audit=audit)
                    if eager is False:
                        assert deferred is False
                        assert routed is False
                        continue
                    assert eager is not None
                    assert deferred is not False
                    assert routed is not False
                    assert routed is not None
                    assert _values(deferred) == _values(eager)
                    assert _values(routed) == _values(eager)
                    checked += int(bool(eager[1]))
    assert checked >= 100


def test_a_head_level_without_a_row_declines_in_both_kernels() -> None:
    blocks = _gravity(np.random.default_rng(5), 5, 3)
    mapped, count = _kernel_input(_grouping(blocks, ("ot", "dt", "pair")))
    head = mapped[0]
    keep = head != 0
    cut = tuple(column[keep] for column in mapped)
    assert cb._deferred_rows(cut, count, audit=True) is False
    assert cb._operational_rows(cut, count, 10**15, audit=True) is False


def test_a_late_large_block_costs_the_kernel_what_it_costs_first() -> None:
    blocks = _gravity(np.random.default_rng(0), 20, 5)
    work: dict[tuple[str, ...], tuple[int, int]] = {}
    for order in (
        ("pair", "ot", "dt"),
        ("ot", "dt", "pair"),
        ("dt", "ot", "pair"),
        ("ot", "pair", "dt"),
    ):
        mapped, count = _kernel_input(_grouping(blocks, order))
        deferred = cb._operational_rows(mapped, count, None)
        eager = cb._operational_rows(mapped, count, 10**15)
        assert deferred is not None
        assert deferred is not False
        assert eager is not None
        assert eager is not False
        work[order] = (deferred[2], eager[2])
    first = work[("pair", "ot", "dt")]
    for deferred_work, _ in work.values():
        assert deferred_work <= 1.5 * first[0]
    # For scale: the eager loop's fill on the same rows, with pair last.
    assert work[("ot", "dt", "pair")][1] >= 4 * first[1]


def _reordered(formula: str, order: tuple[int, ...]) -> str:
    slopes, terms = formula.split("|")
    names = [t.strip() for t in terms.split("+")]
    return f"{slopes}| {' + '.join(names[i] for i in order)}"


@contextlib.contextmanager
def _producer_kernel() -> Iterator[dict[str, list[int]]]:
    """The producer's kernel passes: their work, and eager row updates inside them."""
    kernel, eager = cb._operational_rows.__code__, cb._new_tail.__code__
    found: dict[str, list[int]] = {"work": [], "eager": [0]}
    previous = sys.getprofile()

    def profile(frame: FrameType, event: str, arg: object) -> None:
        caller = frame.f_back.f_code if frame.f_back else None
        if (
            event == "call"
            and frame.f_code is eager
            and frame.f_back is not None
            and frame.f_back.f_code is kernel
            and frame.f_back.f_back is not None
            and frame.f_back.f_back.f_code.co_name == "_operational_echelon"
        ):
            found["eager"][0] += 1
        if (
            event == "return"
            and frame.f_code is kernel
            and caller is not None
            and caller.co_name == "_operational_echelon"
            and type(arg) is tuple
        ):
            found["work"].append(int(arg[2]))

    sys.setprofile(profile)
    try:
        yield found
    finally:
        sys.setprofile(previous)


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("tau", [2.1, 1.0])
def test_a_fit_with_the_large_block_last_takes_no_eager_fill(tau: float) -> None:
    data = threeway_data("wz2", countries=20, years=5)
    work: dict[tuple[int, ...], list[int]] = {}
    for order in ((0, 1, 2), (1, 2, 0)):
        with _producer_kernel() as found:
            fit = pm.fit(
                _reordered(data.formula, order),
                data.frame,
                omega=1.0,
                tau=tau,
                cluster="pair",
                **_PYTHON,
            )
        assert fit.success, fit.provenance.status
        assert fit.provenance.status == "converged"
        assert fit.certificate is None
        assert found["eager"] == [0]
        assert found["work"]
        work[order] = found["work"]
    assert max(work[(1, 2, 0)]) <= 2 * max(work[(0, 1, 2)])


def _arrays(fit: Result) -> list[npt.NDArray[np.uint64]]:
    # Each value converted on its own type: pandas-stubs 3 types a list that mixes
    # Series and DataFrame as OpsMixin, which has no to_numpy.
    found = [
        fit.coef().to_numpy(),
        fit.vcov().to_numpy(),
        fit.se().to_numpy(),
        fit.predict().to_numpy(),
        *(effects.to_numpy() for effects in fit.fixef().values()),
    ]
    return [np.ascontiguousarray(v).view(np.uint64) for v in found]


def _row_effects(fit: Result, frame: pd.DataFrame) -> npt.NDArray[np.float64]:
    """Each row's sum of its fixed effects: the effects in any normalization."""
    total = np.zeros(len(frame))
    for name, values in fit.fixef().items():
        parts = name.split("^")
        keys = (
            frame[parts[0]].tolist()
            if len(parts) == 1
            else list(zip(*(frame[p].tolist() for p in parts), strict=True))
        )
        level = dict(
            zip(values.index.tolist(), values.to_numpy().tolist(), strict=True)
        )
        total += np.array([level.get(key, np.nan) for key in keys])
    return total


def _record(fit: Result, frame: pd.DataFrame, caught: list[Any]) -> dict[str, Any]:
    predict: pd.Series[float] = fit.predict()
    return {
        "meta": (
            fit.provenance.status,
            fit.provenance.level,
            fit.provenance.certified,
            tuple(fit.coef().index),
            tuple(predict.index),
            tuple(sorted(fit.fixef())),
            tuple(
                (name, tuple(values.index))
                for name, values in sorted(fit.fixef().items())
            ),
            tuple(sorted((w.category.__name__, str(w.message)) for w in caught)),
        ),
        "coef": fit.coef().to_numpy(),
        "vcov": fit.vcov().to_numpy(),
        "se": fit.se().to_numpy(),
        "predict": predict.to_numpy(),
        "effects": _row_effects(fit, frame),
    }


def _gap(found: npt.NDArray[np.float64], expected: npt.NDArray[np.float64]) -> float:
    """``max |found - expected|`` relative to the scale ``max |expected|``."""
    assert found.shape == expected.shape
    same = np.isnan(found) == np.isnan(expected)
    assert same.all()
    finite = ~np.isnan(expected)
    if not finite.any():
        return 0.0
    scale = max(float(np.max(np.abs(expected[finite]))), np.finfo(float).tiny)
    return float(np.max(np.abs(found[finite] - expected[finite]))) / scale


def _fits(
    formula: str, frame: pd.DataFrame, orders: list[tuple[int, ...]], **options: Any
) -> list[dict[str, Any]]:
    """One record per order of the terms; a refusal is recorded by its type.

    The text of a refusal names the status at which the last attempt stopped, which
    depends on rounding and so on the platform and on the order of the blocks (the
    tau 2.1 panel with zeros stops on ``line_search_failure`` in all six orders on
    Linux x86-64; on macOS arm64 one of the orders tested stops on
    ``factorization_failure``). The refusal itself does not depend on the order.
    """
    found: list[dict[str, Any]] = []
    for order in orders:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fit = pm.fit(_reordered(formula, order), frame, **options)
            except (ExistenceError, ConvergenceError) as error:
                found.append({
                    "meta": (type(error).__name__,),
                    "status": error.status,
                    "last_state": error.last_state,
                })
                continue
        found.append(_record(fit, frame, caught))
    return found


def _agree(records: list[dict[str, Any]], bound: float) -> None:
    """The same status, warnings, sample and names; numbers within ``bound``."""
    reference = records[0]
    for record in records[1:]:
        assert record["meta"] == reference["meta"]
        for key in ("coef", "vcov", "se", "predict", "effects"):
            if key in reference:
                assert _gap(record[key], reference[key]) <= bound, key


# Orders of the three terms: all six, or four (each term first once, one reversal).
_ALL: list[tuple[int, ...]] = list(itertools.permutations(range(3)))
_CYCLES: list[tuple[int, ...]] = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
# The bounds hold the gaps measured on the review base, where the construction is
# the same (scratch_perfc/gaps.py): root fits agree to a few ulps; a convex fit
# stops its iterations at a point within its tolerance, which depends on the order
# of the blocks (up to 2e-11 for Gamma here, 5e-11 for the NB2 row effects).
_ROOT, _CONVEX = 1e-12, 1e-9


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize(
    ("omega", "options", "orders", "bound"),
    [
        (1.0, {"tau": 2.1}, _ALL, _ROOT),
        (1.0, {"tau": 1.0}, _ALL, _CONVEX),
        (0.5, {"tau": 2.1}, _CYCLES, _ROOT),
        (1.0, {"tau": 1.5}, _CYCLES, _CONVEX),
        (1.0, {"tau": 2.0}, _CYCLES, _CONVEX),
        (1.0, {"tau": 0.5}, _CYCLES, _ROOT),
        (1.0, {"variance": NB2Variance(0.5)}, _CYCLES, _CONVEX),
    ],
)
def test_a_three_way_fit_does_not_depend_on_the_order_of_its_terms(
    omega: float, options: dict[str, Any], orders: list[tuple[int, ...]], bound: float
) -> None:
    data = threeway_data("wz2", countries=10, years=4)
    records = _fits(
        data.formula, data.frame, orders, omega=omega, cluster="pair", **options
    )
    assert "coef" in records[0]
    _agree(records, bound)


def _zero_panel(seed: int, countries: int, dates: int) -> pd.DataFrame:
    """A gravity panel with 10% zeros, a fifth of its cells dropped, singletons."""
    rng = np.random.default_rng(seed)
    pair = np.repeat(np.arange(countries * countries), dates)
    t = np.tile(np.arange(dates), countries * countries)
    ot = (pair // countries) * dates + t
    dt = (pair % countries) * dates + t
    x = rng.normal(size=pair.size)
    eta = 0.3 + 0.25 * x + 0.4 * rng.normal(size=countries * countries)[pair]
    eta += 0.3 * rng.normal(size=countries * dates)[ot]
    eta += 0.3 * rng.normal(size=countries * dates)[dt]
    y = rng.gamma(3.0, np.exp(eta) / 3.0) * (rng.random(pair.size) >= 0.1)
    keep = rng.random(pair.size) >= 0.2
    frame = pd.DataFrame({"y": y, "x": x, "pair": pair, "ot": ot, "dt": dt})
    return frame[keep].reset_index(drop=True)


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize(
    ("tau", "bound"), [(1.0, _CONVEX), (2.0, _CONVEX), (2.1, _ROOT)]
)
def test_zeros_singletons_and_gaps_do_not_depend_on_the_order(
    tau: float, bound: float
) -> None:
    frame = _zero_panel(3, 10, 4)
    _agree(
        _fits(
            "y ~ x | pair + ot + dt", frame, _CYCLES, omega=1.0, tau=tau, cluster="pair"
        ),
        bound,
    )


@pytest.mark.parametrize(("tau", "bound"), [(1.0, _CONVEX), (2.1, _ROOT)])
def test_one_and_two_way_fits_do_not_depend_on_the_order(
    tau: float, bound: float
) -> None:
    frame = _zero_panel(4, 9, 4)
    frame = frame[frame.y > 0]
    _agree(
        _fits("y ~ x | pair + ot", frame, [(0, 1), (1, 0)], omega=1.0, tau=tau), bound
    )
    _agree(_fits("y ~ x | ot", frame, [(0,)], omega=1.0, tau=tau), bound)


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("tau", [1.0, 2.1])
def test_cancelled_and_mixed_fits_do_not_depend_on_the_order(tau: float) -> None:
    data = threeway_data("wz2", countries=10, years=4)
    # Postfit calibration has its own stopping rule. Request accuracy below
    # this test's 1e-12 point comparison across different sweep orders.
    records = _fits(
        data.formula,
        data.frame,
        _CYCLES,
        omega=1.0,
        tau=tau,
        cancel="pair",
        cluster="pair",
        solver_options={"absorbed_options": {"profile_tol": 2e-13}},
    )
    assert "coef" in records[0]
    _agree(records, _ROOT)


def _roots_design() -> pd.DataFrame:
    """The #23 multiple-root rows, crossed with two more blocks."""
    x = np.array([-3.0, 1.0, 2.0, -0.1, 0.1] * 8)
    y = np.array([1e-8, 100.0, 1e-8, 0.1, 50.0] * 8)
    rows = np.arange(x.size)
    return pd.DataFrame(
        {
            "y": y,
            "x": x,
            "g": np.repeat(np.arange(16), [3, 2] * 8),
            "h": rows % 4,
            "k": (rows // 5) % 3,
        }
    )


@pytest.mark.parametrize("tau", [2.5, 0.5, 1.5])
@pytest.mark.parametrize("cancel", [None, "g"])
@pytest.mark.parametrize("certification", ["full", "convergence"])
def test_the_selected_root_does_not_depend_on_the_order(
    tau: float, cancel: str | None, certification: str
) -> None:
    # Every order selects the same root (to a few ulps).  The joint covariance of
    # these extreme rows (y of 1e-8 beside 100) is ill-conditioned: 1e-10 apart
    # across the orders at tau 2.5, on the review base as here.
    options: dict[str, Any] = {
        "omega": 1.0, "tau": tau, "cluster": "g", "ssc": "none",
        "certification": certification,
    }
    if cancel is not None:
        options["cancel"] = cancel
    records = _fits("y ~ x | g + h + k", _roots_design(), _ALL, **options)
    assert "coef" in records[0]
    # 1e-10, not _ROOT: the absorbed root iteration (R73) rounds in an
    # order-dependent way (2.9e-12 at tau 2.5), inside the 1e-7 tolerance (R36).
    for record in records[1:]:
        assert _gap(record["coef"], records[0]["coef"]) <= 1e-10
    _agree(records, _CONVEX)


# ---------------------------------------------------------------- the producer's replay


@contextlib.contextmanager
def _kernel_passes() -> Iterator[Counter[tuple[str, bool]]]:
    """The row kernel's runs by caller and ``audit`` flag, from call events.

    Also counted, under ``("canonical", False)`` and ``("generic", False)``: the
    canonical construction and the generic audit's row reductions.
    """
    code = cb._operational_rows.__code__
    canonical, generic = cb.certificate_basis.__code__, cb._reduced.__code__
    passes: Counter[tuple[str, bool]] = Counter()
    previous = sys.getprofile()

    def profile(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is code:
            caller = frame.f_back.f_code.co_name if frame.f_back else ""
            passes[(caller, bool(frame.f_locals.get("audit", False)))] += 1
        elif event == "call" and frame.f_code is canonical:
            passes[("canonical", False)] += 1
        elif event == "call" and frame.f_code is generic:
            passes[("generic", False)] += 1

    sys.setprofile(profile)
    try:
        yield passes
    finally:
        sys.setprofile(previous)


def _witness_fit(frame: pd.DataFrame, formula: str, backend: str) -> Result:
    """The reviewer's call: omega 1, tau 2.1, expected bread, pair cluster, no SSC."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pm.fit(
            formula,
            frame,
            certification="full",
            omega=1.0,
            tau=2.1,
            bread="expected",
            cluster="pair",
            ssc="none",
            solver_options={"absorbed_options": {"basis_backend": backend}},
        )


@pytest.mark.parametrize("backend", ["python", "auto"])
@pytest.mark.parametrize("failing", [1, 2])
def test_an_allocation_failure_in_a_replay_key_keeps_the_uncached_route(
    monkeypatch: pytest.MonkeyPatch, failing: int, backend: str
) -> None:
    # #70 observation (a): the first key is the producer's store, the second the
    # audit's lookup.  Either fails once; the fit keeps the producer's basis and
    # the audit runs its own pass of the rows, never the generic replay.  The
    # compiled producer (the default where installed) keeps its pass the same way.
    data = threeway_data("wz2", countries=12, years=4)
    reference = _witness_fit(data.frame, data.formula, backend)
    key, calls = cb._replay_key, [0]

    def failing_key(mapped: tuple[npt.NDArray[np.intp], ...], count: int) -> Any:
        calls[0] += 1
        if calls[0] == failing:
            raise MemoryError
        return key(mapped, count)

    monkeypatch.setattr(cb, "_replay_key", failing_key)
    with _kernel_passes() as passes:
        fit = _witness_fit(data.frame, data.formula, backend)
    assert calls[0] >= failing
    assert fit.provenance.certified
    assert passes[("canonical", False)] == 0
    assert passes[("generic", False)] == 0
    compiled = backend == "auto" and _COMPILED
    assert passes[("_operational_echelon", True)] == (0 if compiled else 1)
    assert passes[("_audit_echelon", True)] == 1
    for found, expected in zip(_arrays(fit), _arrays(reference), strict=True):
        np.testing.assert_array_equal(found, expected)


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_repeated_code_rows_take_the_producer_pass(backend: str) -> None:
    # #70 observation (b): the producer reduces the distinct rows, the audit every
    # row; the replay is kept under the audit's input, so it is used.
    data = threeway_data("wz2", countries=12, years=4)
    frame = pd.concat([data.frame, data.frame], ignore_index=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fe_dispatch, "producer_replay", contextlib.nullcontext)
        reference = _witness_fit(frame, data.formula, backend)
    with _kernel_passes() as passes:
        fit = _witness_fit(frame, data.formula, backend)
    assert fit.provenance.certified
    compiled = backend == "auto" and _COMPILED
    assert passes[("_operational_echelon", True)] == (0 if compiled else 1)
    assert passes[("_audit_echelon", True)] == 0
    for found, expected in zip(_arrays(fit), _arrays(reference), strict=True):
        np.testing.assert_array_equal(found, expected)


def test_the_kernel_on_every_row_is_the_kernel_on_the_distinct_rows() -> None:
    blocks = _gravity(np.random.default_rng(9), 6, 3, drop=0.2, repeat=True)
    for order in itertools.permutations(blocks):
        grouping = _grouping(blocks, order)
        first = cb._first_rows(grouping)
        assert first.size < grouping.n_rows
        distinct = cb._operational_rows(*_kernel_input(grouping), None, audit=True)
        every = cb._operational_rows(
            *_kernel_input(grouping, every_row=True), None, audit=True
        )
        assert distinct is not False
        assert distinct is not None
        assert every is not False
        assert every is not None
        assert every[0].tobytes() == first[distinct[0]].tobytes()
        assert _values(every)[1:] == _values(distinct)[1:]


@pytest.mark.parametrize("budget", [0, 1])
def test_a_new_anchor_is_charged_to_the_budget(budget: int) -> None:
    # #70 observation (c): 100 anchors and 200 entry updates, past any small budget.
    head = np.arange(100, dtype=np.intp)
    others = (np.full(100, 100, dtype=np.intp), np.full(100, 101, dtype=np.intp))
    assert cb._anchored_rank(head, others, budget) is None
    assert cb._anchored_rank(head, others, 10**6) == 100
