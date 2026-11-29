"""Native modular proposals must match Python pivots, tail order and work exactly."""

import subprocess
import sys
from copy import deepcopy
from textwrap import dedent

import numpy as np
import pytest

from powermean.solve import support_gamma_native as native
from powermean.solve.support_gamma_repair import _PRIME, _select


def _rows(seed, width, count):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        columns = rng.choice(
            width, size=int(rng.integers(1, min(width, 10))), replace=False
        )
        row = {}
        for column in columns:
            value = int(rng.integers(-8, 9))
            # Includes arbitrary-precision signed integers and modular zeros.
            if rng.random() < 0.3:
                value *= (1 << 1138) + 13
            if rng.random() < 0.15:
                value *= _PRIME
            row[int(column)] = value
        rows.append(row)
    return rows


@pytest.fixture
def compiled():
    module = pytest.importorskip("powermean._native.basis._echelon_cpp")
    assert hasattr(module, "GammaSelector")
    found = native.selector(80, 4096, 1 << 20)
    assert found is not None
    return found


@pytest.mark.parametrize("seed", [1, 71, 801])
def test_compiled_selection_preserves_every_exact_pivot_tail_and_work(seed, compiled):
    expected, actual = {}, {}
    for row in _rows(seed, 80, 180):
        before = deepcopy(row)
        pivot, work = _select(row, expected)
        found = compiled.select(row)
        assert found is not None
        other, observed, tail = found
        if other is not None:
            actual[other] = tail
        assert (other, observed) == (pivot, work)
        assert list(actual.items()) == list(expected.items())
        assert row == before


def test_seed_restores_the_existing_python_forest_with_its_order(compiled):
    rows = _rows(71, 80, 170)
    expected = {}
    for row in rows[:25]:
        _select(row, expected)
    actual = deepcopy(expected)
    assert compiled.seed(actual)
    for row in rows[25:]:
        pivot, work = _select(row, expected)
        found = compiled.select(row)
        assert found is not None
        other, observed, tail = found
        if other is not None:
            actual[other] = tail
        assert (other, observed) == (pivot, work)
        assert list(actual.items()) == list(expected.items())


@pytest.mark.parametrize("entries", [0, 2, 4096])
def test_cache_declines_and_chart_releases_preserve_the_python_answer(
    entries, compiled
):
    del compiled  # Native availability, not this fixture's dimensions/state.
    context = native.SelectionContext(40, entries, 1 << 20, _select)
    expected, actual = {}, {}
    for index, row in enumerate(_rows(15, 40, 100)):
        if index % 9 == 0:
            context.release()
        assert context.select(row, actual) == _select(row, expected)
        assert list(actual.items()) == list(expected.items())
    context.release()
    assert context._native is None


def test_budget_decline_does_not_import_or_change_the_python_path(monkeypatch):
    def unexpected_import(name):
        raise AssertionError(name)

    monkeypatch.setattr(native.importlib, "import_module", unexpected_import)
    required = 20 * 40 + 8 * 4096 + 1024
    assert native.selector(40, 4096, required - 1) is None
    context = native.SelectionContext(40, 4096, 0, _select)
    expected, actual = {}, {}
    for row in _rows(14, 40, 100):
        assert context.select(row, actual) == _select(row, expected)
        assert list(actual.items()) == list(expected.items())


def test_missing_native_feature_is_an_optional_decline(monkeypatch):
    monkeypatch.setattr(native.importlib, "import_module", lambda _name: object())
    assert native.selector(40, 4096, 1 << 20) is None


def test_failed_native_call_replays_that_row_on_unchanged_python_tails(monkeypatch):
    class Failure:
        bytes_reserved = 20 * 40 + 8 * 4096 + 1024

        def seed(self, _tails):
            return True

        def select(self, _row):
            raise MemoryError("optional allocation")

    monkeypatch.setattr(native, "selector", lambda *_args: Failure())
    context = native.SelectionContext(40, 4096, 1 << 20, _select)
    expected, actual = {}, {}
    for row in _rows(111, 40, 100):
        assert context.select(row, actual) == _select(row, expected)
        assert list(actual.items()) == list(expected.items())
    assert context._native is None


@pytest.mark.parametrize(
    "bad", [((80, 1),), ((2, 1), (2, 1)), ((2, 1), (3,)), ((2, 1), (3, object()))]
)
def test_failed_seed_is_transactional_and_allows_clean_reuse(compiled, bad):
    # The second donor can fail after an earlier donor has been filled. Only
    # touch the first donor afterwards: this detects partial commit safely even
    # on the old extension, without reading its uninitialized second donor.
    try:
        accepted = compiled.seed({0: ((2, 1),), 1: bad})
    except (TypeError, RuntimeError):
        accepted = False
    assert not accepted
    expected = {}
    pivot, work = _select({0: 1}, expected)
    assert compiled.select({0: 1}) == (pivot, work, expected[pivot])
    assert compiled.seed({0: ((2, 1),)})
    assert compiled.select({0: 1}) == (2, 4, ())


@pytest.mark.parametrize("bad", [{1: 1, 80: 1}, {1: 1, 2: object()}])
def test_partial_row_decline_or_exception_clears_sparse_scratch(compiled, bad):
    try:
        answer = compiled.select(bad)
    except TypeError:
        answer = None
    assert answer is None
    expected = {}
    for row in ({1: 1, 3: 1}, {1: 1, 4: 1}, {1: 1, 3: -1, 4: 2}):
        pivot, work = _select(row, expected)
        result = compiled.select(row)
        assert result == (pivot, work, None if pivot is None else expected[pivot])


def test_capacity_decline_clears_sparse_scratch_for_direct_reuse(compiled):
    cache = type(compiled)(4, 0, 100000)
    assert cache.select({0: 1, 1: 1}) is None
    assert cache.select({0: 1}) == (0, 2, ())


@pytest.mark.parametrize("missing", ["select", "bytes_reserved"])
def test_incomplete_native_instance_declines(monkeypatch, missing):
    class Incomplete:
        bytes_reserved = 20 * 40 + 8 * 4096 + 1024

        def seed(self, _tails):
            return True

        def select(self, _row):
            return None

    delattr(Incomplete, missing)
    module = type("Module", (), {"GammaSelector": lambda *_args: Incomplete()})()
    monkeypatch.setattr(native.importlib, "import_module", lambda _name: module)
    assert native.selector(40, 4096, 1 << 20) is None


@pytest.mark.parametrize("offer", [(0, 1, None), (0,), (0, 1, ())])
def test_malformed_offer_replays_before_mutating_python_tails(monkeypatch, offer):
    class Malformed:
        def seed(self, _tails):
            return True

        def select(self, _row):
            return offer

    monkeypatch.setattr(native, "selector", lambda *_args: Malformed())
    expected = {0: ((1, 1),)}
    actual = deepcopy(expected)
    context = native.SelectionContext(40, 4096, 1 << 20, _select)
    row = {0: 1, 2: 1}
    assert context.select(row, actual) == _select(row, expected)
    assert list(actual.items()) == list(expected.items())
    assert context._native is None


def test_bookkeeping_allocation_failure_precedes_python_forest_commit(monkeypatch):
    class Offer:
        def seed(self, _tails):
            return True

        def select(self, _row):
            return 0, 5, ((1, 1),)

    monkeypatch.setattr(native, "selector", lambda *_args: Offer())
    original = native._row_bytes
    calls = 0

    def charge(row):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise MemoryError("optional Python accounting")
        return original(row)

    monkeypatch.setattr(native, "_row_bytes", charge)
    expected, actual = {}, {}
    context = native.SelectionContext(40, 4096, 1 << 20, _select)
    row = {0: 1, 1: 1}
    assert context.select(row, actual) == _select(row, expected)
    assert list(actual.items()) == list(expected.items())
    assert context._native is None


@pytest.mark.parametrize(
    "mode",
    [
        "select_key",
        "select_value",
        "seed_key",
        "seed_column",
        "seed_value",
        "seed_tail",
    ],
)
def test_compiled_selector_declines_callbacks_without_running_them(mode, compiled):
    # A borrowed dict entry can disappear during __index__ or __mod__. Exercise
    # hostile Python callbacks in a child so an old native build cannot kill pytest.
    del compiled
    program = dedent(
        """
        import sys
        from powermean._native.basis._echelon_cpp import GammaSelector

        mode = sys.argv[1]
        source = {}
        callbacks = []

        def mutate():
            callbacks.append(True)
            source.clear()

        class Index:
            def __init__(self, value):
                self.value = value

            def __hash__(self):
                return self.value

            def __index__(self):
                mutate()
                return self.value

        class Value:
            def __mod__(self, other):
                mutate()
                return 3

        class Tail(tuple):
            def __iter__(self):
                mutate()
                return super().__iter__()

        cache = GammaSelector(10, 64, 1 << 20)
        if mode.startswith('select'):
            source[2] = 1
            if mode == 'select_key':
                source[Index(0)] = Value()
            else:
                source[0] = Value()
            assert cache.select(source) is None
        else:
            source[0] = ((9, 1),)
            if mode == 'seed_key':
                source[Index(1)] = tuple((j, 5) for j in range(2, 9))
            elif mode == 'seed_column':
                source[1] = ((Index(2), 5),)
            elif mode == 'seed_value':
                source[1] = ((2, Index(5)),)
            else:
                source[1] = Tail(((2, 5),))
            assert cache.seed(source) is False
        assert not callbacks
        # Both a partially ingested row and a partially seeded forest roll back.
        assert cache.select({0: 1}) == (0, 2, ())
        assert cache.seed({0: ((2, 1),)})
        assert cache.select({0: 1}) == (2, 4, ())
        print('safe decline and reuse')
        """
    )
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", program, mode],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert "safe decline and reuse" in result.stdout
