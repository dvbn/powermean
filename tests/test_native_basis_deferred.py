"""The compiled basis kernel runs the deferred reduction of the Python kernel.

NATIVEBASIS.

The Python row kernel brings a later row up to date only when it reads it
(``certificate_basis._deferred_rows``, PERFC); the compiled kernel kept the eager
elimination, crossed its work limit when the block of most levels is written last
and declined to the canonical construction.  It now runs the same deferred
reduction by default: the same exact rows, echelon and first rows as the Python
kernels in every order of the blocks, the work count of the Python loop of the same
reduction, and a decline exactly when that count exceeds the budget.  The eager
loop stays available (``deferred=False``) with the eager loop's work count.

The entry points accept exact types only (a tuple of ``numpy.ndarray`` of a signed
integer dtype, ``int`` counts, ``bool`` switches) and copy their input before the
loop runs without the GIL: no Python code runs while the kernel reads the input.
"""

import itertools
import sys
import threading
import warnings
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from test_construction_order import _gravity, _grouping, _kernel_input, _reordered

import powermean as pm
from powermean.fe import certificate_basis as cb
from powermean.inference import absorbed_block_hc, absorbed_constant
from powermean.results import retained_hc
from powermean.results.absorbed_geometry_records import _OperationalBasisSnapshot
from powermean.results.absorbed_retained import RetainedAbsorbedEnvelope
from powermean.testing import threeway_data

native: Any = pytest.importorskip(cb.NATIVE_ECHELON_MODULE_NAME)

type _Mapped = tuple[npt.NDArray[np.intp], ...]
type _Exact = tuple[bytes, dict[int, dict[int, object]], int]

_CPP: dict[str, Any] = {
    "solver_options": {"absorbed_options": {"basis_backend": "cpp"}}
}
_PYTHON: dict[str, Any] = {
    "solver_options": {"absorbed_options": {"basis_backend": "python"}}
}


def _python(found: Any) -> _Exact:
    first_of, tails, work, _echelon = found
    exact = {p: dict(sorted(row.items())) for p, row in sorted(tails.items())}
    return first_of.tobytes(), exact, work


def _compiled(found: Any) -> _Exact:
    first_of, rows, work = found[:3]
    exact = {p: dict(sorted(row.items())) for p, row in sorted(rows)}
    return np.asarray(first_of, dtype=np.intp).tobytes(), exact, work


def _designs(seed: int) -> list[dict[str, npt.NDArray[np.int64]]]:
    rng = np.random.default_rng(seed)
    return [
        _gravity(rng, 4, 3),
        _gravity(rng, 6, 3, drop=0.3),
        _gravity(rng, 5, 2, drop=0.2, fourth=True),
        _gravity(rng, 5, 3, drop=0.1, repeat=True),
        _gravity(rng, 8, 4, drop=0.15),
    ]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_compiled_kernels_return_the_python_rows_in_every_order(seed: int) -> None:
    checked = 0
    for blocks in _designs(seed):
        for order in itertools.permutations(blocks):
            grouping = _grouping(blocks, order)
            for every_row in (False, True):
                mapped, count = _kernel_input(grouping, every_row=every_row)
                python = {
                    (mode, audit): (
                        cb._deferred_rows(mapped, count, audit=audit)
                        if mode
                        else cb._operational_rows(mapped, count, 10**15, audit=audit)
                    )
                    for mode in (True, False)
                    for audit in (False, True)
                }
                deferred = python[True, True]
                if deferred is False:
                    assert all(found is False for found in python.values())
                    for mode in (True, False):
                        found = native.attempt_from_mapped(
                            mapped, count, 10**15, deferred=mode
                        )
                        assert found == (None, found[1], "missing_head")
                        assert native.audit_from_mapped(mapped, count) is None
                    continue
                assert deferred is not None
                for (mode, audit), expected in python.items():
                    # exact values and the work of the Python loop of the same reduction
                    found, work, reason = native.attempt_from_mapped(
                        mapped, count, 10**15, deferred=mode, audit=audit
                    )
                    assert reason is None
                    assert expected is not None
                    assert expected is not False
                    assert _compiled(found) == _python(expected)
                    assert work == expected[2]
                    assert len(found) == (4 if audit else 3)
                    if audit:
                        # the frozen primitive rows, from both entry points
                        assert found[3] == expected[3] == deferred[3]
                        audited = native.audit_from_mapped(mapped, count, deferred=mode)
                        assert audited is not None
                        assert np.array_equal(audited[0], deferred[0])
                        assert dict(audited[1]) == deferred[1]
                        assert audited[2] == deferred[3]
                checked += int(bool(deferred[1]))
    assert checked >= 90


@pytest.mark.parametrize("deferred", [True, False])
def test_the_compiled_kernel_declines_exactly_past_its_budget(deferred: bool) -> None:
    blocks = _gravity(np.random.default_rng(3), 7, 3, drop=0.1)
    for order in (("pair", "ot", "dt"), ("ot", "dt", "pair"), ("dt", "pair", "ot")):
        mapped, count = _kernel_input(_grouping(blocks, order))
        for audit in (False, True):
            found, work, reason = native.attempt_from_mapped(
                mapped, count, 10**15, deferred=deferred, audit=audit
            )
            assert found is not None
            assert reason is None
            assert work > 0
            at = native.attempt_from_mapped(
                mapped, count, work, deferred=deferred, audit=audit
            )
            below = native.attempt_from_mapped(
                mapped, count, work - 1, deferred=deferred, audit=audit
            )
            assert at[0] is not None
            assert at[1] == work
            assert below[0] is None
            assert below[2] == "work_limit"
            assert below[1] > work - 1


def test_a_late_large_block_costs_the_compiled_kernel_what_it_costs_first() -> None:
    blocks = _gravity(np.random.default_rng(0), 25, 6)
    work: dict[tuple[str, ...], int] = {}
    orders: tuple[tuple[str, ...], ...] = (
        ("pair", "ot", "dt"),
        ("ot", "dt", "pair"),
        ("dt", "ot", "pair"),
        ("ot", "pair", "dt"),
    )
    for order in orders:
        mapped, count = _kernel_input(_grouping(blocks, order))
        # the budget of the fit's producer (_operational_basis_prepared)
        budget = cb.WORK * (mapped[0].size * len(mapped) + count)
        found, used, reason = native.attempt_from_mapped(mapped, count, budget)
        assert found is not None
        assert reason is None
        work[order] = used
        if order[-1] == "pair":
            # for scale: the eager loop crosses the same budget with pair last
            eager = native.attempt_from_mapped(mapped, count, budget, deferred=False)
            assert eager[0] is None
            assert eager[2] == "work_limit"
    first = work[("pair", "ot", "dt")]
    assert all(used <= 1.5 * first for used in work.values())


@contextmanager
def _python_kernels() -> Iterator[Counter[str]]:
    """Calls of the Python row kernels, and the compiled attempts and their outcomes."""
    codes = {
        cb._deferred_rows.__code__: "deferred",
        cb._operational_rows.__code__: "operational",
        cb.certificate_basis.__code__: "canonical",
    }
    found: Counter[str] = Counter()
    previous = sys.getprofile()

    def profile(frame: FrameType, event: str, arg: object) -> None:
        if event == "call" and frame.f_code in codes:
            name = codes[frame.f_code]
            caller = frame.f_back.f_code.co_name if frame.f_back else ""
            found[f"{name}<{caller}"] += 1

    attempt: Callable[..., Any] = native.attempt_from_mapped

    def counted(*args: Any, **kwargs: Any) -> Any:
        out = attempt(*args, **kwargs)
        found["native:" + ("used" if out[0] is not None else str(out[2]))] += 1
        return out

    native.attempt_from_mapped = counted
    sys.setprofile(profile)
    try:
        yield found
    finally:
        sys.setprofile(previous)
        native.attempt_from_mapped = attempt


def _bits(fit: Any) -> list[bytes]:
    return [
        np.ascontiguousarray(value).tobytes()
        for value in (
            fit.coef().to_numpy(),
            fit.vcov().to_numpy(),
            fit.se().to_numpy(),
            fit.predict().to_numpy(),
            *(effects.to_numpy() for effects in fit.fixef().values()),
        )
    ]


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("tau", [2.1, 1.0])
def test_a_compiled_fit_with_the_large_block_last_runs_no_python_kernel(
    tau: float,
) -> None:
    data = threeway_data("wz2", countries=25, years=6)
    for order in ((1, 2, 0), (0, 1, 2)):
        formula = _reordered(data.formula, order)
        options: dict[str, Any] = {"omega": 1.0, "tau": tau, "cluster": "pair", "certification": "full"}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference = pm.fit(formula, data.frame, **options, **_PYTHON)
            with _python_kernels() as found:
                fit = pm.fit(formula, data.frame, **options, **_CPP)
        assert fit.provenance.certified
        assert found["native:used"] == 1
        assert not any(
            key.startswith("native:") and key != "native:used" for key in found
        )
        # neither the producer nor the audit of a root fit runs a Python pass
        assert not any(key.startswith("canonical<") for key in found)
        assert found["deferred<_operational_rows"] == 0
        assert not any(
            key.endswith(("<_operational_echelon", "<_audit_echelon")) for key in found
        )
        assert _bits(fit) == _bits(reference)
        assert fit.provenance.status == reference.provenance.status


def test_retained_expected_covariance_only_materializes_basis_on_fallback() -> None:
    data = threeway_data("wz2", countries=10, years=4)
    fit = pm.fit(
        _reordered(data.formula, (1, 2, 0)),
        data.frame,
        certification="full",
        tau=1.5,
        vcov="robust",
        retain=("exporter", "importer"),
        keep_influence=True,
        **_CPP,
    )
    request = {
        "cluster": "exporter + importer",
        "bread": "expected",
        "psd": "cgm",
        "ssc": "stata",
    }

    def estimate() -> tuple[npt.NDArray[np.float64], list[str]]:
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            covariance = fit.with_vcov(request).vcov().to_numpy()
        return covariance, [str(item.message) for item in notes]

    with patch.object(RetainedAbsorbedEnvelope, "_certificate_data", return_value=None):
        reference, reference_notes = estimate()
    with patch.object(
        _OperationalBasisSnapshot, "materialize", side_effect=AssertionError
    ):
        covariance, found_notes = estimate()
    np.testing.assert_array_equal(covariance, reference)
    assert found_notes == reference_notes

    materialize = _OperationalBasisSnapshot.materialize
    with patch.object(absorbed_constant, "_expected_slope_rows", return_value=None):
        with patch.object(
            RetainedAbsorbedEnvelope, "_certificate_data", return_value=None
        ):
            reference, reference_notes = estimate()
        with patch.object(
            _OperationalBasisSnapshot,
            "materialize",
            autospec=True,
            side_effect=materialize,
        ) as replay:
            fallback_covariance, found_notes = estimate()
    assert replay.call_count == 1
    np.testing.assert_array_equal(fallback_covariance, reference)
    assert found_notes == reference_notes


def test_retained_observed_cgm_and_named_hc_use_numerical_basis() -> None:
    data = threeway_data("wz2", countries=10, years=4)
    fit = pm.fit(
        _reordered(data.formula, (1, 2, 0)),
        data.frame,
        tau=1.5,
        vcov="robust",
        retain=("exporter", "importer"),
        keep_influence=True,
        **_CPP,
    )
    requests = (
        {
            "cluster": "exporter + importer",
            "bread": "observed",
            "psd": "cgm",
            "ssc": "stata",
        },
        {"method": "HC0", "bread": "observed"},
        {"method": "HC3", "bread": "expected"},
    )

    def estimate(request: dict[str, str]) -> tuple[npt.NDArray[np.float64], list[str]]:
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always")
            covariance = fit.with_vcov(request).vcov().to_numpy()
        return covariance, [str(item.message) for item in notes]

    for request in requests:
        with patch.object(
            RetainedAbsorbedEnvelope, "_certificate_data", return_value=None
        ):
            reference, reference_notes = estimate(request)
        with patch.object(
            _OperationalBasisSnapshot, "materialize", side_effect=AssertionError
        ):
            covariance, found_notes = estimate(request)
        np.testing.assert_array_equal(covariance, reference)
        assert found_notes == reference_notes
        if request.get("method") == "HC0":
            # Matching partition bytes establish the same CSC binding, and the
            # matrix that passed that check supplies the observed slope action.
            with (
                patch.object(retained_hc, "_same_sparse", side_effect=AssertionError),
                patch.object(
                    absorbed_block_hc, "compact_hessian", side_effect=AssertionError
                ),
            ):
                checked, checked_notes = estimate(request)
            np.testing.assert_array_equal(checked, reference)
            assert checked_notes == reference_notes


def test_the_entry_points_take_exact_types_only() -> None:
    mapped = (
        np.array([0, 1, 0, 1], dtype=np.intp),
        np.array([2, 3, 3, 2], dtype=np.intp),
    )
    expected = native.attempt_from_mapped(mapped, 2, 1000)
    assert expected[0] is not None

    class Tuple(tuple[Any, ...]):
        pass

    class Array(np.ndarray[Any, Any]):
        pass

    class Like:
        def __array__(self, *args: object, **kwargs: object) -> npt.NDArray[np.intp]:
            return mapped[0]

    wrong: list[tuple[object, ...]] = [
        (list(mapped), 2, 1000),
        (Tuple(mapped), 2, 1000),
        ((mapped[0].view(Array), mapped[1]), 2, 1000),
        ((Like(), mapped[1]), 2, 1000),
        ((mapped[0].astype(float), mapped[1]), 2, 1000),
        ((mapped[0].astype(object), mapped[1]), 2, 1000),
        ((mapped[0].astype(np.uint64), mapped[1]), 2, 1000),
        ((mapped[0].reshape(2, 2), mapped[1]), 2, 1000),
        ((), 2, 1000),
        (mapped, 2.0, 1000),
        (mapped, 2, 1000.0),
    ]
    for arguments in wrong:
        with pytest.raises(TypeError):
            native.attempt_from_mapped(*arguments)
    with pytest.raises(TypeError):
        native.audit_from_mapped(list(mapped), 2)
    for switch in ({"deferred": 1}, {"audit": "yes"}, {"deferred": None}):
        with pytest.raises(TypeError):
            native.attempt_from_mapped(mapped, 2, 1000, **switch)
    with pytest.raises(TypeError):
        native.attempt_from_mapped(mapped, 2, 1000, True)  # keywords only
    with pytest.raises(ValueError, match="differ in length"):
        native.attempt_from_mapped((mapped[0], mapped[1][:3]), 2, 1000)
    with pytest.raises(ValueError, match="nonnegative"):
        native.attempt_from_mapped(mapped, -1, 1000)
    # the same values in other signed integer layouts are converted by numpy's C cast
    for column in (
        mapped[0].astype(np.int32),
        mapped[0].astype(">i8"),
        np.repeat(mapped[0], 2)[::2],
    ):
        found = native.attempt_from_mapped((column, mapped[1]), 2, 1000)
        assert _compiled(found[0]) == _compiled(expected[0])
        assert found[1:] == expected[1:]


def test_out_of_range_codes_decline_as_the_python_kernel_reads_them() -> None:
    head = np.array([0, 1, 0, 1], dtype=np.intp)
    later = np.array([2, 3, 3, 2], dtype=np.intp)
    assert native.attempt_from_mapped((head, later), 2**40, 1000) == (
        None,
        None,
        "column_capacity",
    )
    big = np.array([2, 2**31, 3, 2], dtype=np.intp)
    assert native.attempt_from_mapped((head, big), 2, 1000)[2] == "column_capacity"
    # the tables are not sized past the rows
    sparse = np.array([2, 10**6, 3, 2], dtype=np.intp)
    assert native.attempt_from_mapped((head, sparse), 2, 1000)[2] == "column_capacity"
    for bad in ([0, 5, 0, 1], [0, -7, 0, 1]):
        rows = (np.array(bad, dtype=np.intp), later)
        assert native.attempt_from_mapped(rows, 2, 1000)[2] == "invalid_head"
        assert cb._deferred_rows(rows, 2) is False
    # any negative later code is an absent entry, as in the Python loop
    negative = np.array([2, -5, 3, -(2**62)], dtype=np.intp)
    rows = (head, negative)
    found = native.attempt_from_mapped(rows, 2, 1000)[0]
    python = cb._deferred_rows(rows, 2)
    assert python is not False
    assert _compiled(found) == _python(python)


def test_an_impossible_head_count_declines_before_any_table_is_sized() -> None:
    """More head columns than rows: some head has no first row (VERIFY-W10 A3 (ii)).

    Every head column needs a row of its own, so ``count`` above the number of rows
    is a missing head whatever the rows hold; the kernel says so before it sizes its
    tables by ``count`` (direct calls only: a fit's ``count`` is at most its rows).
    """
    head = np.array([0, 1, 0, 1], dtype=np.intp)
    later = np.array([2, 3, 3, 2], dtype=np.intp)
    for count in (5, 2**30, 2**31 - 2):
        for budget in (-1, 0, 1000):
            for deferred in (True, False):
                found = native.attempt_from_mapped(
                    (head, later), count, budget, deferred=deferred
                )
                assert found == (None, None, "missing_head")
        assert native.audit_from_mapped((head, later), count) is None
        negative = (np.array([0, -1, 0, 1], dtype=np.intp), later)
        assert native.attempt_from_mapped(negative, count, -1)[2] == "invalid_head"
        assert native.audit_from_mapped(negative, count) is None
    assert cb._deferred_rows((head, later), 5) is False
    beyond = (np.array([0, 9, 0, 1], dtype=np.intp), later)
    assert native.attempt_from_mapped(beyond, 5, -1)[2] == "invalid_head"
    assert cb._deferred_rows(beyond, 5) is False


def test_a_concurrent_writer_cannot_crash_the_kernel() -> None:
    rng = np.random.default_rng(0)
    size = 50_000
    mapped = (
        np.sort(rng.integers(0, 500, size)).astype(np.intp),
        rng.integers(500, 1500, size).astype(np.intp),
        rng.integers(1500, 1600, size).astype(np.intp),
    )
    stop = threading.Event()

    def write() -> None:
        while not stop.is_set():
            mapped[1][:] = 2**40
            mapped[1][:] = -3
            mapped[2][::7] = 10**6

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for _ in range(20):
            found, _work, reason = native.attempt_from_mapped(mapped, 500, 10**12)
            assert (found is None) == (reason is not None)
    finally:
        stop.set()
        writer.join()
