"""The compiled basis kernel is the default where it is installed (owner, R36).

``basis_backend="auto"`` (the default) runs the compiled kernel of
``powermean._native.basis._echelon_cpp`` when that module can be imported and the
Python kernel otherwise; ``"python"`` never calls the compiled kernel; an explicit
``"cpp"`` requires it.  Every decline of the compiled kernel runs Python, as before.
The two kernels give the same exact basis, so fits agree (the comparison campaign of
NATIVEBASIS measured them; here within the 1e-7 bound in force, with the same status,
sample and warnings).
"""

import importlib
import sys
import warnings
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from types import FrameType, ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

import powermean as pm
from powermean.fe import certificate_basis as cb
from powermean.fe.connectivity import components
from powermean.fe.groups import encode_blocks
from powermean.interface import fe_light
from powermean.solve.m1_options import AbsorbedOptions
from powermean.testing import threeway_data

INSTALLED = find_spec(cb.NATIVE_ECHELON_MODULE_NAME) is not None


def _backend(name: str) -> dict[str, Any]:
    return {"solver_options": {"absorbed_options": {"basis_backend": name}}}


@contextmanager
def _attempts() -> Iterator[Counter[str]]:
    """Calls of the compiled kernel by the fit producer, by outcome."""
    found: Counter[str] = Counter()
    if not INSTALLED:
        yield found
        return
    module: Any = cb._resolve_native_echelon()
    attempt = module.attempt_from_mapped

    def counted(*args: Any, **kwargs: Any) -> Any:
        out = attempt(*args, **kwargs)
        found["used" if out[0] is not None else str(out[2])] += 1
        return out

    module.attempt_from_mapped = counted
    try:
        yield found
    finally:
        module.attempt_from_mapped = attempt


def _record(fit: Any, caught: list[Any]) -> tuple[Any, ...]:
    return (
        fit.provenance.status,
        fit.provenance.certified,
        tuple(fit.coef().index),
        tuple(fit.predict().index),
        tuple(sorted((w.category.__name__, str(w.message)) for w in caught)),
    )


def _gap(found: Any, expected: Any) -> float:
    found, expected = np.asarray(found, float), np.asarray(expected, float)
    return float(
        np.max(np.abs(found - expected)) / max(np.max(np.abs(expected)), 1e-300)
    )


def test_the_default_backend_is_auto() -> None:
    assert AbsorbedOptions(absorbed="profiled").basis_backend == "auto"
    for name in ("auto", "python", "cpp"):
        assert (
            AbsorbedOptions(absorbed="index", basis_backend=name).basis_backend == name
        )


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("tau", [2.1, 1.0])
def test_a_default_fit_takes_the_compiled_kernel_where_installed(tau: float) -> None:
    data = threeway_data("wz2", countries=12, years=4)
    options: dict[str, Any] = {"omega": 1.0, "tau": tau, "cluster": "pair"}
    fits, calls = {}, {}
    for name, extra in (
        ("default", {}),
        ("python", _backend("python")),
        ("auto", _backend("auto")),
    ):
        with warnings.catch_warnings(record=True) as caught, _attempts() as found:
            warnings.simplefilter("always")
            fit = pm.fit(data.formula, data.frame, **options, **extra)
        fits[name] = (fit, _record(fit, caught))
        calls[name] = dict(found)
    assert calls["default"] == calls["auto"] == ({"used": 1} if INSTALLED else {})
    assert calls["python"] == {}
    reference, meta = fits["python"]
    for name in ("default", "auto"):
        fit, record = fits[name]
        assert record == meta
        for quantity in ("coef", "vcov", "se"):
            assert (
                _gap(getattr(fit, quantity)(), getattr(reference, quantity)()) <= 1e-7
            )
        found, expected = fit.predict().to_numpy(), reference.predict().to_numpy()
        assert np.max(np.abs(found - expected) / (1 + np.abs(expected))) <= 1e-5


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
def test_an_absent_or_broken_build_runs_python_by_default_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = threeway_data("wz2", countries=12, years=4)

    def absent() -> None:
        raise ModuleNotFoundError(
            f"No module named {cb.NATIVE_ECHELON_MODULE_NAME!r}",
            name=cb.NATIVE_ECHELON_MODULE_NAME,
        )

    monkeypatch.setattr(cb, "_resolve_native_echelon", absent)
    assert cb._installed_native_echelon() is None
    reference = pm.fit(
        data.formula, data.frame, omega=1.0, tau=1.0, **_backend("python")
    )
    fit = pm.fit(data.formula, data.frame, omega=1.0, tau=1.0)
    assert fit.success
    assert np.array_equal(fit.coef().to_numpy(), reference.coef().to_numpy())
    assert np.array_equal(fit.vcov().to_numpy(), reference.vcov().to_numpy())
    with pytest.raises(ModuleNotFoundError):
        pm.fit(data.formula, data.frame, omega=1.0, tau=1.0, **_backend("cpp"))


def test_only_an_explicit_compiled_basis_leaves_the_light_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = threeway_data("wz2", countries=12, years=4)
    eligible = fe_light._eligible
    reasons: list[str | None] = []

    def spy(problem: Any, spec: Any) -> str | None:
        reasons.append(eligible(problem, spec))
        return reasons[-1]

    monkeypatch.setattr(fe_light, "_eligible", spy)
    names = ["default", "auto", "python"] + (["cpp"] if INSTALLED else [])
    for name in names:
        extra = {} if name == "default" else _backend(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm.fit(data.formula, data.frame, omega=0.0, cluster="pair", **extra)
    assert reasons[:3] == [None, None, None]
    assert reasons[3:] == (["non-default basis_backend"] if INSTALLED else [])


def test_a_cancelled_ppml_fit_takes_the_same_route_under_every_backend() -> None:
    """The basis backend never reaches the cancelled tau = 1 solve (NATIVEBASIS).

    Its reduced engine was taken only when the whole absorbed options equalled the
    default, so an explicit ``basis_backend`` sent the fit to the other engine (on the
    review base: 8.6e-13 on these coefficients, 5.7e-10 on grid101).
    """
    data = threeway_data("wz2", countries=12, years=4)
    names = ["auto", "python"] + (["cpp"] if INSTALLED else [])
    reference = pm.fit(data.formula, data.frame, omega=1.0, tau=1.0, cancel="pair")
    for name in names:
        fit = pm.fit(
            data.formula,
            data.frame,
            omega=1.0,
            tau=1.0,
            cancel="pair",
            **_backend(name),
        )
        assert fit.provenance.status == reference.provenance.status
        for quantity in ("coef", "vcov", "se"):
            found = getattr(fit, quantity)().to_numpy()
            assert np.array_equal(found, getattr(reference, quantity)().to_numpy())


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


def _basis_step(fit: Any) -> list[Any]:
    """The certificate's record of the basis construction."""
    return [step for step in fit.certificate.work if step.name == "basis"]


def _stale_module() -> tuple[ModuleType, list[str]]:
    """A compiled module built before the ``audit`` keyword (the 16df775 binding).

    It imports and has the three entry points, with their old signatures and an old
    ``backend_info`` that reports no interface; every call of a kernel is recorded.
    """
    stale = ModuleType(cb.NATIVE_ECHELON_MODULE_NAME)
    calls: list[str] = []
    real: Any = (
        importlib.import_module(cb.NATIVE_ECHELON_MODULE_NAME) if INSTALLED else None
    )

    def attempt_from_mapped(mapped: Any, count: int, budget: int) -> Any:
        calls.append("attempt_from_mapped")
        return real.attempt_from_mapped(mapped, count, budget, deferred=False)

    def audit_from_mapped(mapped: Any, count: int) -> Any:
        calls.append("audit_from_mapped")
        return real.audit_from_mapped(mapped, count, deferred=False)

    def backend_info() -> dict[str, str]:
        return {
            "kernel": "operational_echelon",
            "gil_policy": "release_around_core_loop",
        }

    vars(stale).update(
        attempt_from_mapped=attempt_from_mapped,
        audit_from_mapped=audit_from_mapped,
        backend_info=backend_info,
    )
    if real is not None:
        stale.GammaSelector = real.GammaSelector  # type: ignore[attr-defined]
    return stale, calls


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("tau", [1.0, 2.1])
def test_a_stale_compiled_module_runs_python_by_default_and_refuses_cpp(
    monkeypatch: pytest.MonkeyPatch, tau: float
) -> None:
    """A module without the interface the adapter calls is incompatible (VERIFY-W10 A2).

    PR #78, issuecomment-7241705886: with the 16df775 module beside the new sources a
    default fit raised ``TypeError`` from ``attempt_from_mapped``.  The resolution now
    reads the interface from ``backend_info()``: the default and ``"auto"`` run the
    Python kernel, silently, as for an absent module; an explicit ``"cpp"`` is refused
    at resolution, before any kernel runs.
    """
    data = threeway_data("wz2", countries=12, years=4)
    options: dict[str, Any] = {"omega": 1.0, "tau": tau}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reference = pm.fit(data.formula, data.frame, certification="full", **options, **_backend("python"))
    expected = _record(reference, caught)
    stale, calls = _stale_module()
    monkeypatch.setitem(sys.modules, cb.NATIVE_ECHELON_MODULE_NAME, stale)
    for extra in ({}, _backend("auto")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = pm.fit(data.formula, data.frame, certification="full", **options, **extra)
        assert _record(fit, caught) == expected
        assert _bits(fit) == _bits(reference)
        assert _basis_step(fit) == _basis_step(reference)
    assert cb._installed_native_echelon() is None
    with pytest.raises(ImportError, match="incompatible"):
        cb._resolve_native_echelon()
    with pytest.raises(ImportError, match="incompatible"):
        pm.fit(data.formula, data.frame, certification="full", **options, **_backend("cpp"))
    assert calls == []


@pytest.mark.skipif(not INSTALLED, reason="the compiled basis kernel is not built")
def test_the_installed_module_reports_the_interface_the_adapter_calls() -> None:
    module: Any = importlib.import_module(cb.NATIVE_ECHELON_MODULE_NAME)
    assert module.backend_info()["abi"] == cb.NATIVE_ECHELON_ABI
    assert cb._resolve_native_echelon() is module
    assert cb._installed_native_echelon() is module


def _declining(trial: int, order: tuple[str, ...]) -> tuple[str, pd.DataFrame]:
    """Random three- to five-way designs, each distinct row twice (W10FIX search).

    The blocks are random codes, one of them with about half as many levels as
    distinct rows; every row is repeated, so that no level is a singleton and the
    fit's grouping is the design's.
    """
    rng = np.random.default_rng(trial)
    width, rows = int(rng.integers(3, 6)), int(rng.integers(30, 160))
    big = int(rng.integers(0, width))
    blocks = {}
    for k in range(width):
        levels = (
            max(2, rows // 2) if k == big else int(rng.choice([2, 3, 5, 10, 20, 40]))
        )
        blocks[f"b{k}"] = np.repeat(rng.integers(0, levels, rows), 2)
    values = np.random.default_rng(1000 + trial)
    frame = pd.DataFrame(blocks)
    frame["x1"] = values.normal(size=2 * rows)
    frame["x2"] = values.normal(size=2 * rows)
    frame["y"] = values.gamma(
        3.0, np.exp(0.3 + 0.2 * frame["x1"] - 0.1 * frame["x2"]) / 3.0
    )
    return f"y ~ x1 + x2 | {' + '.join(order)}", frame


def _fit_input(
    frame: pd.DataFrame, order: tuple[str, ...]
) -> tuple[tuple[npt.NDArray[np.intp], ...], int, int]:
    """The producer's input of the design (its distinct rows) and the fit's budget."""
    grouping = encode_blocks({name: list(frame[name]) for name in order})
    columns = cb._columns(
        grouping, cb._references(grouping, components(grouping.blocks))
    )
    first = cb._first_rows(grouping)
    mapped = tuple(
        column[block.codes[first]]
        for column, block in zip(columns, grouping.blocks, strict=True)
    )
    budget = cb.WORK * (first.size * len(columns) + cb._count(columns))
    return mapped, int(columns[0].size), budget


@contextmanager
def _route() -> Iterator[Counter[str]]:
    """The constructions of one fit's basis: compiled attempts and the Python kernels.

    ``rows(budget)``: the Python producer pass (:func:`cb._operational_rows` called by
    :func:`cb._operational_echelon`) and its budget; ``deferred`` and ``eager``: the
    deferred reduction, and the eager loop's fill (:func:`cb._new_tail`) inside that
    pass; ``canonical``: the canonical construction.
    """
    found: Counter[str] = Counter()
    rows, deferred = cb._operational_rows.__code__, cb._deferred_rows.__code__
    eager, canonical = cb._new_tail.__code__, cb.certificate_basis.__code__

    def profile(frame: FrameType, event: str, arg: object) -> None:
        if event != "call":
            return
        code, back = frame.f_code, frame.f_back
        caller = back.f_code if back is not None else None
        if (
            code is rows
            and caller is not None
            and caller.co_name == "_operational_echelon"
        ):
            found[f"rows({frame.f_locals['budget']})"] += 1
        elif code is deferred and caller is rows:
            found["deferred"] += 1
        elif code is eager and caller is rows:
            found["eager"] += 1
        elif code is canonical:
            found["canonical"] += 1

    previous = sys.getprofile()
    with _attempts() as attempts:
        sys.setprofile(profile)
        try:
            yield found
        finally:
            sys.setprofile(previous)
            found.update({f"native:{k}": v for k, v in attempts.items()})


def _same_route_as_python(
    formula: str, frame: pd.DataFrame, tau: float
) -> dict[str, tuple[Counter[str], list[Any]]]:
    """Fit under every backend; bitwise the same results, status and warnings."""
    routes: dict[str, tuple[Counter[str], list[Any]]] = {}
    expected = None
    for name in ("python", "default", "auto", "cpp"):
        extra = {} if name == "default" else _backend(name)
        with warnings.catch_warnings(record=True) as caught, _route() as found:
            warnings.simplefilter("always")
            fit = pm.fit(formula, frame, certification="full", tau=tau, vcov="robust", **extra)
        assert fit.provenance.certified
        record = (_record(fit, caught), _bits(fit))
        if expected is None:
            expected = record
        assert record == expected
        routes[name] = (found, _basis_step(fit))
    return routes


@pytest.mark.skipif(not INSTALLED, reason="the compiled basis kernel is not built")
@pytest.mark.parametrize("tau", [1.0, 2.1])
def test_a_fit_past_the_work_budget_takes_the_reduction_python_takes(
    tau: float,
) -> None:
    """VERIFY-W10 A1 (PR #78, issuecomments 7241593600, 7241705886): no canonical route.

    The compiled kernel counts the work of the Python deferred reduction, which runs
    without a budget; on this design that work passes the fit's budget, and the
    default declined (``work_limit``) to the canonical construction.  It now runs
    the deferred reduction to the end, as ``"python"`` does: no canonical
    construction and no eager loop under any backend.
    """
    order = ("b1", "b0", "b2", "b4", "b3")
    formula, frame = _declining(2576, order)
    mapped, count, budget = _fit_input(frame, order)
    native: Any = importlib.import_module(cb.NATIVE_ECHELON_MODULE_NAME)
    assert native.attempt_from_mapped(mapped, count, budget)[2] == "work_limit"
    assert native.attempt_from_mapped(mapped, count, -1)[0] is not None
    routes = _same_route_as_python(formula, frame, tau)
    python, python_step = routes["python"]
    assert python["rows(None)"] == python["deferred"] == 1
    assert sum(v for k, v in python.items() if k.startswith("native:")) == 0
    for name in ("default", "auto", "cpp"):
        found, step = routes[name]
        assert found["native:used"] == 1
        assert sum(v for k, v in found.items() if k.startswith("native:")) == 1
        assert not any(k.startswith("rows(") for k in found)
        if name != "cpp":
            assert step == python_step
    for found, _step in routes.values():
        assert found["canonical"] == found["eager"] == 0
    if tau == 1.0:
        # (a root fit's certificate records its basis step apart from the producer)
        detail = routes["cpp"][1][0].detail
        assert detail.endswith("requested=cpp; actual=cpp; decline=None")


@pytest.mark.skipif(not INSTALLED, reason="the compiled basis kernel is not built")
def test_a_kernel_decline_for_range_runs_the_python_call_of_python() -> None:
    """VERIFY-W10 A1: after a representational decline, ``"python"``'s own call.

    On this design the compiled deferred reduction meets a transient value past 64
    bits (``arithmetic_range``) when it runs without a budget (with the fit's budget
    it stopped first, at ``work_limit``).  The Python kernel then runs the deferred
    reduction without a budget: :func:`cb._operational_rows` with ``budget=None``,
    the call ``"python"`` makes, and not the eager loop with the fit's budget.
    """
    order = ("b0", "b4", "b2", "b3", "b1")
    formula, frame = _declining(739, order)
    mapped, count, budget = _fit_input(frame, order)
    native: Any = importlib.import_module(cb.NATIVE_ECHELON_MODULE_NAME)
    assert native.attempt_from_mapped(mapped, count, budget)[2] == "work_limit"
    assert native.attempt_from_mapped(mapped, count, -1)[2] == "arithmetic_range"
    assert cb._deferred_rows(mapped, count) is not False
    routes = _same_route_as_python(formula, frame, 1.0)
    python_step = routes["python"][1]
    for name in ("python", "default", "auto", "cpp"):
        found, step = routes[name]
        expected = {} if name == "python" else {"native:arithmetic_range": 1}
        assert {k: v for k, v in found.items() if k.startswith("native:")} == expected
        assert found["rows(None)"] == found["deferred"] == 1
        assert sum(v for k, v in found.items() if k.startswith("rows(")) == 1
        assert found["canonical"] == found["eager"] == 0
        if name != "cpp":
            assert step == python_step
    detail = routes["cpp"][1][0].detail
    assert detail.endswith("requested=cpp; actual=python; decline=arithmetic_range")
