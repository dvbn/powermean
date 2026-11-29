"""Final absorption handoff on convex fits and R41 native root-start work.

Root initializers keep their native final work and do not form a certificate.
Direct convex fits retain the independently checked absorption handoff.
"""

import contextlib
import dataclasses
import sys
from collections import Counter
from collections.abc import Iterator
from types import FrameType

import numpy as np
import numpy.typing as npt
import pytest

import powermean as pm
from powermean.fe import absorb as absorb_module
from powermean.fe.absorb import AbsorptionResult, absorb
from powermean.fe.absorb_numeric import PreparedWeights, prepare_weights
from powermean.fe.groups import Grouping, encode_blocks
from powermean.interface import fe_root
from powermean.model.variance import PowerVariance
from powermean.results.result import Result
from powermean.solve import absorbed_certificate_inner as inner
from powermean.solve.absorbed_certificate_history import CandidateHistory
from powermean.systems import profiled
from powermean.systems.profiled import absorption_handoff, taken_absorption
from powermean.testing import threeway_data

ROOT_WARNING = "ignore:The joint fit:powermean.errors.CoverageWarning"
CONTROLS = (2e-11, 20000, True)


def _take(
    values: npt.NDArray[np.float64],
    prepared: PreparedWeights,
    columns: tuple[str, ...],
    controls: tuple[float, int, bool] = CONTROLS,
) -> AbsorptionResult | None:
    tolerance, max_sweeps, acceleration = controls
    return taken_absorption(
        values,
        prepared,
        columns,
        tolerance=tolerance,
        max_sweeps=max_sweeps,
        acceleration=acceleration,
    )


def _fresh(
    values: npt.NDArray[np.float64],
    prepared: PreparedWeights,
    columns: tuple[str, ...],
) -> AbsorptionResult:
    tolerance, max_sweeps, acceleration = CONTROLS
    return absorb(
        values,
        prepared,
        columns,
        tolerance=tolerance,
        max_sweeps=max_sweeps,
        acceleration=acceleration,
    )


def _caller(frame: FrameType) -> str:
    """The nearest certificate or solver frame that called the absorber."""
    found = frame.f_back
    while found is not None:
        if found.f_code.co_name in ("_auxiliary", "_absorb_slopes"):
            return found.f_code.co_name
        found = found.f_back
    return ""


@contextlib.contextmanager
def _absorptions() -> Iterator[Counter[str]]:
    """Count the absorber's calls by caller, without patching (call events)."""
    code = absorb_module.absorb.__code__
    calls: Counter[str] = Counter()
    previous = sys.getprofile()

    def profile(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is code:
            calls[_caller(frame)] += 1

    sys.setprofile(profile)
    try:
        yield calls
    finally:
        sys.setprofile(previous)


def _arrays(fit: Result) -> list[npt.NDArray[np.uint64]]:
    found = [fit.coef(), fit.vcov(), fit.se(), fit.predict(), *fit.fixef().values()]
    return [np.ascontiguousarray(v.to_numpy()).view(np.uint64) for v in found]


def _bits(values: object) -> bytes:
    return np.ascontiguousarray(np.asarray(values, dtype=np.float64)).tobytes()


def _same_result(found: AbsorptionResult, expected: AbsorptionResult) -> None:
    """Every field of two absorption results, arrays bit for bit."""
    for field in dataclasses.fields(AbsorptionResult):
        mine, theirs = getattr(found, field.name), getattr(expected, field.name)
        if field.name == "state":
            assert mine.columns == theirs.columns
            assert len(mine.coefficients) == len(theirs.coefficients)
            for a, b in zip(mine.coefficients, theirs.coefficients, strict=True):
                assert _bits(a) == _bits(b)
        elif isinstance(mine, np.ndarray) or isinstance(theirs, np.ndarray):
            assert _bits(mine) == _bits(theirs)
        else:
            assert mine == theirs


@contextlib.contextmanager
def _convex_histories() -> Iterator[list[CandidateHistory]]:
    """Record each root start's native history, changing no numerical operation."""
    audits: list[CandidateHistory] = []
    original = fe_root.convex_runner

    def runner(*args: object, **kwargs: object) -> object:
        run = original(*args, **kwargs)  # type: ignore[arg-type]

        def recorded(variance: object) -> object:
            candidate, audit = run(variance)  # type: ignore[arg-type]
            audits.append(audit)
            return candidate, audit

        return recorded

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fe_root, "convex_runner", runner)
        yield audits


@pytest.mark.filterwarnings(ROOT_WARNING)
@pytest.mark.parametrize(
    ("omega", "tau", "organization"),
    [
        (1.0, 2.1, "profiled"),
        (1.0, 0.5, "profiled"),
        (0.5, 2.5, "profiled"),
        (1.0, 2.1, "index"),
        (1.0, 0.5, "index"),
    ],
)
def test_a_root_start_keeps_final_work_without_a_certificate(
    omega: float,
    tau: float,
    organization: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a root start has no certificate handoff reader")

    monkeypatch.setattr(profiled, "_absorption_key", forbidden)
    data = threeway_data("wz2", countries=20, years=5)
    solver = {"absorbed_options": {"absorbed": organization}}
    with _convex_histories() as histories, _absorptions() as calls:
        fit = pm.fit(
            data.formula,
            data.frame,
            omega=omega,
            tau=tau,
            cluster="pair",
            solver_options=solver,
        )
    assert calls["_auxiliary"] == 0
    assert calls["_absorb_slopes"] >= 1
    assert fit.provenance.certified
    (history,) = histories
    assert history.reason == "native_stop"
    assert history.native == "native_stop"
    assert history.final is not None
    assert history.final.complete
    assert history.candidate.assessments == 0
    assert history.candidate.options.retry == 0
    trace = fit.provenance.to_dict()["trace"]
    assert trace["initializer_converged"]
    assert not trace["initializer_certified"]


def test_a_convex_fit_keeps_its_own_route() -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a convex fit must not use the exterior root runner")

    data = threeway_data("wz2", countries=12, years=4)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fe_root, "convex_runner", forbidden)
        with _absorptions() as base:
            reference = pm.fit(
                data.formula, data.frame, omega=1.0, tau=1.5, cluster="pair"
            )
    with _absorptions() as calls:
        fit = pm.fit(data.formula, data.frame, omega=1.0, tau=1.5, cluster="pair")
    assert calls == base
    for found, expected in zip(_arrays(fit), _arrays(reference), strict=True):
        np.testing.assert_array_equal(found, expected)


@pytest.mark.filterwarnings(ROOT_WARNING)
def test_a_replaced_certificate_absorber_runs_its_own_call() -> None:
    data = threeway_data("wz2", countries=12, years=4)
    seen: list[str] = []

    def counted(*args: object, **kwargs: object) -> AbsorptionResult:
        seen.append("auxiliary")
        return absorb(*args, **kwargs)  # type: ignore[arg-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(inner, "absorb", counted)
        # R41 removes the root-start certificate; exercise this on a direct fit.
        fit = pm.fit(data.formula, data.frame, omega=1.0, tau=1.5, cluster="pair")
    assert fit.provenance.certified
    assert seen == ["auxiliary"]


@pytest.mark.filterwarnings(ROOT_WARNING)
def test_a_replaced_start_absorber_has_no_certificate_handoff() -> None:
    data = threeway_data("wz2", countries=12, years=4)
    seen: list[str] = []

    def counted(*args: object, **kwargs: object) -> AbsorptionResult:
        seen.append("solver")
        return absorb(*args, **kwargs)  # type: ignore[arg-type]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(profiled, "absorb", counted)
        with _absorptions() as calls:
            fit = pm.fit(data.formula, data.frame, omega=1.0, tau=2.1, cluster="pair")
    assert fit.provenance.certified
    assert seen
    assert calls["_absorb_slopes"] >= 1
    assert calls["_auxiliary"] == 0


# ---------------------------------------------------------------- the exact input


def _labels(seed: int) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    return {
        "a": [f"a{v}" for v in rng.integers(0, 7, 60)],
        "b": [f"b{v}" for v in rng.integers(0, 5, 60)],
    }


def _problem(seed: int) -> profiled.ProfiledProblem:
    rng = np.random.default_rng(seed)
    grouping = encode_blocks(_labels(seed))
    n = grouping.n_rows
    return profiled.ProfiledProblem(
        z=rng.gamma(2.0, 1.0, n),
        design=rng.normal(size=(n, 2)),
        offset=np.zeros(n),
        weights=np.ones(n),
        grouping=grouping,
        variance=PowerVariance(2.0),
        columns=("x1", "x2"),
    )


def _kept(
    problem: profiled.ProfiledProblem, curvature: npt.NDArray[np.float64]
) -> None:
    tolerance, max_sweeps, acceleration = CONTROLS
    profiled._absorb_slopes(
        problem,
        curvature,
        tolerance=tolerance,
        max_sweeps=max_sweeps,
        acceleration=acceleration,
    )


def _twin(grouping: Grouping) -> Grouping:
    """A second grouping record of equal content (the certificate's replica)."""
    return Grouping(grouping.blocks, np.array(grouping.positions))


def test_an_equal_input_takes_the_kept_absorption_once() -> None:
    problem = _problem(3)
    curvature = np.random.default_rng(4).uniform(0.5, 2.0, problem.n_rows)
    twin = _twin(problem.grouping)
    prepared = prepare_weights(twin, curvature)
    fresh = _fresh(problem.design, prepared, problem.columns)
    with absorption_handoff():
        _kept(problem, curvature)
        taken = _take(problem.design, prepared, problem.columns)
        again = _take(problem.design, prepared, problem.columns)
    assert taken is not None
    assert again is None
    assert taken.state.grouping is twin
    _same_result(taken, fresh)
    assert not taken.residual.flags.writeable


def test_nothing_is_kept_or_taken_outside_the_scope() -> None:
    problem = _problem(3)
    curvature = np.ones(problem.n_rows)
    prepared = prepare_weights(problem.grouping, curvature)
    _kept(problem, curvature)
    assert _take(problem.design, prepared, problem.columns) is None
    with absorption_handoff():
        assert _take(problem.design, prepared, problem.columns) is None
    with absorption_handoff():
        _kept(problem, curvature)
    with absorption_handoff():
        assert _take(problem.design, prepared, problem.columns) is None


def _ulp(values: npt.NDArray[np.float64], at: int = 0) -> npt.NDArray[np.float64]:
    changed = np.array(values, dtype=np.float64, copy=True)
    flat = changed.reshape(-1)
    flat[at] = np.nextafter(flat[at], np.inf)
    return changed


@pytest.mark.parametrize(
    "change",
    [
        "values",
        "weights",
        "columns",
        "tolerance",
        "max_sweeps",
        "acceleration",
        "codes",
        "positions",
        "names",
    ],
)
def test_any_difference_of_input_runs_the_call(change: str) -> None:
    problem = _problem(5)
    curvature = np.random.default_rng(6).uniform(0.5, 2.0, problem.n_rows)
    grouping = _twin(problem.grouping)
    values, columns = problem.design, problem.columns
    weights = curvature
    tolerance, max_sweeps, acceleration = CONTROLS
    if change == "values":
        values = _ulp(values, 7)
    elif change == "weights":
        weights = _ulp(curvature, 11)
    elif change == "columns":
        columns = ("x2", "x1")
    elif change == "tolerance":
        tolerance = float(np.nextafter(tolerance, 1.0))
    elif change == "max_sweeps":
        max_sweeps -= 1
    elif change == "acceleration":
        acceleration = False
    elif change == "codes":
        labels = _labels(5)
        first = labels["a"]
        other = next(i for i, v in enumerate(first) if v != first[0])
        first[0], first[other] = first[other], first[0]
        grouping = encode_blocks(labels)
    elif change == "positions":
        grouping = Grouping(grouping.blocks, np.arange(grouping.n_rows) + 1)
    else:
        labels = _labels(5)
        grouping = encode_blocks({"c": labels["a"], "b": labels["b"]})
    prepared = prepare_weights(grouping, weights)
    with absorption_handoff():
        _kept(problem, curvature)
        taken = _take(values, prepared, columns, (tolerance, max_sweeps, acceleration))
    assert taken is None
