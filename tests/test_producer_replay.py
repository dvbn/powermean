"""A root fit audits its held basis on the producer's own pass (PERFB item 2).

PERFA left one full validation of the held construction in ``hold_prepared``.  Most
of it (12% of a 100,000-row tau 2.1 fit) was the audit of the producer's
operational basis: the same row kernel run again, with ``audit=True``, on the same
input the producer had just reduced.  Within :func:`producer_replay` the producer
runs that kernel once with ``audit=True`` (same reductions, work and stopping rule)
and the audit takes its result; ``_valid`` still admits the held values.
"""

import contextlib
import sys
from collections import Counter
from collections.abc import Iterator
from importlib.util import find_spec
from types import FrameType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import powermean as pm
from powermean.fe import certificate_basis as cb
from powermean.fe.certificate_basis import producer_replay
from powermean.fe.connectivity import components
from powermean.fe.groups import encode_blocks
from powermean.interface import fe_dispatch
from powermean.results.result import Result
from powermean.testing import threeway_data


@contextlib.contextmanager
def _kernel_passes() -> Iterator[Counter[tuple[str, bool]]]:
    """Count the row kernel's runs by caller and ``audit`` flag, without patching.

    The audit declines when its helpers are replaced, so the count is read from
    the interpreter's call events instead.
    """
    code = cb._operational_rows.__code__
    passes: Counter[tuple[str, bool]] = Counter()
    previous = sys.getprofile()

    def profile(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code is code:
            caller = frame.f_back.f_code.co_name if frame.f_back else ""
            passes[(caller, bool(frame.f_locals.get("audit", False)))] += 1

    sys.setprofile(profile)
    try:
        yield passes
    finally:
        sys.setprofile(previous)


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


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("backend", ["python", "auto"])
@pytest.mark.parametrize(("omega", "tau"), [(0.5, 2.1), (1.0, 0.85)])
@pytest.mark.parametrize("order", ["pair_first", "pair_last"])
def test_a_root_fit_reduces_the_held_rows_once(
    omega: float, tau: float, order: str, backend: str
) -> None:
    # The default runs the compiled kernel where it is installed (R36): its
    # producer pass is not this Python kernel, and it is kept for the audit alike.
    compiled = backend == "auto" and find_spec(cb.NATIVE_ECHELON_MODULE_NAME)
    chosen: dict[str, Any] = {
        "solver_options": {"absorbed_options": {"basis_backend": backend}}
    }
    data = threeway_data("wz2", countries=20, years=5)
    formula = data.formula
    if order == "pair_last":
        slopes, terms = formula.split("|")
        first, *rest = (t.strip() for t in terms.split("+"))
        formula = f"{slopes}| {' + '.join([*rest, first])}"
    with pytest.MonkeyPatch.context() as patch:
        # The base route: the audit replays the producer's rows.
        patch.setattr(fe_dispatch, "producer_replay", contextlib.nullcontext)
        with _kernel_passes() as base:
            reference = pm.fit(
                formula, data.frame, omega=omega, tau=tau, cluster="pair", **chosen
            )
    with _kernel_passes() as passes:
        fit = pm.fit(
            formula, data.frame, omega=omega, tau=tau, cluster="pair", **chosen
        )
    assert base[("_operational_echelon", False)] == (0 if compiled else 1)
    assert base[("_audit_echelon", True)] == 1
    assert passes[("_operational_echelon", True)] == (0 if compiled else 1)
    assert passes[("_operational_echelon", False)] == 0
    assert passes[("_audit_echelon", True)] == 0
    assert fit.success
    assert fit.certificate is None
    assert (fit.provenance.status, fit.provenance.level) == (
        reference.provenance.status,
        reference.provenance.level,
    )
    for found, expected in zip(_arrays(fit), _arrays(reference), strict=True):
        np.testing.assert_array_equal(found, expected)


def test_a_convex_fit_keeps_the_plain_producer_pass() -> None:
    data = threeway_data("wz2", countries=12, years=4)
    with _kernel_passes() as passes:
        fit = pm.fit(
            data.formula,
            data.frame,
            omega=1.0,
            tau=1.5,
            cluster="pair",
            solver_options={"absorbed_options": {"basis_backend": "python"}},
        )
    assert fit.success
    assert fit.certificate is None
    assert passes[("_operational_echelon", True)] == 0
    assert passes[("_audit_echelon", True)] == 0


def _mapped(seed: int) -> tuple[tuple[npt.NDArray[np.intp], ...], int]:
    rng = np.random.default_rng(seed)
    blocks = encode_blocks(
        {
            "a": [f"a{v}" for v in rng.integers(0, 6, 40)],
            "b": [f"b{v}" for v in rng.integers(0, 5, 40)],
            "c": [f"c{v}" for v in rng.integers(0, 4, 40)],
        }
    )
    columns = cb._columns(blocks, cb._references(blocks, components(blocks.blocks)))
    mapped = tuple(c[b.codes] for c, b in zip(columns, blocks.blocks, strict=True))
    return mapped, int(columns[0].size)


def test_a_kept_replay_serves_only_its_exact_input_and_only_once() -> None:
    mapped, count = _mapped(1)
    plain = cb._audit_echelon(mapped, count)
    assert plain is not None
    marker: cb.Replay = (np.full(count, -7, dtype=np.intp), {}, ())
    with producer_replay():
        store = cb._REPLAYS.get()
        assert store is not None
        store[cb._replay_key(mapped, count)] = marker
        changed = tuple(np.array(a, copy=True) for a in mapped)
        changed[1][0] = changed[1][1]
        # Another input runs the kernel; the exact input takes the kept pass once.
        assert cb._audit_echelon(changed, count) is not marker
        assert cb._audit_echelon(mapped, count) is marker
        again = cb._audit_echelon(mapped, count)
    assert again is not None
    assert again is not marker
    assert again[0].tobytes() == plain[0].tobytes()
    assert again[2] == plain[2]
    # Outside the scope nothing is kept or taken.
    assert cb._REPLAYS.get() is None
    assert cb._audit_echelon(mapped, count) is not marker
