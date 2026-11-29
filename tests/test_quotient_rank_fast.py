"""The fast exact quotient_rank against the row-by-row reference elimination."""

from __future__ import annotations

import numpy as np
import pytest

from powermean.fe import admission_incidence as incidence
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancel import cancel_structure


def _structure(seed: int) -> object:
    rng = np.random.default_rng(seed)
    blocks = int(rng.choice([0, 1, 2, 2, 3, 3, 4]))
    groups = int(rng.integers(1, 80))
    sizes = rng.integers(1, int(rng.integers(2, 9)), size=groups)
    cancel = rng.permutation(np.repeat(np.arange(groups), sizes))
    n = cancel.size
    retained: list[np.ndarray] = []
    for b in range(blocks):
        levels = int(rng.integers(1, 30))
        mode = seed % 5
        if mode == 1 and b == blocks - 1 and b:
            labels = retained[0] % max(2, levels // 3)
        elif mode == 2 and b == blocks - 1 and b >= 2:
            labels = (retained[0] + retained[1]) % levels
        elif mode == 3:
            labels = np.minimum(rng.geometric(0.15, n) - 1, levels - 1)
        elif mode == 4 and b == 0:
            labels = cancel % levels
        else:
            labels = rng.integers(0, levels, n)
        retained.append(np.asarray(labels))
    return cancel_structure(cancel, retained)


def _both(structure: object) -> tuple[object, ...]:
    out = []
    for function in (incidence.quotient_rank_reference, incidence.quotient_rank):
        work = WorkLog()
        try:
            found: object = function(structure, work)  # type: ignore[arg-type]
        except ValueError as error:
            found = repr(error)
        out.append((found, work.snapshot()))
    return tuple(out)


@pytest.mark.parametrize("seed", range(160))
def test_identical_to_the_reference(seed: int) -> None:
    reference, fast = _both(_structure(seed))
    assert fast == reference


@pytest.mark.parametrize("seed", range(0, 160, 7))
def test_identical_without_int64_room(
    seed: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(incidence, "_INT64_ROOM", 5)
    reference, fast = _both(_structure(seed))
    assert fast == reference


def test_non_unit_pivots_and_batch_pruning() -> None:
    rng = np.random.default_rng(77)
    n = 3000
    cancel = np.repeat(np.arange(600), 5)
    first = rng.integers(0, 60, n)
    structures = [
        cancel_structure(cancel, [first, rng.integers(0, 40, n)]),
        cancel_structure(cancel, [first, first % 20]),
    ]
    for structure in structures:
        reference, fast = _both(structure)
        assert fast == reference
    found = incidence.quotient_rank(structures[0], WorkLog())
    assert any(
        dict(row)[p] != 1 for p, row in zip(found.kept, found.echelon, strict=True)
    )


def _collinear() -> object:
    rng = np.random.default_rng(77)
    n = 3000
    first = rng.integers(0, 60, n)
    return cancel_structure(np.repeat(np.arange(600), 5), [first, first % 20])


@pytest.mark.parametrize(
    "seam", ["_batch_spanned", "_RationalReducer.remainders", "_batch_proposal"]
)
def test_an_allocation_failure_in_the_batch_declines_to_the_row_reducer(
    seam: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    structure = _collinear()
    reference, _ = _both(structure)
    calls: list[int] = []

    def failing(*_args: object, **_kwargs: object) -> object:
        calls.append(1)
        raise MemoryError

    owner, _, name = seam.rpartition(".")
    target = getattr(incidence, owner) if owner else incidence
    monkeypatch.setattr(target, name, failing)
    work = WorkLog()
    fast = incidence.quotient_rank(structure, work)  # type: ignore[arg-type]
    assert (fast, work.snapshot()) == reference
    assert len(calls) == 1  # batching is disabled after the first decline
