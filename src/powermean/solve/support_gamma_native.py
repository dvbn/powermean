"""Optional exact modular selection; every decline resumes the Python selector."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from sys import getsizeof
from typing import Protocol, cast

Tail = tuple[tuple[int, int], ...]
Selection = tuple[int | None, int, Tail | None]


class Selector(Protocol):
    """One repair's private native cache, never shared between fits."""

    @property
    def bytes_reserved(self) -> int:
        """Charged fixed native arrays and object/allocation headers."""
        ...

    def select(self, row: dict[int, int]) -> Selection | None:
        """Exact pivot, work and normalized tail, or an optional decline."""
        ...

    def seed(self, tails: dict[int, Tail]) -> bool:
        """Restore the unchanged Python forest after a chart released the cache."""
        ...


def selector(width: int, entries: int, budget: int) -> Selector | None:
    """Offer a bounded accelerator without reserving from the Python fallback."""
    if not (0 < width <= (1 << 31) - 1 and 0 <= entries <= (1 << 31) - 1):
        return None
    required = 20 * width + 8 * entries + 1024
    if required > budget:
        return None
    try:
        module = importlib.import_module("powermean._native.basis._echelon_cpp")
        build = cast(
            "Callable[[int, int, int], Selector] | None",
            getattr(module, "GammaSelector", None),
        )
        if build is None:
            return None
        found = build(width, entries, budget)
        if not callable(getattr(found, "seed", None)) or not callable(
            getattr(found, "select", None)
        ):
            return None
        return found if found.bytes_reserved == required else None
    except (
        AttributeError,
        ImportError,
        MemoryError,
        OverflowError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        return None


def select(native: Selector, row: dict[int, int]) -> Selection | None:
    """Decline a failed offer without changing the authoritative Python tails."""
    try:
        return native.select(row)
    except (
        AttributeError,
        MemoryError,
        OverflowError,
        RuntimeError,
        TypeError,
        ValueError,
    ):
        return None


def _row_bytes(row: dict[int, int]) -> int:
    return getsizeof(row) + sum(getsizeof(k) + getsizeof(v) for k, v in row.items())


class SelectionContext:
    """Keep Python tails authoritative and charge every native-cache lifetime."""

    def __init__(
        self,
        width: int,
        entries: int,
        budget: int,
        fallback: Callable[[dict[int, int], dict[int, Tail]], tuple[int | None, int]],
    ) -> None:
        """Open an offer; allocate only after checking current Python storage."""
        self._width, self._entries, self._budget = width, entries, budget
        self._fallback = fallback
        self._held = 0
        self._disabled = False
        self._native: Selector | None = None

    def release(self) -> None:
        """Drop native arrays before either floating or exact chart factorization."""
        self._native = None

    def _offer(self, row: dict[int, int], tails: dict[int, Tail]) -> Selector | None:
        native_bytes = 20 * self._width + 8 * self._entries + 1024
        # New normalized pairs contain only nonnegative int31 keys/values. 128
        # bytes per pair covers both integers, the pair, and its outer tuple slot.
        possible = 128 * self._width + 128
        # Allow both old/new dict tables during a resize, including small-dict
        # growth. The per-selected-row charge also covers list spare capacity.
        python_bytes = self._held + 6 * getsizeof(tails) + _row_bytes(row) + possible
        available = self._budget - python_bytes
        if native_bytes > available:
            return None
        native = self._native
        if native is None:
            native = selector(self._width, self._entries, available)
            if native is not None and not native.seed(tails):
                return None
        return native

    def select(
        self, row: dict[int, int], tails: dict[int, Tail]
    ) -> tuple[int | None, int]:
        """Choose the same pivot/work/tail, declining only the optional offer."""
        if not self._disabled:
            try:
                self._native = self._offer(row, tails)
                found = None if self._native is None else select(self._native, row)
                if found is not None:
                    pivot, work, tail = found
                    if pivot is not None and (tail is None or pivot in tails):
                        raise ValueError("Invalid optional selector pivot")
                    answer = (pivot, work)
                    if pivot is not None and tail is not None:
                        held = self._held + _row_bytes(row) + 192 + getsizeof(tail)
                        held += sum(
                            getsizeof(pair) + getsizeof(pair[0]) + getsizeof(pair[1])
                            for pair in tail
                        )
                        # Finish all optional allocating bookkeeping before the
                        # authoritative forest is changed or Python replays.
                        tails[pivot] = tail
                        self._held = held
                    return answer
            except (
                AttributeError,
                MemoryError,
                OverflowError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                pass
            self.release()
            self._disabled = True
        return self._fallback(row, tails)
