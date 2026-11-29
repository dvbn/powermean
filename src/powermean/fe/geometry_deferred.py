"""Point-owned explicit views for geometry proved without a dense Gram.

Only a caller of a dense-view property pays for that view. The fit-local work
log records each actual materialization; no array is cached across requests or
fits. The original design and quotient retain their existing ownership rules.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import numpy as np

from powermean.fe._cancel_storage import FloatStorage, IndexArray, IndexStorage
from powermean.fe.admission_incidence import QuotientRank
from powermean.fe.admission_records import AdmissionWork, WorkLog
from powermean.fe.geometry_gram import geometry_gram, reserve_geometry
from powermean.fe.geometry_storage import _normalize_column_sign
from powermean.fe.retained import CenteredDesign
from powermean.model.variance import FloatArray

_Result = TypeVar("_Result")


def selected_null_basis(
    k: int, quotient: QuotientRank, columns: IndexArray, n_columns: int
) -> FloatArray:
    """The unchanged null basis on the exact quotient's original coordinates."""
    active = columns[columns < k]
    omitted = np.setdiff1d(np.arange(k), active, assume_unique=True)
    kept = quotient.kept
    held = set(kept)
    others = [c for c in range(len(quotient.witnesses)) if c not in held]
    null_basis = np.zeros((n_columns, len(others) + omitted.size), dtype=np.float64)
    null_basis[omitted, np.arange(omitted.size)] = 1.0
    for out, c in enumerate(others, start=int(omitted.size)):
        null_basis[k + c, out] = 1.0
        for position, numerator, denominator in quotient.witnesses[c]:
            null_basis[k + kept[position], out] = -(numerator / denominator)
        null_basis[:, out] = _normalize_column_sign(null_basis[:, out])
    return null_basis


@dataclass(frozen=True, eq=False)
class DeferredGramStorage:
    """Original canonical Gram, evaluated only on an explicit view request."""

    design: CenteredDesign
    max_bytes: int
    work: WorkLog

    @property
    def shape(self) -> tuple[int, int]:
        """The same full Gram shape as the ordinary owned storage."""
        return self.design.n_columns, self.design.n_columns

    def view(self) -> FloatArray:
        """Build a detached immutable canonical Gram, recording the actual work."""
        return self.work.run(
            "geometry_gram_materialization",
            lambda: geometry_gram(self.design, max_bytes=self.max_bytes)[0],
        )

    def materialize(self, name: str, action: Callable[[], _Result]) -> _Result:
        """Charge an explicit map or matrix materialization at its caller."""
        reserve_geometry(self.design, self.max_bytes)
        return self.work.run(name, action)

    def materialization_work(self) -> AdmissionWork:
        """A fresh snapshot, including requests made after structural admission."""
        return AdmissionWork(
            tuple(
                count
                for count in self.work.snapshot().counts
                if count.name.startswith("geometry_")
            )
        )


@dataclass(frozen=True, eq=False)
class DeferredNullStorage:
    """Original exact-witness null map, not allocated by ordinary admission."""

    n_slopes: int
    quotient: QuotientRank
    columns: IndexStorage
    n_columns: int
    work: WorkLog
    design: CenteredDesign
    max_bytes: int

    @property
    def shape(self) -> tuple[int, int]:
        """The unchanged full null-basis shape."""
        return self.n_columns, self.n_columns - self.columns.view().size

    def view(self) -> FloatArray:
        """Build the original map from its immutable witnesses and record it."""
        reserve_geometry(self.design, self.max_bytes)
        matrix = self.work.run(
            "geometry_null_basis_materialization",
            lambda: selected_null_basis(
                self.n_slopes, self.quotient, self.columns.view(), self.n_columns
            ),
        )
        return FloatStorage.store(matrix).view()
