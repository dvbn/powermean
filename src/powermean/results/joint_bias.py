"""Owned slope correction and provenance at an admitted joint BBP root."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

from powermean.fe._cancel_storage import FloatStorage
from powermean.model.variance import FloatArray

if TYPE_CHECKING:
    from powermean.inference.correction.selector import CellCovariance


class JointBiasPoint(NamedTuple):
    """Original, bias and corrected slopes on the reported scale."""

    uncorrected: FloatStorage
    bias: FloatStorage
    corrected: FloatStorage
    evaluation_point: str


@dataclass(frozen=True, slots=True)
class JointBias:
    """The attached sampling, work and result of one correction request."""

    request: str
    method: Literal["short_group", "cell"]
    sampling_name: str | None
    n_units: int | None
    point: JointBiasPoint | None = None
    error: str | None = None
    workspace: tuple[tuple[str, int], ...] = ()
    cell_covariance: CellCovariance | None = None

    @property
    def label(self) -> str:
        """Return the correction family for reporting."""
        return "BBP"

    def coefficients(self) -> FloatArray:
        """Return a view of the reported corrected slope vector."""
        if self.point is None:
            raise ValueError("the joint BBP coefficient correction is unavailable")
        return self.point.corrected.view()

    def to_dict(self) -> dict[str, object]:
        """Detach the correction's sampling, disposition and slope decomposition."""
        point = self.point
        status = (
            "failed"
            if self.error is not None
            else "withheld_unaccepted_root"
            if point is None
            else "applied"
        )
        result: dict[str, object] = {
            "request": self.request,
            "method": self.method,
            "sampling_name": self.sampling_name,
            "n_units": self.n_units,
            "status": status,
            "evaluation_point": None if point is None else point.evaluation_point,
            "covariance_point": None if point is None else "uncorrected_root",
            "covariance": (
                "matched_cell_available" if self.cell_covariance is not None
                else "original_requested_first_order"
            ),
            "workspace": dict(self.workspace),
        }
        if self.error is not None:
            result["reason"] = self.error
        if point is not None:
            result.update(
                uncorrected=tuple(point.uncorrected.view().tolist()),
                bias=tuple(point.bias.view().tolist()),
                corrected=tuple(point.corrected.view().tolist()),
            )
        return result
