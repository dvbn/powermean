"""Detached joint convergence evidence and inputs for requested post-fit inference."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from powermean.data.raw import Column
from powermean.fe.absorb_numeric import checked_product
from powermean.fe.groups import Block, Grouping
from powermean.inference.absorbed_convergence import BreadInputs, requested_rows
from powermean.model.variance import FloatArray
from powermean.results.absorbed_geometry import RetainedRowsSnapshot, snapshot_rows
from powermean.results.absorbed_geometry_records import (
    RetainedBasisSnapshot,
    _capture_operational_basis,
    _OperationalBasisSnapshot,
    snapshot_basis,
)
from powermean.results.owned import owned_array
from powermean.solve.absorbed_certificate_point import WorkStep
from powermean.solve.convergence import ConvergenceCheck

if TYPE_CHECKING:
    from powermean.fe.certificate_basis import CertificateBasis
    from powermean.inference.absorbed_constant import ConstantRow
    from powermean.inference.bread import Bread
    from powermean.results.absorbed_retained import RetainedAbsorbedEnvelope
    from powermean.results.absorbed_sample import RetainedSampleSnapshot
    from powermean.solve.absorbed_convergence_records import FEConvergencePoint


@dataclass(frozen=True, slots=True)
class RetainedFEConvergence:
    """Performed checks, public disposition, and detached requested-bread inputs."""

    check: ConvergenceCheck
    accepted: bool
    status: str
    saturated: bool
    inference_error: str | None
    work: tuple[WorkStep, ...]
    basis: RetainedBasisSnapshot | _OperationalBasisSnapshot | None
    rows: RetainedRowsSnapshot | None
    fisher: FloatArray | None
    unusable_coefficients: tuple[str, ...] = ()

    def without_influence(self) -> RetainedFEConvergence:
        """Discard the numerical post-fit inputs while retaining their disposition."""
        if self.basis is None and self.rows is None and self.fisher is None:
            return self
        return replace(self, basis=None, rows=None, fisher=None)

    def numerical_basis(self) -> CertificateBasis:
        """Return the owned numerical coordinates for a newly requested action."""
        basis = self.basis
        if basis is None:
            raise ValueError("no numerical inference basis retained")
        return (
            basis.numerical_basis()
            if isinstance(basis, _OperationalBasisSnapshot)
            else basis.basis
        )

    def influence_rows(
        self,
        envelope: RetainedAbsorbedEnvelope,
        bread: Bread,
        *,
        legacy_constant: bool = False,
    ) -> tuple[FloatArray, ConstantRow | None]:
        """Evaluate only a newly requested bread from detached same-point inputs."""
        envelope.require_influence("influence")
        point, design, rows = envelope.selected_point, envelope.sample.design, self.rows
        if (
            not self.accepted
            or point is None
            or point.inner is None
            or design is None
            or rows is None
            or self.basis is None
        ):
            raise ValueError("the selected point has no retained inference inputs")
        fresh = rows.fresh_rows
        expected = None
        if bread == "expected" or legacy_constant:
            expected = (
                rows._expected_curvature()
                if self.fisher is None
                else checked_product(fresh.weights, self.fisher, "expected curvature")
            )
        curvature = expected if bread == "expected" else fresh.curvature
        assert curvature is not None
        saved = self.basis.grouping
        grouping = Grouping(
            tuple(
                Block(
                    block.name,
                    block._codes,
                    block._counts,
                    Column(np.arange(block.n_levels)),
                )
                for block in saved.blocks
            ),
            saved._positions,
        )
        initial = envelope.initial_scale
        cached = None
        if initial is not None and initial.request.bread == bread:
            cached = initial.influence
        return requested_rows(
            BreadInputs(
                design.matrix, self.numerical_basis(), fresh, point.inner, grouping
            ),
            curvature,
            bread,
            [],
            constant_weights=expected if legacy_constant else None,
            cached_rows=cached,
        )


def snapshot_convergence(
    record: FEConvergencePoint | ConvergenceCheck,
    sample: RetainedSampleSnapshot,
    *,
    keep_influence: bool,
) -> RetainedFEConvergence:
    """Retain the actual check, including failures before a point could be admitted."""
    if isinstance(record, ConvergenceCheck):
        if record.status != "equation_check_failed":
            raise ValueError("a point-free convergence record requires a failed replay")
        return RetainedFEConvergence(
            check=record,
            accepted=False,
            status=record.status,
            saturated=False,
            inference_error=None,
            work=(),
            basis=None,
            rows=None,
            fisher=None,
        )
    basis = None
    rows = None
    fisher = None
    if (
        keep_influence
        and record.accepted
        and record.rows is not None
        and record.point.n_slopes
    ):
        grouping = sample._final_grouping
        assert grouping is not None
        basis = _capture_operational_basis(
            record.basis, partition_key=sample.partition_key, grouping_snapshot=grouping
        ) or snapshot_basis(
            record.basis, partition_key=sample.partition_key, grouping_snapshot=grouping
        )
        rows = snapshot_rows(
            record.rows,
            response=sample._owned_response,
            q=record.point.q,
            variance=record.point.variance,
        )
        if record.evaluation is not None:
            fisher = owned_array(record.evaluation.fisher_curvature)
    return RetainedFEConvergence(
        record.check,
        record.accepted,
        record.status,
        record.saturated,
        record.inference_error,
        record.work,
        basis,
        rows,
        fisher,
        record.unusable_coefficients,
    )
