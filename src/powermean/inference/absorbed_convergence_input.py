"""Current joint-FE input for one requested covariance, without certificate geometry."""

from __future__ import annotations

from dataclasses import dataclass

from powermean.fe.certificate_basis import CertificateBasis
from powermean.model.order_scale import OrderScale
from powermean.model.variance import FloatArray
from powermean.solve.absorbed_certificate_geometry import compact_hessian
from powermean.solve.absorbed_certificate_point import AdmittedPoint, FreshRows
from powermean.solve.absorbed_scale_request import CovarianceRequest
from powermean.solve.compact_matrix import CompactMatrix
from powermean.solve.sparse_matrix import SparseMatrix


@dataclass(frozen=True)
class RequestedGeometry:
    """Selected rows and design, with observed assembly only if explicitly needed."""

    point: AdmittedPoint
    rows: FreshRows
    basis: CertificateBasis
    design: FloatArray

    @property
    def n_slopes(self) -> int:
        """Number of fitted slope coordinates."""
        return int(self.design.shape[1])

    @property
    def dimension(self) -> int:
        """Number of slopes plus retained fixed-effect coordinates."""
        return self.n_slopes + self.basis.n_kept

    @property
    def hessian(self) -> CompactMatrix | SparseMatrix:
        """Assemble the observed matrix for an explicit reporting action."""
        return compact_hessian(self.design, self.rows.curvature, self.basis)


@dataclass(frozen=True)
class RequestedInput:
    """The real covariance request and reporting map at these rows."""

    geometry: RequestedGeometry
    order: OrderScale
    request: CovarianceRequest
