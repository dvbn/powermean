"""Joint BBP coefficient bias from the fit's admitted score and Jacobian."""

from collections.abc import Callable

import numpy as np
from scipy.sparse import csr_matrix, hstack  # type: ignore[import-untyped]

from powermean.fe._cancel_storage import IndexArray
from powermean.fe.certificate_basis import CertificateBasis
from powermean.inference.correction._joint_contractions import (
    _GROUPS_PER_SOLVE,
    _PAIR_TILE_ENTRIES,
    joint_contractions,
    joint_union_contractions,
)
from powermean.inference.correction._joint_rows import joint_derivatives
from powermean.inference.correction.budget import BiasBounds, enforce
from powermean.inference.correction.grouped_pairs import GroupedCellPairs
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance
from powermean.solve.absorbed_certificate import FEPointCertificate
from powermean.solve.absorbed_certificate_block import block_factorized
from powermean.solve.absorbed_certificate_factor import Calls, SuperLU
from powermean.solve.absorbed_certificate_geometry import (
    compact_hessian,
    equilibration,
    one_norm,
    scaled_ordinary,
)
from powermean.solve.absorbed_certificate_sparse import conditioning
from powermean.solve.absorbed_convergence_records import FEConvergencePoint
from powermean.solve.compact_assembly import kept_block


def _identified_design(design: FloatArray, basis: CertificateBasis) -> csr_matrix:
    """Use every retained effect in the fit's independent incidence chart."""
    n = design.shape[0]
    rows = []
    columns = []
    for b, positions in zip(basis.grouping.blocks, basis.positions, strict=True):
        coordinate = positions[b.codes]
        present = np.flatnonzero(coordinate >= 0)
        rows.append(present)
        columns.append(coordinate[present])
    row, column = np.concatenate(rows), np.concatenate(columns)
    nuisance = csr_matrix((np.ones(row.size), (row, column)), shape=(n, basis.n_kept))
    return hstack((csr_matrix(design), nuisance), format="csr")


def _jacobian_solve(
    certificate: FEPointCertificate | FEConvergencePoint,
    design: FloatArray,
    curvature: FloatArray,
    rcond_min: float,
    allowance: int | None,
) -> tuple[Callable[[FloatArray], FloatArray], bool]:
    """Use an owned observed Newton factor when one is already at this point."""
    basis = certificate.basis
    geometry = (
        certificate.geometry if isinstance(certificate, FEPointCertificate) else None
    )
    action = certificate.newton if isinstance(certificate, FEConvergencePoint) else None
    saved = None if action is None else action.factor
    factor: SuperLU | None
    if saved is not None:
        scale, factor = saved.scale, saved.factor
        ordinary = scaled_ordinary(saved.matrix, scale)
    else:
        if (
            geometry is not None
            and geometry.ordinary is not None
            and geometry.scale is not None
        ):
            ordinary, scale = geometry.ordinary, geometry.scale
        else:
            hessian = compact_hessian(design, curvature, basis)
            scale = equilibration(hessian)
            ordinary = scaled_ordinary(hessian, scale)
        record, factor = block_factorized(
            ordinary,
            "ordinary",
            kept_block(basis, design.shape[1]),
            allowance=allowance,
        )
        if factor is None:
            raise FloatingPointError(record.reason)
    measures = (
        certificate.measures if isinstance(certificate, FEPointCertificate) else None
    )
    if measures is None or not measures.rcond > rcond_min:
        _, _, reason = conditioning(
            factor, one_norm(ordinary), ordinary.shape[0], rcond_min, Calls()
        )
        if reason:
            raise FloatingPointError(reason)

    def solve(rhs: FloatArray) -> FloatArray:
        divisor = scale[:, None] if rhs.ndim == 2 else scale
        return factor.solve(rhs / divisor) / divisor

    return solve, saved is not None


def evaluate_joint_bias(
    certificate: FEPointCertificate | FEConvergencePoint,
    unit_codes: IndexArray,
    n_units: int,
    *,
    cell: bool,
    rcond_min: float,
    bounds: BiasBounds,
    factor_allowance: int | None,
    union: GroupedCellPairs | None = None,
) -> tuple[FloatArray, FloatArray | None, tuple[tuple[str, int], ...]]:
    """Evaluate C.5 or C.6 at the original point before reporting the slopes."""
    point, basis, rows = certificate.point, certificate.basis, certificate.rows
    design, variance = point.sample.design, point.variance
    if (
        not certificate.accepted
        or rows is None
        or design is None
        or not point.n_slopes
        or certificate.saturated
        or variance is None
    ):
        raise ValueError("joint BBP needs a nonsaturated root with identified slopes")
    if not isinstance(variance, (PowerVariance, NB2Variance)):
        raise ValueError("joint BBP requires a built-in working variance")
    geometry = (
        certificate.geometry if isinstance(certificate, FEPointCertificate) else None
    )
    # A full Gamma admission may already have shifted the slope by an FE
    # constant. The shift preserves slope coordinates and fitted indices.
    matrix = design.matrix if geometry is None else geometry.design
    n, slopes = matrix.shape
    dimension = slopes + basis.n_kept
    width = slopes + len(basis.grouping.blocks)
    # Own one full-chart inner covariance, the product increment, the factor and
    # bounded influence batches. The design and membership remain sparse.
    tile_entries = min(n * width**2, max(_PAIR_TILE_ENTRIES, width**2))
    if union is not None and union.one_way is not None:
        unit_codes = union.one_way
        n_units = int(unit_codes.max()) + 1
    streamed_union = union is not None and union.union is not None
    batch = min(dimension if streamed_union else n_units, _GROUPS_PER_SOLVE)
    required = 8 * (
        16 * dimension**2 + n * (24 + 12 * width) + 6 * batch * dimension + tile_entries
    )
    work = 128 * (dimension**3 + n_units * dimension**2 + n * (width**2 + width + 1))
    if union is not None:
        required += union.reserved_bytes
        if streamed_union:
            required += 8 * (4 * dimension**2 + n * (6 + width))
            work += 128 * (
                3 * dimension**3 + dimension * (union.work_per_column + n * (width + 1))
            )
    enforce(required, work, bounds)
    solve, reused = _jacobian_solve(
        certificate, matrix, rows.curvature, rcond_min, factor_allowance
    )
    derivatives = joint_derivatives(
        rows.b, rows.curvature, point.q, variance, cell=cell
    )
    identified = _identified_design(matrix, basis)
    if union is not None and streamed_union:
        result = joint_union_contractions(identified, union, rows.b, derivatives, solve)
    else:
        result = joint_contractions(identified, unit_codes, rows.b, derivatives, solve)
    with np.errstate(over="raise", invalid="raise"):
        bias = solve(result.first + 0.5 * result.second)
    if not np.isfinite(bias).all():
        raise FloatingPointError("the joint BBP bias is not representable")
    pair_diagnostics = (
        () if union is None else (("ordered_pairs", union.n_pairs), ("pair_visits", union.visits))
    )
    diagnostics = (
        ("total_bytes", required),
        ("work_units", work),
        ("max_bytes", bounds.max_bytes),
        ("max_work_units", bounds.max_work_units),
        ("identified_dimension", dimension),
        ("reused_observed_factor", int(reused)),
        *pair_diagnostics,
    )
    selected_covariance = (
        result.inner_covariance[:slopes, :slopes].copy() if cell else None
    )
    return bias[:slopes].copy(), selected_covariance, diagnostics
