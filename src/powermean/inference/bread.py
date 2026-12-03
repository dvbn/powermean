"""Same-point bread-to-slope influence on the full nuisance basis, observed or expected.

``design/04_inference_and_effects.md``, Sections 1 and 2.2 (the bread is the observed
Jacobian; ``bread="expected"`` substitutes the expected information on joint systems,
the two coinciding at ``tau = 1``); ``design/02_computation.md``, Section 7;
``plan/evidence/M1_contract.txt``, rules B2, B3 and B6; decisions D51, D54 and D57.
Task M1.16, private: a retained-point computation, never another fit.

At one accepted coefficient point with the full joint design ``B = [X, E_J]`` (``X``
the scaled slopes, ``E_J`` the kept incidence of
:mod:`powermean.fe.certificate_basis`) and the raw weighted score multipliers ``b``, the
primitive score rows are ``s_i = b_i B_i``.  Under a bread ``H`` (the observed
``B' diag(C) B`` of the certificate, or the expected ``B' diag(C_e) B`` that
:class:`powermean.results.absorbed_geometry.ExpectedInformationInputs` assembles on the
SAME basis) the slope influence of row ``i`` is ``u_i = s_i H^-T E_s``: with
``W = H^-T E_s`` the first ``p`` columns of ``H^-T``,

    u_i = b_i (X_i W_X + (E_J)_i W_J) = b_i (X W_X + lift(embed(W_J)))_i

on EVERY row, slopes and nuisance alike: swapping a slope-only inverse while keeping
observed-residualized scores is not this.  ``W`` is formed by the accepted sparse
actions of the certificate: the equilibration ``s`` of ``H``, the scaled ordinary
``A = S^-1 H S^-1``, its transient LU factor (``factorized``, the ordinary options) and
the ``K`` transposed solves of ``slope_map``, ``W = S^-1 A^-T S^-1 E_s``.  The factor is
local to the call, its record kept as provenance; no live factor, dense inverse,
optimizer, recertification, ridge, pseudoinverse or fallback: a zero scale or a failed
factor refuses with its reason.  The reporting map is not applied here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from powermean.fe.absorb import absorb
from powermean.fe.absorb_numeric import PreparedWeights, fresh_check, prepare_weights
from powermean.fe.certificate_basis import (
    CertificateBasis,
    embed,
    lift,
)
from powermean.fe.groups import Grouping
from powermean.fe.reductions import group_sum
from powermean.model.rows import _immutable
from powermean.model.variance import FloatArray, _finite_result
from powermean.solve.absorbed_certificate_block import (
    Block,
    BlockFactor,
    block_factorized,
)
from powermean.solve.absorbed_certificate_factor import Calls, FactorRecord, SuperLU
from powermean.solve.absorbed_certificate_geometry import equilibration, scaled_ordinary
from powermean.solve.absorbed_certificate_sparse import slope_map
from powermean.solve.compact_assembly import kept_block
from powermean.solve.compact_matrix import CompactMatrix
from powermean.solve.sparse_matrix import SparseMatrix

if TYPE_CHECKING:
    from powermean.solve.absorbed_certificate_point import InnerControls

Bread = Literal["observed", "expected"]
BREADS: tuple[Bread, ...] = ("observed", "expected")


@dataclass(frozen=True, eq=False)
class SlopeMap:
    """``W = H^-T E_s`` under one bread, with the provenance of its transient factor.

    Attributes
    ----------
    bread : {"observed", "expected"}
        The bread ``H`` was.
    scale : array
        The equilibration ``s`` of ``H``.
    factor : FactorRecord
        The record of the ordinary factor of ``A`` (no live factor is kept).
    columns : array
        ``W``, ``(K + |J|) x K``, owned.
    """

    bread: Bread
    scale: FloatArray
    factor: FactorRecord
    columns: FloatArray


@dataclass(frozen=True, eq=False)
class BreadInfluence:
    """The slope influence rows of every row under one bread.

    Attributes
    ----------
    bread : {"observed", "expected"}
        The bread.
    slope_map : SlopeMap
        ``W`` and its provenance.
    influence : array
        ``u_i = b_i (B_i W)`` for every row, ``n x K``, owned.
    """

    bread: Bread
    slope_map: SlopeMap
    influence: FloatArray


def _bread(bread: object) -> Bread:
    """``"observed"`` or ``"expected"``."""
    if bread not in BREADS:
        raise ValueError("bread must be 'observed' or 'expected'")
    found: Bread = "observed" if bread == "observed" else "expected"
    return found


def slope_map_of(
    hessian: SparseMatrix | CompactMatrix,
    n_slopes: int,
    *,
    bread: Bread,
    block: Block | None = None,
) -> SlopeMap:
    """``W = H^-T E_s`` for the full joint ``H`` of a bread, by the accepted actions.

    Parameters
    ----------
    hessian : SparseMatrix or CompactMatrix
        ``H``, square over the slopes and the kept nuisance coordinates.
    n_slopes : int
        ``K``, the number of slopes, at least one.
    bread : {"observed", "expected"}
        Which bread ``H`` is; recorded.
    block : tuple of int, optional
        Contiguous kept categorical block eligible for analytical elimination.

    Returns
    -------
    SlopeMap
        ``W`` and the provenance of the transient factor.

    Raises
    ------
    ValueError
        ``K`` outside ``1 .. dimension``, a zero row or column of ``H`` (no scale), or
        a factor that was refused or failed, with its reason.
    FloatingPointError
        A scaled entry or a column of ``W`` that is not representable.
    """
    found, _ = _slope_map_and_factor(hessian, n_slopes, bread=bread, block=block)
    return found


def _slope_map_and_factor(
    hessian: SparseMatrix | CompactMatrix,
    n_slopes: int,
    *,
    bread: Bread,
    block: Block | None,
) -> tuple[SlopeMap, SuperLU]:
    """Form the slope map and make its transient factor available to the caller."""
    kind = _bread(bread)
    if type(hessian) not in (SparseMatrix, CompactMatrix):
        raise TypeError("hessian must be a SparseMatrix or CompactMatrix")
    size = hessian.shape[0]
    if hessian.shape != (size, size) or not 1 <= n_slopes <= size:
        raise ValueError("the slopes must be a nonempty leading block of the Hessian")
    if block is None and isinstance(hessian, CompactMatrix):
        block = hessian.raw.block
    scale = equilibration(hessian)
    ordinary = scaled_ordinary(hessian, scale)
    record, factor = block_factorized(
        ordinary,
        "ordinary",
        block,
        allowance=None,
        transpose_only=True,
    )
    if factor is None:
        raise ValueError(f"the {kind} bread has no factor: {record.reason}")
    columns = slope_map(factor, scale, n_slopes, Calls())
    return (
        SlopeMap(kind, scale, record, _immutable(_finite_result(columns, "slope map"))),
        factor,
    )


def bread_influence(
    design: FloatArray, basis: CertificateBasis, b: FloatArray, columns: FloatArray
) -> FloatArray:
    """``u_i = b_i (X_i W_X + lift(embed(W_J))_i)`` on every row; owned.

    Parameters
    ----------
    design : array
        ``X``, one row per row of the grouping, ``K`` columns.
    basis : CertificateBasis
        The kept nuisance coordinates ``J`` of the same rows.
    b : array
        The raw weighted score multipliers, one per row.
    columns : array
        ``W``, ``(K + |J|) x K``.

    Raises
    ------
    ValueError
        Shapes that do not match the rows, the slopes and ``J``.
    FloatingPointError
        A lifted nuisance term or an influence entry that is not representable.
    """
    rows, k = design.shape
    if b.shape != (rows,) or columns.shape != (k + basis.n_kept, k) or not k:
        raise ValueError("the design, the scores and the slope map are not aligned")
    if basis.grouping.n_rows != rows:
        raise ValueError("the basis belongs to other rows")
    nuisance = lift(basis, embed(basis, columns[k:]))
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        full: FloatArray = design @ columns[:k] + nuisance
        found: FloatArray = b[:, None] * full
    return _immutable(_finite_result(found, "influence row"))


def _expected_slope_rows(
    design: FloatArray,
    grouping: Grouping,
    scores: FloatArray,
    weights: FloatArray,
    inner: InnerControls | None,
) -> FloatArray | None:
    """Use iterative within regression after fresh checks on the original columns."""
    if inner is None:
        return None
    try:
        # An admitted positive expected metric uses the original nuisance span.
        # The factored path owns support and range decisions at its boundaries.
        if not (weights > 0).all():
            return None
        prepared = prepare_weights(grouping, weights)
        absorbed = absorb(
            design,
            prepared,
            tuple(f"x{j}" for j in range(design.shape[1])),
            tolerance=inner.tolerance,
            max_sweeps=inner.max_sweeps,
            acceleration=inner.acceleration,
            _allow_direct=False,
        )
        if not absorbed.converged:
            return None
        return checked_within_rows(design, prepared, absorbed.residual, scores, inner)
    except (ValueError, FloatingPointError, MemoryError, np.linalg.LinAlgError):
        return None


def checked_within_rows(
    design: FloatArray,
    prepared: PreparedWeights,
    within: FloatArray,
    scores: FloatArray,
    inner: InnerControls,
    *,
    gram: FloatArray | None = None,
) -> FloatArray | None:
    """Check the small solve against the original slope and all level equations."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        weighted = prepared.weights[:, None] * within
        if gram is None:
            gram = within.T @ weighted
        original = design.T @ weighted
    del weighted
    if not (np.isfinite(gram).all() and np.isfinite(original).all()):
        return None
    identity = np.eye(design.shape[1])
    inverse = np.linalg.solve(gram, identity)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        gap = original @ inverse.T - identity
        actions = within @ inverse.T
    if (
        not np.isfinite(gap).all()
        or np.max(np.abs(gap)) > inner.tolerance
        or fresh_check(actions, prepared).maximum > inner.tolerance
    ):
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        actions *= scores[:, None]
    return _immutable(_finite_result(actions, "within influence"))


def same_point_influence(
    design: FloatArray,
    basis: CertificateBasis,
    b: FloatArray,
    hessian: SparseMatrix | CompactMatrix,
    *,
    bread: Bread,
) -> BreadInfluence:
    """The slope influence of every row under the bread ``hessian`` (module docstring).

    Parameters
    ----------
    design, basis, b
        The same-point design, kept nuisance coordinates and score multipliers.
    hessian : SparseMatrix or CompactMatrix
        The bread on the same full basis: the certificate's observed ``H`` or the
        retained expected information.
    bread : {"observed", "expected"}
        Which it is; recorded.
    """
    k = int(design.shape[1])
    found = slope_map_of(hessian, k, bread=bread, block=kept_block(basis, k))
    return BreadInfluence(
        found.bread, found, bread_influence(design, basis, b, found.columns)
    )


__all__ = [
    "BREADS",
    "Bread",
    "BreadInfluence",
    "SlopeMap",
    "bread_influence",
    "same_point_influence",
    "slope_map_of",
]


def checked_factor_rows(
    design: FloatArray,
    basis: CertificateBasis,
    scores: FloatArray,
    curvature: FloatArray,
    hessian: SparseMatrix | CompactMatrix,
    *,
    bread: Bread,
    inner: InnerControls,
    _shared: tuple[FloatArray, FactorRecord, SuperLU] | None = None,
) -> tuple[FloatArray, tuple[SlopeMap, SuperLU] | None]:
    """Check the fallback transpose action in the original slope and FE equations."""
    k = design.shape[1]
    if _shared is None:
        factor_map, factor = _slope_map_and_factor(
            hessian, k, bread=bread, block=kept_block(basis, k)
        )
    else:
        scale, record, factor = _shared
        columns = slope_map(factor, scale, k, Calls())
        factor_map = SlopeMap(bread, scale, record, _immutable(columns))
    columns = factor_map.columns
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        action = design @ columns[:k] + lift(basis, embed(basis, columns[k:]))
        weighted = curvature[:, None] * action
        identity = np.eye(k)
        slope_error = np.abs(design.T @ weighted - identity)
        # Componentwise backward error of B' C B W = I_s. Form |B| |W|
        # before cancelling the slope and FE pieces in B W. For a level
        # supported on one row, a nonzero rounded cancellation residual has
        # relative error one if incorrectly measured against |C B W|.
        absolute_design = np.abs(design)
        row_scale = absolute_design @ np.abs(columns[:k])
        row_scale += lift(basis, embed(basis, np.abs(columns[k:])))
        row_scale *= np.abs(curvature)[:, None]
        slope_bound = inner.tolerance * (identity + absolute_design.T @ row_scale)
        if not np.all(slope_error <= slope_bound):
            raise FloatingPointError(
                f"the {bread} bread factor misses the original slope equations"
            )
        for block, positions in zip(
            basis.grouping.blocks, basis.positions, strict=True
        ):
            kept = positions >= 0
            sums = group_sum(weighted, block.codes, block.n_levels)[kept]
            magnitude = group_sum(row_scale, block.codes, block.n_levels)[kept]
            if not np.isfinite(magnitude).all() or not np.all(
                np.abs(sums) <= inner.tolerance * magnitude
            ):
                raise FloatingPointError(
                    f"the {bread} bread factor misses an original effect equation"
                )
        influence = _immutable(
            _finite_result(scores[:, None] * action, "influence row")
        )
    # A distinct reporting RHS would start on the originally requested backend.
    share = (
        None
        if isinstance(factor, BlockFactor) and factor.fallback_detail is not None
        else (factor_map, factor)
    )
    return influence, share
