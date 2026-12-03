"""One forward observed action of the selected cancelled or mixed equation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgWarning

from powermean.fe._cancel_storage import FloatStorage
from powermean.fe.admission_records import WorkLog
from powermean.model.variance import CancelledFamily, FloatArray, PowerVariance
from powermean.solve.cancelled_certificate import (
    materialize_hessian, sparse_hessian,
)
from powermean.solve.cancelled_gamma import GammaInverse, inverse_available
from powermean.solve import cancelled_newton_slope
from powermean.solve.cancelled_sparse import dense_copy, sparse_factorize
from powermean.solve.convergence import EquationCheck
from powermean.solve.factorization import Factor, SingularJacobianError, factorize
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.newton_check import failed, index_check
from powermean.solve.sparse_matrix import SparseMatrix
from powermean.systems.identified import IdentifiedState


@dataclass(frozen=True, eq=False)
class CancelledNewtonCheck:
    """A final-only direction and the same-state work available to inference."""

    equation: EquationCheck
    correction: FloatStorage | None
    inverse: GammaInverse | None = None
    factor: Factor | None = None
    matrix: FloatArray | SparseMatrix | None = None
    dense_producer: bool = False


def check(
    state: IdentifiedState, tolerance: float, work: WorkLog,
    controls: AbsorbedOptions | None,
    variance: CancelledFamily,
) -> CancelledNewtonCheck:
    """Do not apply the direction or substitute a covariance transpose solve."""
    inverse, factor, matrix = None, None, None
    dense_producer = False
    try:
        correction = None
        if cancelled_newton_slope.available(state, controls):
            assert controls is not None
            try:
                correction, inverse = cancelled_newton_slope.solve(state, controls, variance, work)
            except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError, LinAlgWarning):
                # Declining the observed slope block or its reduced solve is
                # not a zero action. Reach the existing original-H factor.
                correction, inverse = None, None
        elif np.any(state.score) and controls is not None and inverse_available(state.design, controls):
            try:
                rows = state.full_state
                positive = bool((rows.k > 0).all())
                weights = rows.k if positive else (
                    rows.pi * rows.group_t[state.design.structure.sorted_codes]
                )
                inverse = work.run(
                    "newton_check_preconditioner",
                    lambda: GammaInverse(
                        state.design, weights, controls.absorb_max_sweeps,
                        weight=None if variance == PowerVariance(2) else weights,
                    ),
                )
                correction = work.run(
                    "newton_check_operator",
                    lambda: inverse.solve(state.score, state.jac_vec, action="general"),
                )
            except (ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError):
                # This is only an optional preconditioned proposal. Its refusal
                # must still reach the same original-H factor action below.
                inverse, correction = None, None
        if correction is None:
            matrix = sparse_hessian(state, work, "newton_check_hessian")
            if matrix is not None:
                factor = work.run(
                    "newton_check_sparse_lu",
                    lambda: sparse_factorize(matrix, -float("inf"), _estimate=False),
                )
                if factor is None:
                    matrix = dense_copy(matrix)
            else:
                matrix = materialize_hessian(state, work, "newton_check_hessian")
                dense_producer = True
            if factor is None:
                dense = matrix
                assert isinstance(dense, np.ndarray)
                factor = work.run(
                    "newton_check_lu",
                    lambda: factorize(dense, -float("inf"), _estimate=False),
                )
            correction = work.run("newton_check_solve", lambda: factor.solve(state.score))
        change = work.run("newton_check_index", lambda: state.design.matvec(correction))
        equation = index_check(change, np.ones(change.shape), tolerance)
        return CancelledNewtonCheck(
            equation, FloatStorage.store(correction), inverse, factor, matrix, dense_producer
        )
    except (
        ArithmeticError, ValueError, MemoryError, np.linalg.LinAlgError, SingularJacobianError
    ) as error:
        return CancelledNewtonCheck(
            failed(tolerance, f"original Newton action unavailable: {type(error).__name__}: {error}"),
            None,
        )
