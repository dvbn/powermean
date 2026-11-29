"""Implicit unit-multiplier tau=2 criterion for the shared Newton attempt.

01 Section 5.2 and 03 Sections 3.1--3.3: ordinary centering gives
S=B't and H=B'diag(t)B at tau=2, t=z exp(-q). The criterion used here is
sum(t)/n, with gradient -B_id't/n and Hessian B_id'diag(t)B_id/n. The original
unnormalized cancelled equations remain in systems.cancelled for fresh caller
assessment; this optimization loss makes no certificate or existence decision.

The accepted row_components kernel supplies t, including its log-scale checks.
No cancellation row/group equations or ownership machinery are duplicated.
An admitted positive Gamma metric can use a checked inverse of the row curvature.
The factor fallback writes curvature into the provider's d-by-d buffer,
assembled from rows where ``systems.cancelled.assembled_jacobian`` applies and
formed one implicit column at a time otherwise. Where the sparse producer applies
(:mod:`powermean.solve.cancelled_sparse`) the same matrix is assembled sparse,
written into the buffer, and held for the provider's inner solve.

Admission covers the complete evaluation, including its earliest raw product.
Setup's raw helper reserves a loss; search's raw direction reserves its first
loss_gradient. The corresponding loss consumes that reservation. Later trials
and derivative updates charge normally. A failed product stays charged even
when no row kernel ran. A new loss instance starts each attempt, with one shared
Budget across retries; reservations never cross attempts.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Literal, NamedTuple, NotRequired, TypedDict, Unpack

import numpy as np

from powermean.fe._cancel_storage import finite_product
from powermean.fe.admission_records import WorkLog
from powermean.fe.cancel import to_sorted
from powermean.model.variance import FloatArray, PowerVariance
from powermean.solve.cancelled_gamma import (
    INVERSE_ERRORS,
    GammaInverse,
    inverse_available,
)
from powermean.solve.cancelled_gamma_support import GammaSupport
from powermean.solve.cancelled_operator import CancelledOperator, CancelledProblem
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.point_loss import Budget, Call
from powermean.solve.sparse_matrix import SparseMatrix
from powermean.systems._cancel_rows import RowComponents, row_components
from powermean.systems.cancelled import assembled_jacobian, gamma_score


class CancelledCall(TypedDict):
    """Exact single-output provider keywords on this implicit carrier."""

    coef: FloatArray
    X: CancelledOperator
    y: FloatArray
    sample_weight: FloatArray | None
    l2_reg_strength: float
    n_threads: int
    raw_prediction: NotRequired[FloatArray | None]


class CancelledHessianCall(CancelledCall):
    """Actual provider-owned derivative buffers, written in place."""

    gradient_out: FloatArray
    hessian_out: FloatArray


@dataclass(frozen=True)
class GammaAttemptControls:
    """Fit-owned controls and work ledger for the absorbed Gamma attempt."""

    absorption: AbsorbedOptions
    work: WorkLog
    support: GammaSupport


class GammaDerivatives(NamedTuple):
    """The gradient and its actual row metric at one provider derivative call."""

    gradient: FloatArray
    rows: FloatArray
    sorted_rows: FloatArray


class SingleOutput:
    """The provider's loss metadata; no pointwise provider method is invoked."""

    is_multiclass: Literal[False] = False
    n_classes: None = None


def _buffer(values: FloatArray, shape: tuple[int, ...]) -> None:
    """Require the actual writable float64 provider buffer with its exact shape."""
    if values.dtype != np.dtype(np.float64) or values.shape != shape:
        raise ValueError("provider derivative buffer has the wrong dtype or shape")
    if not values.flags.writeable:
        raise ValueError("provider derivative buffers must be writable")


def _column_hessian(
    operator: CancelledOperator, rows: FloatArray, hess: FloatArray
) -> None:
    """Write ``B_id'diag(t)B_id/n`` into ``hess``, one implicit column at a time."""
    basis = np.zeros(operator.shape[1], dtype=np.float64)
    for j in range(basis.size):
        basis[j] = 1.0
        column = operator.matvec(basis)
        column *= rows
        hess[:, j] = finite_product(operator.rmatvec(column) / rows.size)
        basis[j] = 0.0


class CancelledLinearLoss:
    """The audited single-output linear-loss ABI on a genuine implicit operator.

    Parameters
    ----------
    problem : CancelledProblem
        Owned unit-weight tau=2 problem with explicit coordinates and resource plan.
    budget : Budget
        The solve-wide budget, shared without reset across actual retry attempts.

    Notes
    -----
    The provider uses base_loss only for is_multiclass/n_classes and this object's
    fit_intercept. It calls the four methods below; no carried dense loss method,
    provider solve/fallback, multinomial branch or implicit conversion is used.
    """

    fit_intercept: Literal[False] = False

    def __init__(
        self,
        problem: CancelledProblem,
        budget: Budget,
        gamma: GammaAttemptControls | None = None,
    ) -> None:
        self.problem = problem
        self.budget = budget
        self.base_loss = SingleOutput()
        self._raw_kind: Literal["loss", "loss_gradient"] = "loss"
        self._prepaid: Call | None = None
        # The sparse form of the Hessian last written to the provider's buffer, for
        # the provider's inner solve (``newton_convex``); None on the dense route.
        self.sparse_hessian: SparseMatrix | None = None
        geometry = problem.operator.geometry
        self.gamma = (
            gamma
            if gamma is not None
            and geometry is not None
            and inverse_available(geometry, gamma.absorption)
            and gamma.support.proven
            else None
        )

    def _admit(self, kind: Call) -> None:
        """Consume one successful raw reservation, or charge before any new work."""
        if self._prepaid is None:
            self.budget.charge(kind)
        elif self._prepaid != kind:
            raise ValueError("a raw product reservation must precede its matching loss")
        self._prepaid = None

    def weight_intercept_raw(
        self, coef: FloatArray, design: CancelledOperator
    ) -> tuple[FloatArray, float, FloatArray]:
        """Reserve BEFORE B_id coef; both start and direction exclude the offset."""
        if design is not self.problem.operator or self._prepaid is not None:
            raise ValueError(
                "raw prediction needs the bound operator and no pending loss"
            )
        kind = self._raw_kind
        self.budget.charge(kind)
        # Set the token only after success: failed work stays charged, never reused.
        raw = design.matvec(finite_product(coef))
        self._prepaid = kind
        self._raw_kind = "loss_gradient"
        return coef, 0.0, raw

    def _rows(self, call: CancelledCall) -> RowComponents:
        """Evaluate t through the accepted cancellation kernel, offset exactly once."""
        operator = self.problem.operator
        if call["X"] is not operator or call["sample_weight"] is not None:
            raise ValueError(
                "provider call must use the bound operator and unit weights"
            )
        if call["l2_reg_strength"] != 0 or call["n_threads"] != 1:
            raise ValueError(
                "cancelled attempt requires no penalty and one provider thread"
            )
        if not np.array_equal(call["y"], self.problem.z):
            raise ValueError(
                "provider outcomes do not match the owned transformed rows"
            )
        if call["coef"].shape != (operator.shape[1],):
            raise ValueError("coefficient length must match the bound operator")
        finite_product(call["coef"])
        raw = call.get("raw_prediction")
        if raw is None:
            raw = operator.matvec(call["coef"])
        if raw.shape != (operator.shape[0],):
            raise ValueError("raw prediction must have one value per input row")
        with np.errstate(over="raise", invalid="raise"):
            q = finite_product(raw + self.problem.centered_offset)
        return row_components(self.problem.z, q, np.zeros_like(q), PowerVariance(2))

    def _gradient(self, rows: RowComponents, sorted_t: FloatArray) -> FloatArray:
        operator = self.problem.operator
        design = operator.design
        log_t = to_sorted(design.structure, rows.log_t)
        return finite_product(
            -operator.pullback(gamma_score(design, log_t, sorted_t)) / sorted_t.size
        )

    def loss(self, **call: Unpack[CancelledCall]) -> np.float64:
        """sum(t)/n, with the setup raw reservation consumed exactly once."""
        self._admit("loss")
        rows = self._rows(call).t
        with np.errstate(over="raise", invalid="raise"):
            value = np.float64(np.sum(rows) / rows.size)
        if not np.isfinite(value):
            raise FloatingPointError("cancelled criterion is not representable")
        return value

    def loss_gradient(
        self, **call: Unpack[CancelledCall]
    ) -> tuple[np.float64, FloatArray]:
        """sum(t)/n and -B_id't/n; subsequent contracted trials charge afresh."""
        self._admit("loss_gradient")
        rows = self._rows(call)
        with np.errstate(over="raise", invalid="raise"):
            value = np.float64(np.sum(rows.t) / rows.t.size)
            gradient = self._gradient(
                rows, to_sorted(self.problem.operator.design.structure, rows.t)
            )
        if not np.isfinite(value):
            raise FloatingPointError("cancelled criterion is not representable")
        return value, gradient

    def gradient_hessian(
        self, **call: Unpack[CancelledHessianCall]
    ) -> tuple[FloatArray, FloatArray, bool]:
        """Write -B_id't/n and B_id'diag(t)B_id/n into the actual provider buffers."""
        self._admit("gradient_hessian")
        operator = self.problem.operator
        d = operator.shape[1]
        grad, hess = call["gradient_out"], call["hessian_out"]
        _buffer(grad, (d,))
        _buffer(hess, (d, d))
        inputs = (call["coef"], call["y"], call.get("raw_prediction"))
        if np.shares_memory(grad, hess) or any(
            values is not None
            and (np.shares_memory(grad, values) or np.shares_memory(hess, values))
            for values in inputs
        ):
            raise ValueError("provider buffers must not alias inputs or each other")
        terms = self._gamma_terms(call)
        self.write_curvature(terms, hess)
        grad[:] = terms.gradient
        return grad, hess, False

    def _gamma_terms(self, call: CancelledCall) -> GammaDerivatives:
        rows = self._rows(call)
        sorted_t = to_sorted(self.problem.operator.design.structure, rows.t)
        return GammaDerivatives(self._gradient(rows, sorted_t), rows.t, sorted_t)

    def prepare_gamma(self, **call: Unpack[CancelledCall]) -> GammaDerivatives:
        """Charge the derivative call and evaluate its rows once for either inverse."""
        self._admit("gradient_hessian")
        return self._gamma_terms(call)

    def gamma_step(
        self, terms: GammaDerivatives
    ) -> tuple[FloatArray, np.float64] | None:
        """Solve and check the existing averaged Gamma Newton equation."""
        gamma, operator = self.gamma, self.problem.operator
        assert gamma is not None
        geometry = operator.geometry
        assert geometry is not None

        def solve() -> tuple[FloatArray, np.float64] | None:
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    diagonal = terms.rows / terms.rows.size
                    inverse = GammaInverse(
                        geometry,
                        terms.sorted_rows / terms.rows.size,
                        gamma.absorption.absorb_max_sweeps,
                        support=gamma.support,
                    )
                    found = inverse.solve(
                        -terms.gradient,
                        lambda step: operator.rmatvec(diagonal * operator.matvec(step)),
                    )
                    if found is not None:
                        product = np.float64(terms.gradient @ found)
                        if np.isfinite(product) and product <= 0.0:
                            return found, product
            except INVERSE_ERRORS:
                pass
            return None

        return gamma.work.run("gamma_absorbed_direction", solve)

    def gamma_decrement(self, terms: GammaDerivatives, step: FloatArray) -> float:
        """Squared Newton decrement in the original row curvature."""
        index = self.problem.operator.matvec(step)
        return float(index @ ((terms.rows / terms.rows.size) * index))

    def write_curvature(self, terms: GammaDerivatives, hess: FloatArray) -> None:
        """Materialize the original Hessian after a declined absorbed offer."""
        operator = self.problem.operator
        self.sparse_hessian = None
        sorted_t, count = terms.sorted_rows, terms.rows.size
        with np.errstate(over="raise", invalid="raise"):
            selected = operator.selected
            # Imported here: the sparse producer reaches the joint certificate's
            # modules, which import the Newton adapter that imports this module.
            route = importlib.import_module("powermean.solve.cancelled_sparse")
            found: SparseMatrix | None = route.sparse_route(
                operator.design, sorted_t, None, selected
            )
            if found is not None:
                scaled = finite_product(found.data / count)
                held = SparseMatrix(found.shape, found.indptr, found.indices, scaled)
                hess.fill(0.0)
                hess[held.indices, held.columns] = scaled
                self.sparse_hessian = held
                return
            assembled = assembled_jacobian(
                operator.design,
                sorted_t,
                None,
                operator.expansion if selected is None else None,
                selected,
            )
            if assembled is None:
                _column_hessian(operator, terms.rows, hess)
            else:
                np.divide(assembled, count, out=hess)
                finite_product(hess)
