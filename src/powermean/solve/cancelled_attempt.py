"""Internal cancelled attempts using the existing solve-wide retry rule (02 5.1).

This is an attempt primitive. Geometry, support, fresh certificate and inference
are caller gates. The supplied assessor is called by newton_retry, never replaced
by the provider's native test or by a success marker. Its evaluations are separate
from the optimization budget, just as in the existing joint solve.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import replace
from typing import cast

import numpy as np

from powermean.fe._cancel_storage import finite_vector
from powermean.model.rows import _immutable
from powermean.model.variance import FloatArray
from powermean.solve.assessment import Assessment
from powermean.solve.cancelled_loss import (
    CancelledLinearLoss,
    GammaAttemptControls,
    GammaDerivatives,
)
from powermean.solve.cancelled_operator import CancelledProblem
from powermean.solve.cancelled_sparse import positive_definite_solve
from powermean.solve.convergence import Certification
from powermean.solve.newton_convex import (
    Solver,
    resolve_provider,
    run_cancelled_attempt,
)
from powermean.solve.newton_retry import Attempts, run_attempts
from powermean.solve.newton_trace import NewtonAttempt
from powermean.solve.options import SolverOptions
from powermean.solve.point_loss import Budget


@functools.cache
def sparse_inner(base: type[Solver], rcond_min: float) -> type[Solver]:
    """``base`` whose inner solve uses the sparse Hessian that the loss holds.

    Where :class:`~powermean.solve.cancelled_loss.CancelledLinearLoss` holds the
    sparse form of the Hessian that it wrote into the provider's buffer
    (:mod:`powermean.solve.cancelled_sparse`), the Newton step is that system's
    sparse symmetric solve, followed by the provider's own descent test; wherever
    that solve declines, and on every other system, the provider's own inner solve
    runs as before. The class keeps ``base``'s name, so its messages are unchanged.
    """

    class SparseInner(base):  # type: ignore[valid-type, misc]
        def inner_solve(
            self,
            X: object,  # noqa: N803 - the provider's keyword
            y: object,
            sample_weight: object,
        ) -> None:
            held = getattr(self.linear_loss, "sparse_hessian", None)
            step = (
                None
                if held is None or self.hessian_warning
                else positive_definite_solve(held, -self.gradient, rcond_min)
            )
            if step is None:
                super().inner_solve(X=X, y=y, sample_weight=sample_weight)
                return
            with np.errstate(all="ignore"):
                slope = cast("np.float64", self.gradient @ step)
            if not np.isfinite(slope):
                # A descent test on a non-finite product decides nothing (nan > 0
                # is False): the provider's own inner solve runs instead.
                super().inner_solve(X=X, y=y, sample_weight=sample_weight)
                return
            self.coef_newton = step
            self.gradient_times_newton = slope
            if self.gradient_times_newton > 0:
                self.use_fallback_lbfgs_solve = True

    SparseInner.__name__ = SparseInner.__qualname__ = base.__name__
    SparseInner.__module__ = base.__module__
    return cast("type[Solver]", SparseInner)


@functools.cache
def absorbed_inner(base: type[Solver]) -> type[Solver]:
    """Use the existing provider loop without a dense Gamma Hessian by default."""

    class AbsorbedInner(base):  # type: ignore[valid-type, misc]
        _gamma_terms: GammaDerivatives | None
        _gamma_step: tuple[FloatArray, np.float64] | None

        def setup(
            self,
            X: object,  # noqa: N803 - the provider's keyword
            y: FloatArray,
            sample_weight: FloatArray | None,
        ) -> None:
            loss = cast("CancelledLinearLoss", self.linear_loss)
            self._gamma_terms = self._gamma_step = None
            if loss.gamma is None:
                super().setup(X=X, y=y, sample_weight=sample_weight)
                return
            operator = loss.problem.operator
            assert X is operator
            _, _, self.raw_prediction = loss.weight_intercept_raw(self.coef, operator)
            self.loss_value = loss.loss(
                coef=self.coef,
                X=operator,
                y=y,
                sample_weight=sample_weight,
                l2_reg_strength=self.l2_reg_strength,
                n_threads=self.n_threads,
                raw_prediction=self.raw_prediction,
            )
            self.gradient = np.empty_like(self.coef)
            self.hessian = np.empty((0, 0))
            self.is_multinomial_no_penalty = self.is_multinomial_with_intercept = False

        def update_gradient_hessian(
            self,
            X: object,  # noqa: N803 - the provider's keyword
            y: FloatArray,
            sample_weight: FloatArray | None,
        ) -> None:
            loss = cast("CancelledLinearLoss", self.linear_loss)
            gamma = loss.gamma
            if gamma is None:
                super().update_gradient_hessian(X=X, y=y, sample_weight=sample_weight)
                return
            operator = loss.problem.operator
            assert X is operator
            terms = loss.prepare_gamma(
                coef=self.coef,
                X=operator,
                y=y,
                sample_weight=sample_weight,
                l2_reg_strength=self.l2_reg_strength,
                n_threads=self.n_threads,
                raw_prediction=self.raw_prediction,
            )
            self._gamma_step = loss.gamma_step(terms)
            self._gamma_terms = terms if self._gamma_step is not None else None
            if self._gamma_step is None:
                if not self.hessian.size:
                    self.hessian = np.empty_like(
                        self.coef, shape=(self.coef.size, self.coef.size)
                    )
                gamma.work.run(
                    "gamma_attempt_hessian",
                    lambda: loss.write_curvature(terms, self.hessian),
                )
            else:
                self.hessian = np.empty((0, 0))
                loss.sparse_hessian = None
            self.gradient[:] = terms.gradient
            self.hessian_warning = False

        def inner_solve(
            self,
            X: object,  # noqa: N803 - the provider's keyword
            y: object,
            sample_weight: object,
        ) -> None:
            if self._gamma_step is not None:
                self.coef_newton, self.gradient_times_newton = self._gamma_step
                return
            super().inner_solve(X=X, y=y, sample_weight=sample_weight)

        def check_convergence(
            self,
            X: object,  # noqa: N803 - the provider's keyword
            y: FloatArray,
            sample_weight: FloatArray | None,
        ) -> None:
            terms = self._gamma_terms
            if terms is None:
                super().check_convergence(X=X, y=y, sample_weight=sample_weight)
                return
            loss = cast("CancelledLinearLoss", self.linear_loss)
            if (
                np.max(np.abs(self.gradient)) <= self.tol
                and 0.5 * loss.gamma_decrement(terms, self.coef_newton) <= self.tol
            ):
                self.converged = True

    AbsorbedInner.__name__ = AbsorbedInner.__qualname__ = base.__name__
    AbsorbedInner.__module__ = base.__module__
    return cast("type[Solver]", AbsorbedInner)


def run_cancelled_attempts(
    problem: CancelledProblem,
    coefficients: FloatArray,
    options: SolverOptions,
    *,
    assess: Callable[[FloatArray], Assessment] | None,
    gamma: GammaAttemptControls | None = None,
    certification: Certification = "full",
) -> Attempts:
    """Resolve the existing provider and run actual same-allowance attempts.

    Parameters
    ----------
    problem : CancelledProblem
        Owned private unit-multiplier tau=2 problem with supplied coordinates.
    coefficients : ndarray
        Start, detached once before the driver or assessor can read it.
    options : SolverOptions
        Existing controls, passed unchanged. No tolerance or budget is retuned.
    assess : callable or None
        Fresh independent original-system assessment required when retry=1.
        This primitive assigns no status and implements no certificate policy.
    gamma : GammaAttemptControls or None
        Use checked absorption on admitted positive Gamma curvature when supplied.

    Returns
    -------
    Attempts
        Existing retry record, including each last accepted state and assessment.
    """
    if type(problem) is not CancelledProblem or type(options) is not SolverOptions:
        raise TypeError("use a validated CancelledProblem and SolverOptions")
    problem.operator.plan.require(problem.operator.bounds)
    start = _immutable(
        finite_vector(coefficients, problem.operator.shape[1], "identified start")
    )
    provider = resolve_provider(options.newton_provider)
    solver = sparse_inner(provider.solver, options.rcond_min)
    provider = replace(
        provider, solver=absorbed_inner(solver) if gamma is not None else solver
    )
    budget = Budget(options.max_evaluations)

    def attempt(values: FloatArray, max_iter: int) -> NewtonAttempt:
        return run_cancelled_attempt(
            provider,
            problem,
            values,
            options,
            max_iter=max_iter,
            budget=budget,
            gamma=gamma,
        )

    return run_attempts(
        attempt,
        assess,
        start,
        retry=options.retry if certification == "full" else 0,
        max_iter=options.max_iter,
        evaluations_remain=lambda: budget.used < budget.limit,
        tol=options.tol,
    )
