"""G-PPML variance fits on fixed pilot means and residuals."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from powermean.data.weights import ObservationWeights
from powermean.errors import ConvergenceError
from powermean.model.variance import NB2Variance, PowerVariance

if TYPE_CHECKING:
    from powermean.inference.gppml_covariance import JointGPPMLCovarianceRequest
    from powermean.interface.options import Specification
    from powermean.model.variance import FloatArray

VARIANCE_UNIDENTIFIED = "variance_unidentified"
VARIANCE_QUADRATIC_BOUNDARY = "variance_quadratic_boundary"
VARIANCE_FAILURES = frozenset((
    VARIANCE_UNIDENTIFIED, "variance_scale_boundary", "variance_not_converged"
))


@dataclass(frozen=True, eq=False)
class NB2MomentFit:
    """The actual last optimization in the (h, j) chart, before row storage expires."""

    coefficients: FloatArray
    weight: FloatArray
    instruments: FloatArray
    design: FloatArray
    basis: FloatArray
    squared_residual: FloatArray
    count: int


@dataclass(frozen=True, eq=False)
class PowerMomentFit:
    """The accepted cast moments and the weight that fitted them."""

    coefficients: FloatArray
    weight: FloatArray
    instruments: FloatArray
    weighted: FloatArray
    log_mean: FloatArray
    error: FloatArray
    count: int
    stata_float: bool
    mean: FloatArray
    log_floor: float


type MomentFit = NB2MomentFit | PowerMomentFit


@dataclass(frozen=True)
class GPPMLPlan:
    """One variance family and the fixed-variance specification it resolves."""

    family: Literal["power", "nb2"]
    resolve: Callable[[PowerVariance | NB2Variance], Specification]
    _covariance: JointGPPMLCovarianceRequest | None = None

    def estimate(
        self, y, mean, regressors, power, pilot, *, frequency=None, _capture=None,
    ):
        """Fit the chosen family and return an admitted final mean parameter."""
        estimate = power if self.family == "power" else nb2_gmm
        options = {} if frequency is None else {"frequency": frequency}
        if _capture is not None:
            options["_capture"] = _capture
        try:
            moments = estimate(y, mean, regressors, **options)
        except UnidentifiedPowerError as error:
            raise self.failure(
                pilot, status=VARIANCE_UNIDENTIFIED, reason=str(error)
            ) from error
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            raise self.failure(
                pilot, reason=f"G-PPML variance step: {error}"
            ) from error
        target = self.target(moments)
        if target is None:
            status = moments.get("status", "variance_not_converged")
            reason = {
                VARIANCE_UNIDENTIFIED: "G-PPML variance parameters are unidentified",
                "variance_scale_boundary": (
                    "G-PPML NB2 requires a positive working variance"
                ),
            }.get(status, "G-PPML variance step did not estimate finite parameters")
            raise self.failure(
                pilot, status=status, reason=reason, steps=moments["steps"]
            )
        return target, moments

    def parameter(self, moments: Mapping[str, object] | None) -> dict[str, object]:
        """The family's fitted parameter, withheld on a failed variance fit."""
        if self.family == "power":
            return {"tau": None if moments is None else moments["lam"]}
        if moments is not None and moments.get("status") == VARIANCE_QUADRATIC_BOUNDARY:
            return {
                "kappa": None,
                "quadratic_scale": moments["j"],
                "variance_status": VARIANCE_QUADRATIC_BOUNDARY,
            }
        return {"kappa": None if moments is None else moments["kappa"]}

    def target(self, moments) -> PowerVariance | NB2Variance | None:
        """Resolve the final family only when its estimated parameter is usable."""
        if not moments["converged"]:
            return None
        if self.family == "power":
            power = moments["lam"]
            return PowerVariance(power) if np.isfinite(power) else None
        scale = moments["h"]
        if scale == 0.0:
            quadratic = moments["j"]
            return PowerVariance(2.0) if np.isfinite(quadratic) and quadratic > 0 else None
        kappa = moments["kappa"]
        if np.isfinite(scale) and scale > 0.0 and np.isfinite(kappa) and kappa >= 0.0:
            return NB2Variance(kappa)
        return None

    def failure(
        self,
        pilot: Mapping[str, object],
        *,
        status: str = "variance_not_converged",
        reason: str = "G-PPML variance step did not estimate finite parameters",
        steps: int = 0,
    ) -> ConvergenceError:
        """Record the pilot and failed variance stage without final estimates."""
        return ConvergenceError(
            "convergence.not_converged",
            {"reason": reason},
            status=status,
            last_state={
                **pilot,
                **self.parameter(None),
                "scale": None,
                "variance_status": status,
                "variance_steps": steps,
                "variance_converged": False,
            },
        )


class UnidentifiedPowerError(ValueError):
    """The working variance depends on a single combination of scale and power."""


def _mreldif(current, previous):
    return float(np.max(np.abs(current - previous) / (np.abs(previous) + 1.0)))


def _instruments(regressors, count, frequency):
    instruments = np.column_stack(
        [np.asarray(regressors, float).reshape(count, -1), np.ones(count)]
    )
    if frequency is None:
        return instruments, instruments, count
    replicas = ObservationWeights(frequency, "frequency")
    if replicas.nobs != count:
        raise ValueError("frequency counts must align with the pilot rows")
    return instruments, instruments * replicas.values[:, None], replicas.effective_n


def _minimize(weight, theta, instruments, squared_residual, log_mean, *, count):
    def moments(candidate):
        powered_mean = np.exp(candidate[1] * log_mean)
        error = squared_residual - candidate[0] * powered_mean
        return instruments.T @ error / count, error, powered_mean

    moment, error, powered_mean = moments(theta)
    objective = moment @ weight @ moment
    for _ in range(500):
        jacobian = (
            np.column_stack(
                [
                    -(instruments.T @ powered_mean),
                    -(instruments.T @ (theta[0] * log_mean * powered_mean)),
                ]
            )
            / count
        )
        curvature = jacobian.T @ weight @ jacobian
        gradient = jacobian.T @ weight @ moment
        try:
            step = -np.linalg.solve(curvature, gradient)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(curvature, gradient, rcond=None)[0]
        fraction = 1.0
        for _ in range(60):
            trial = theta + fraction * step
            # A nonfinite trial is rejected by the existing line search.
            with np.errstate(over="ignore", invalid="ignore"):
                trial_moment, trial_error, trial_powered_mean = moments(trial)
                trial_objective = trial_moment @ weight @ trial_moment
            if np.isfinite(trial_objective) and trial_objective <= objective:
                break
            fraction *= 0.5
        else:
            break
        done = _mreldif(
            trial, theta
        ) < 1e-13 or objective - trial_objective <= 1e-15 * max(objective, 1e-300)
        theta, moment, error = trial, trial_moment, trial_error
        powered_mean, objective = trial_powered_mean, trial_objective
        if done:
            break
    return theta, objective, error


def cvmrtest(  # noqa: PLR0913 - preserve the comparator's variance-stage controls
    y,
    mu,
    regressors,
    *,
    h0=1.0,
    lambda0=1.0,
    gmmtype="iterated",
    igmmiterate=1000,
    igmmeps=1e-6,
    igmmweps=1e-6,
    stata_float=True,
    polish=False,
    frequency=None,
    _capture: Callable[[PowerMomentFit], None] | None = None,
):
    """Estimate the scale and power from one fit's working means and residuals.

    The arrays are aligned and the fitted means are finite and positive.
    ``regressors`` contains the non-absorbed regressors without a constant.
    The moment stage adds the constant and holds the pilot estimates fixed.
    An exactly constant pilot mean identifies only the common variance, so
    the stage raises `UnidentifiedPowerError` before the GMM iterations.
    A single moment also cannot identify both scale and power.
    ``frequency`` gives exact replica counts on the physical pilot rows.
    ``polish=True`` continues the GMM updates past Stata's stop for an explicit
    comparison with the self-weighted fixed point.
    """
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    if mu.size and 0.0 < mu[0] < np.inf and np.all(mu == mu[0]):
        raise UnidentifiedPowerError(
            "G-PPML power is unidentified with constant pilot means"
        )
    squared_residual = (y - mu) ** 2
    log_mean = np.log(mu)
    floor = math.log(1e-6)
    if stata_float:
        squared_residual = squared_residual.astype(np.float32).astype(float)
        float_mean = log_mean.astype(np.float32)
        float_mean[float_mean.astype(float) < floor] = np.float32(floor)
        log_mean = float_mean.astype(float)
    else:
        log_mean = np.maximum(log_mean, floor)
    instruments, weighted, n = _instruments(regressors, len(y), frequency)
    q = instruments.shape[1]
    if q < 2:
        raise UnidentifiedPowerError(
            "G-PPML power is unidentified with fewer than two instruments"
        )

    weight = np.eye(q)
    theta, objective, error = _minimize(
        weight,
        np.array([h0, lambda0], float),
        weighted,
        squared_residual,
        log_mean,
        count=n,
    )
    steps = 1
    stata_stop = None
    converged = gmmtype not in ("twostep", "iterated")
    if not converged:
        for _ in range(igmmiterate):
            second_moment = (weighted * (error**2)[:, None]).T @ instruments / n
            next_weight = np.linalg.pinv(second_moment)
            next_theta, objective, error = _minimize(
                next_weight, theta, weighted, squared_residual, log_mean, count=n
            )
            steps += 1
            parameter_change = _mreldif(next_theta, theta)
            weight_change = _mreldif(next_weight, weight)
            theta, weight = next_theta, next_weight
            if gmmtype == "twostep":
                converged = True
                break
            # The archived Stata comparison stops when either criterion holds.
            if stata_stop is None and (
                parameter_change < igmmeps or weight_change < igmmweps
            ):
                stata_stop = theta.copy()
                converged = True
                if not polish:
                    break
            if stata_stop is not None and parameter_change < 1e-12:
                break

    if _capture is not None and converged:
        _capture(PowerMomentFit(
            theta, weight, instruments, weighted, log_mean, error, n, stata_float,
            mu, floor,
        ))
    return {
        "lam": float(theta[1]),
        "h": float(theta[0]),
        "steps": steps,
        "converged": converged,
        "objective": float(objective),
        "n": n,
        "q": q,
        "stata_stop_lambda": float(stata_stop[1])
        if stata_stop is not None
        else float("nan"),
        "stata_stop_h": float(stata_stop[0])
        if stata_stop is not None
        else float("nan"),
    }


def _nb2_coefficients(design, observed, weight):
    """Minimize the two-coordinate GMM objective on the closed positive quadrant."""
    action = design.T @ weight
    normal = action @ design
    rhs = action @ observed
    if np.any(np.diag(normal) <= 0):
        return None, VARIANCE_UNIDENTIFIED
    try:
        coefficients = np.linalg.solve(normal, rhs)
    except np.linalg.LinAlgError:
        return None, VARIANCE_UNIDENTIFIED
    if coefficients[0] > 0 and coefficients[1] >= 0:
        return coefficients, None

    # Reweighting can continue from either nonzero face of the quadrant.
    scale_only = np.array([max(0.0, rhs[0] / normal[0, 0]), 0.0])
    dispersion_only = np.array([0.0, max(0.0, rhs[1] / normal[1, 1])])

    def objective(point):
        residual = observed - design @ point
        return residual @ weight @ residual

    if scale_only[0] > 0 and objective(scale_only) <= objective(dispersion_only):
        return scale_only, None
    if dispersion_only[1] > 0:
        return dispersion_only, None
    return None, "variance_scale_boundary"


def _nb2_failed(status, steps):
    return {
        "h": None,
        "kappa": None,
        "steps": steps,
        "converged": False,
        "status": status,
    }


def _iterate_nb2(
    squared, basis, instruments, weighted, observed, design, *, count, _capture=None,
):
    """Reweight the held pilot moments in the closed two-coordinate family."""
    weight = np.eye(instruments.shape[1])
    coefficients, status = _nb2_coefficients(design, observed, weight)
    if coefficients is None:
        return _nb2_failed(status, 1)
    parameters = (
        np.array([coefficients[0], coefficients[1] / coefficients[0]])
        if coefficients[0] > 0 else None
    )
    for step in range(2, 1002):
        error = squared - basis @ coefficients
        second_moment = (weighted * (error ** 2)[:, None]).T @ instruments / count
        next_weight = np.linalg.pinv(second_moment)
        updated, status = _nb2_coefficients(design, observed, next_weight)
        if updated is None:
            return _nb2_failed(status, step)
        next_parameters = (
            np.array([updated[0], updated[1] / updated[0]]) if updated[0] > 0 else None
        )
        # The existing parameter comparison needs two finite NB2 points.
        if (
            (
                parameters is not None
                and next_parameters is not None
                and _mreldif(next_parameters, parameters) < 1e-6
            )
            or _mreldif(next_weight, weight) < 1e-6
        ):
            if _capture is not None:
                _capture(NB2MomentFit(
                    updated, next_weight, instruments, design, basis, squared, count,
                ))
            if next_parameters is None:
                return {
                    "h": 0.0,
                    "j": float(updated[1]),
                    "kappa": None,
                    "steps": step,
                    "converged": True,
                    "status": VARIANCE_QUADRATIC_BOUNDARY,
                }
            return {
                "h": float(next_parameters[0]),
                "kappa": float(next_parameters[1]),
                "steps": step,
                "converged": True,
            }
        coefficients, weight = updated, next_weight
        parameters = next_parameters
    return _nb2_failed("variance_not_converged", 1001)


def nb2_gmm(
    y, mu, regressors, *, frequency=None,
    _capture: Callable[[NB2MomentFit], None] | None = None,
):
    """Iterated GMM for h and j in h*m + j*m² on the held pilot."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    instruments, weighted, n = _instruments(regressors, len(y), frequency)
    if not np.all(np.isfinite(mu) & (mu > 0.0)):
        raise FloatingPointError("NB2 variance needs positive finite pilot means")
    if instruments.shape[1] < 2 or np.all(mu == mu[0]):
        return _nb2_failed(VARIANCE_UNIDENTIFIED, 0)
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        squared = (y - mu) ** 2
        basis = np.column_stack((mu, mu ** 2))
        observed = weighted.T @ squared / n
        design = weighted.T @ basis / n
        return _iterate_nb2(
            squared, basis, instruments, weighted, observed, design,
            count=n, _capture=_capture,
        )
