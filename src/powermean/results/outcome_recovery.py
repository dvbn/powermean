"""Fixed-slope outcome recovery on the already admitted FE rows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Literal

import numpy as np
import pandas as pd

from powermean.data.raw import Column
from powermean.data.retained import OrderSample
from powermean.errors import ConvergenceError
from powermean.fe.groups import Block, Grouping
from powermean.fe.profile_arithmetic import prepare_profile
from powermean.fe.profile_nb2 import prepare_profile_nb2
from powermean.model.order import IndexArray
from powermean.model.variance import FloatArray, NB2Variance, PowerVariance
from powermean.results import prediction
from powermean.results.absorbed_sample import RetainedSampleSnapshot
from powermean.solve.group_mean_start import prepared_group_mean_state
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.prediction_profile import recover_profile

RecoveryStart = Literal["retained_index", "grouped_means", "retained_effects"]


@dataclass(frozen=True)
class RecoveryAudit:
    """Admission evidence from the single checked profile."""

    start: RecoveryStart
    status: str
    maximum_equation: float | None
    tolerance: float
    max_sweeps: int
    sweeps: int
    checks: int


@dataclass(frozen=True)
class RecoveredIndex:
    """The owned index and its same-point checks."""

    index: FloatArray
    audit: RecoveryAudit


class CalibratedIndex:
    """Keep one successful original-row recovery across covariance views."""

    def __init__(self) -> None:
        """Initialize without any row-sized allocations."""
        self.result: RecoveredIndex | None = None
        self._lock = Lock()

    @property
    def index(self) -> FloatArray | None:
        """Read the previously admitted index without copying its rows."""
        result = self.result
        return None if result is None else result.index

    def get(self, recover: Callable[[], RecoveredIndex]) -> FloatArray:
        """Run a recovery once, publishing the index only on success."""
        result = self.result
        if result is not None:
            return result.index
        with self._lock:
            if self.result is None:
                self.result = recover()
            return self.result.index


def original_log_index(q: FloatArray, omega: float) -> FloatArray:
    """Read or convert the admitted index in original log units."""
    if omega in (0.0, 1.0):
        return q
    with np.errstate(over="raise", invalid="raise"):
        return q / omega


def order_one_poisson(omega: float, variance: PowerVariance | NB2Variance) -> bool:
    """Check whether the two targets have the same Poisson FE equation."""
    return omega == 1.0 and (
        variance.tau == 1.0
        if isinstance(variance, PowerVariance)
        else variance.kappa == 0.0
    )


def joint_groups(sample: RetainedSampleSnapshot) -> Grouping:
    """Use retained numerical grouping or view the owned detached code arrays."""
    numeric = vars(sample).get("_numeric_grouping")
    if isinstance(numeric, Grouping):
        return numeric
    partition = sample.partition
    assert partition is not None
    retained = partition._final_view
    blocks = []
    for stored in retained.blocks:
        # This profile stays internal to the fitted snapshot. The owned block's
        # arrays and level record were checked when the sample was retained.
        levels = object.__new__(Column)
        object.__setattr__(levels, "_stored", stored._levels_tuple)
        block = object.__new__(Block)
        object.__setattr__(block, "name", stored.name)
        object.__setattr__(block, "codes", stored._codes.view())
        object.__setattr__(block, "counts", stored._counts.view())
        object.__setattr__(block, "_levels", levels)
        blocks.append(block)
    grouping = object.__new__(Grouping)
    object.__setattr__(grouping, "blocks", tuple(blocks))
    object.__setattr__(grouping, "positions", retained._positions.view())
    return grouping


def calibration_base(
    sample: OrderSample,
    rows: slice | IndexArray,
    index: FloatArray | None,
    *,
    beta: pd.Series[float] | None,
    original: FloatArray | None,
    delta: FloatArray | None,
    working: bool = False,
) -> FloatArray:
    """Carry the original offset and FE contribution into the selected slope index.

    For a saved total predictor at the original slopes, subtracting the fitted
    slope contribution and adding the selected one is a single slope-difference
    product. A total already at the selected slopes can be read directly.
    """
    if index is not None and delta is None:
        return index
    assert beta is not None
    assert original is not None
    active = [sample.data.column_names.index(name) for name in beta.index]
    matrix = original[:, active]
    if index is None:
        slope = prediction.slope_index(matrix, np.asarray(beta, dtype=np.float64))
        if working:
            return sample.problem.offset[rows] + sample.omega * slope
        return sample.data.offset[rows] + slope
    assert delta is not None
    adjustment = prediction.slope_index(matrix, delta)
    if working:
        adjustment *= sample.omega
    return index + adjustment


def calibrate_index(  # noqa: PLR0913 - fixed sample, target and recovery controls
    sample: OrderSample,
    groups: Grouping,
    rows: slice | IndexArray,
    base: FloatArray,
    *,
    variance: PowerVariance | NB2Variance,
    controls: AbsorbedOptions,
    start: RecoveryStart,
    working: bool,
    retained_effects: tuple[FloatArray | None, ...] | None = None,
) -> RecoveredIndex:
    """Run one checked FE profile from its compatible index or grouped start."""
    outcome = (sample.problem.response if working else sample.data.y)[rows]
    weights = sample.data.weight_values[rows]
    try:
        if isinstance(variance, PowerVariance):
            problem = prepare_profile(groups, outcome, base, weights, variance=variance)
        else:
            problem = prepare_profile_nb2(
                groups, outcome, base, weights, variance=variance,
            )
        state = (
            None if start == "retained_index"
            else prepared_group_mean_state(problem, retained=retained_effects)
        )
        found = recover_profile(problem, state=state, controls=controls)
    except ValueError as error:
        audit = RecoveryAudit(
            start, "unsupported", None, controls.profile_tol,
            controls.profile_max_sweeps,
            0, 0,
        )
        raise ConvergenceError(
            "convergence.prediction_recovery", {"reason": str(error)},
            status=audit.status, last_state=audit,
        ) from error
    except FloatingPointError as error:
        audit = RecoveryAudit(
            start, "range", None, controls.profile_tol, controls.profile_max_sweeps,
            0, 0,
        )
        raise ConvergenceError(
            "convergence.prediction_recovery", {"reason": str(error)},
            status=audit.status, last_state=audit,
        ) from error
    audit = RecoveryAudit(
        start, found.status, found.maximum, found.tolerance, found.max_sweeps,
        found.work.sweeps_completed, found.work.checks_completed,
    )
    if not found.converged:
        raise ConvergenceError(
            "convergence.prediction_recovery", {"reason": found.reason},
            status=audit.status, last_state=audit,
        )
    return RecoveredIndex(found.index, audit)
