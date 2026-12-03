"""One sweep of closed-form group updates for an automatic FE start."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from powermean.fe.absorb_numeric import checked_difference, checked_sum
from powermean.fe.profile import ProfileState, _numerators, _step
from powermean.fe.profile_arithmetic import level_log_sums
from powermean.model.variance import FloatArray, PowerVariance
from powermean.systems.profiled import _prepared

if TYPE_CHECKING:
    from powermean.fe.profile_arithmetic import ProfileProblem
    from powermean.model.order import IndexArray
    from powermean.systems.admitted import CapturedFit
    from powermean.systems.profiled import ProfiledProblem


def _mean_step(
    log_weighted_outcome: FloatArray,
    log_weights: FloatArray,
    index: FloatArray,
    codes: IndexArray,
    size: int,
) -> FloatArray:
    """Log weighted outcome total divided by the weighted fitted total."""
    with np.errstate(over="raise", invalid="raise"):
        numerator = level_log_sums(log_weighted_outcome, codes, size)
        denominator = level_log_sums(log_weights + index, codes, size)
    return checked_difference(numerator, denominator, "group mean start")


def group_mean_state(
    problem: ProfiledProblem, *, conditional_block: int | None = None
) -> ProfileState | None:
    """Seed the joint chart, leaving the conditional block to its existing solver."""
    if len(problem.grouping.blocks) == 1 and conditional_block == 0:
        return None
    try:
        return prepared_group_mean_state(
            _prepared(problem, problem.offset), conditional_block=conditional_block,
        )
    except (FloatingPointError, MemoryError, ValueError):
        return None


def prepared_group_mean_state(
    problem: ProfileProblem,
    *,
    retained: tuple[FloatArray | None, ...] | None = None,
    conditional_block: int | None = None,
) -> ProfileState:
    """Seed missing blocks on the prepared base, with any retained effects held fixed."""
    grouping = problem.grouping
    blocks = grouping.blocks
    given = (None,) * len(blocks) if retained is None else retained
    effects = list(given)
    base = problem.base
    visited = []
    for i, (block, alpha) in enumerate(zip(blocks, given, strict=True)):
        if alpha is None:
            if i != conditional_block:
                visited.append(i)
        else:
            base = checked_sum(base, alpha[block.codes], "retained group mean index")
    power = type(problem.variance) is PowerVariance
    numerators = _numerators(problem)
    for i in visited:
        block = blocks[i]
        step = (
            _step(problem, base, i, numerators)
            if power
            else _mean_step(
                problem._log_wz, problem.log_weights, base, block.codes, block.n_levels,
            )
        )
        effects[i] = step
        if i != visited[-1]:
            base = checked_sum(base, step[block.codes], "group mean index")
    return ProfileState(grouping, tuple(
        np.zeros(block.n_levels) if alpha is None else alpha
        for block, alpha in zip(blocks, effects, strict=True)
    ))


def cancelled_group_mean_start(
    capture: CapturedFit,
    *,
    full: bool = False,
    sorted_rows: tuple[FloatArray, FloatArray, FloatArray] | None = None,
) -> FloatArray:
    """Seed retained effects only, keeping slopes and the cancelled chart at zero."""
    geometry = capture.admission.geometry
    structure = geometry.design.structure
    size = geometry.n_columns_full if full else geometry.n_identified
    if not structure.block_sizes:
        return np.zeros(size)
    try:
        with np.errstate(divide="ignore", invalid="raise"):
            if sorted_rows is None:
                order = structure.order
                outcome = capture.z[order]
                index = capture.centered_offset[order]
                log_weights = (
                    np.zeros(order.size)
                    if capture.obs_weights is None
                    else np.log(capture.obs_weights[order])
                )
            else:
                outcome, log_weights, index = sorted_rows
            log_weighted_outcome = log_weights + np.log(outcome)
        effects = [np.zeros(geometry.design.n_slopes)]
        last = len(structure.block_sizes) - 1
        for i, (codes, levels) in enumerate(
            zip(structure.retained_sorted_codes, structure.block_sizes, strict=True)
        ):
            step = _mean_step(log_weighted_outcome, log_weights, index, codes, levels)
            effects.append(step)
            if i != last:
                index = checked_sum(index, step[codes], "cancelled group mean index")
        coefficients = np.concatenate(effects)
        return coefficients if full else geometry.reduce(coefficients)
    except (FloatingPointError, MemoryError, ValueError):
        return np.zeros(size)
