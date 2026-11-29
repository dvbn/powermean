"""Recover failed cancelled targets from PPML on their unchanged original rows."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from powermean.model.variance import (
    CancelledFamily,
    FloatArray,
    NB2Variance,
    PowerVariance,
)
from powermean.solve.cancelled_certificate import CertifiedCancelledPoint
from powermean.solve.root_kernel import (
    RootRun,
    StageOutcome,
    run_continuation,
    run_root_stage,
)
from powermean.systems.identified import IdentifiedState


def ppml_continuation(
    run: RootRun[IdentifiedState, CertifiedCancelledPoint],
    target: CancelledFamily,
    opening: FloatArray,
    direct: StageOutcome[CertifiedCancelledPoint],
) -> tuple[
    tuple[StageOutcome[CertifiedCancelledPoint], ...],
    StageOutcome[CertifiedCancelledPoint],
    bool,
]:
    """Try a certified PPML origin, with the caller's live stage/solve budgets.

    The caller admits only a failed automatic start under continuation fallback.
    The same captured geometry, sample, score, Jacobian and certifier are used;
    this does not prepare a new PPML sample or call a different public estimator.
    R28 admits this new power path only below tau=1. Failed powers above 2 must
    remain connected to their same-sample Gamma start; NB2 retains its PPML limit.
    """
    if isinstance(target, PowerVariance) and target.tau >= 1.0:
        return (direct,), direct, False
    strict = replace(
        run,
        kernel=replace(run.kernel, certified_stop=True),
        attempt=None,
        stage=None,
        continuation_origin_ready=True,
    )
    ppml = run_root_stage(strict, PowerVariance(1.0), np.zeros_like(opening))
    if not run.certifier.accepted(ppml.certified):
        return (direct, ppml), direct, True
    origin = NB2Variance(0.0) if isinstance(target, NB2Variance) else 1.0
    stages, final, _ = run_continuation(
        strict,
        target,
        run.certifier.point(ppml.certified),
        direct,
        origin=origin,
        refine=True,
    )
    return (direct, ppml, *stages[1:]), final, True
