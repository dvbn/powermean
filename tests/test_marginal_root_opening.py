"""The private marginal opening uses one signed, log-domain block visit."""

import sys
import warnings
from contextlib import nullcontext
from itertools import product
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import numpy as np
import pytest

import powermean as pm
from powermean.data.numeric_fit import NumericFit, NumericParts
from powermean.fe.certificate_basis import certificate_basis, embed, lift
from powermean.fe.groups import encode_blocks
from powermean.interface import fe_dispatch
from powermean.model.variance import PowerVariance
from powermean.solve import absorbed_root, newton_profiled
from powermean.solve.m1_options import AbsorbedOptions
from powermean.solve.newton_convex import InnerLimitError, LinearLoss
from powermean.solve.point_loss import EvaluationLimitError
from powermean.solve.profiled_linear_loss import Admissions, LossCall, ProfiledPointLoss
from powermean.solve.profiled_loss import MarginalOpeningWork, WorkLog
from powermean.solve.reduced_nonlinear import (
    ConditionalPoint,
    ConditionalSolve,
    ConditionalSpace,
)
from powermean.solve.reduced_nonlinear_loss import ReducedEvaluator, ReducedLinearLoss
from powermean.systems.profiled import ProfiledProblem, base_index
from powermean.testing import threeway_data


def _space(tau: float, *, offset: float = 0.0) -> ConditionalSpace:
    cells = np.array(list(product(range(2), range(4), range(3))))
    a, b, period = cells.T
    # A wholly kept first block and a duplicated larger block exercise
    # references and dependent levels. The first of the tied large blocks wins.
    grouping = encode_blocks((a, b, b))
    x = np.column_stack((period - 1.0, (period - 1.0) * (a + 0.5)))
    z = 1.0 + b + 0.25 * a
    z[period == 0] = 0
    numeric = NumericFit.from_owned_parts(
        NumericParts(
            response=z,
            design=x,
            offset=np.full(z.size, offset),
            weights=1.0 + 0.5 * period,
            positions=grouping.positions,
            active=np.arange(2, dtype=np.intp),
            scale=np.ones(2),
            grouping=grouping,
            columns=("x", "x_a"),
            omega=1.0,
            frequency=False,
        )
    )
    problem = ProfiledProblem._from_numeric(numeric, PowerVariance(tau))
    return ConditionalSpace(problem, certificate_basis(problem.grouping))


@pytest.mark.parametrize("tau", [1.0, 2.0])
@pytest.mark.parametrize("offset", [0.375, 800.0])
def test_signed_checked_marginal_and_gauge_through_references(
    tau: float, offset: float
) -> None:
    space = _space(tau, offset=offset)
    problem = space.problem
    block = space.marginal_block()
    assert space.block == 0
    assert block == 1
    theta = np.array([0.2, -0.125])
    base = base_index(problem, theta)
    found = space.marginal_step(base, block)
    encoded = problem.grouping.blocks[block]
    # Shift by the known global offset before exponentiating the oracle.
    shifted = base - offset
    num = problem.weights * problem.z * np.exp((1 - tau) * shifted)
    den = problem.weights * np.exp((2 - tau) * shifted)
    wanted = np.array(
        [
            np.log(num[encoded.codes == i].sum() / den[encoded.codes == i].sum())
            - offset
            for i in range(encoded.n_levels)
        ]
    )
    np.testing.assert_allclose(found, wanted, rtol=0, atol=4e-13)
    packed = space.marginal_coordinates(theta, block, found)
    slopes, kept = space.unpack(packed)
    np.testing.assert_array_equal(slopes, theta)
    gap = wanted[encoded.codes] - lift(space.basis, embed(space.basis, kept))
    # Only the subsequently profiled block's level constants may be absent.
    eliminated = problem.grouping.blocks[space.block]
    for i in range(eliminated.n_levels):
        np.testing.assert_allclose(np.ptp(gap[eliminated.codes == i]), 0, atol=8e-13)


def _provider(
    space: ConditionalSpace, limit: int, *, marginal: bool = True
) -> tuple[ReducedEvaluator, ReducedLinearLoss, LossCall, Admissions, LinearLoss]:
    problem = space.problem
    budget = Admissions(limit)
    context = SimpleNamespace(
        problem=problem,
        absorbed=AbsorbedOptions(absorbed="profiled"),
        log=WorkLog(),
        variance=problem.variance,
        options=SimpleNamespace(curvature="observed", tol=1e-8, gradient_tol=1e-8),
        sample=SimpleNamespace(omega=1.0, positions=problem.grouping.positions),
        budget=budget,
    )
    offset = np.zeros(problem.n_rows)
    offset.flags.writeable = False
    point = ProfiledPointLoss(
        problem,
        offset=offset,
        variance=problem.variance,
        curvature="observed",
        budget=budget,
    )
    evaluator = ReducedEvaluator(
        cast("Any", context), point, space, attempt=0, warm=None
    )
    if marginal:
        evaluator.marginal_block = space.marginal_block()
    carried = LinearLoss(base_loss=point, fit_intercept=False)
    loss = evaluator.provider_loss(carried, Mock())
    call = LossCall(
        coef=np.zeros(problem.n_slopes),
        X=problem.design,
        y=problem.z,
        sample_weight=problem.weights,
        l2_reg_strength=0.0,
        n_threads=1,
        raw_prediction=problem.offset,
    )
    return evaluator, loss, call, budget, carried


@pytest.mark.parametrize("tau", [1.0, 2.0])
@pytest.mark.parametrize("stage", ["conditional", "loss"])
@pytest.mark.parametrize("limit", [1, 2])
def test_late_refusal_retries_real_cold_profile_and_loss(
    monkeypatch: pytest.MonkeyPatch, tau: float, stage: str, limit: int
) -> None:
    evaluator, loss, call, budget, carried = _provider(_space(tau), limit)
    space = evaluator.space
    attempted = []
    original_reconstruct = space.reconstruct
    original_loss = carried.loss

    def reconstruct(solved: ConditionalSolve) -> ConditionalPoint:
        if attempted:
            assert sys.exception() is None
        point = original_reconstruct(solved)
        attempted.append(point.index)
        if len(attempted) == 1 and stage == "conditional":
            raise FloatingPointError("seed reconstruction unavailable")
        return point

    def criterion(**kwargs: Any) -> np.float64:
        value = original_loss(**kwargs)
        if len(attempted) == 1 and stage == "loss":
            # The real ProfiledPointLoss has populated the shared criterion slot.
            cached = space.initial._last_eval[0]
            assert cached is not None
            np.testing.assert_array_equal(cached[0], attempted[0])
            assert cached[2] is not None
            raise FloatingPointError("seed criterion unavailable")
        return value

    monkeypatch.setattr(space, "reconstruct", reconstruct)
    monkeypatch.setattr(carried, "loss", criterion)
    if limit == 1:
        with pytest.raises(EvaluationLimitError):
            loss.loss(**call)
        assert evaluator.opening is evaluator.warm is None
    else:
        actual_loss = loss.loss(**call)
        other, cold_loss, cold_call, _, _ = _provider(_space(tau), 1, marginal=False)
        assert actual_loss == cold_loss.loss(**cold_call)
        assert other.opening is not None
        assert evaluator.opening is not None
        np.testing.assert_array_equal(evaluator.opening.index, other.opening.index)
        assert evaluator.warm is evaluator.opening.state
        assert not np.array_equal(attempted[0], attempted[1])
        cached = space.initial._last_eval[0]
        assert cached is not None
        np.testing.assert_array_equal(cached[0], other.opening.index)
        assert cached[2] is not None
    assert budget.admitted is None
    assert evaluator.accepted is evaluator.view is None
    assert (
        len(attempted) == len(evaluator.log.profiles) == budget.calls["loss"] == limit
    )
    work = evaluator.log.frozen().marginal_opening
    assert work is not None
    assert (work.block, work.stage) == (1, stage)
    assert work.refusal == (
        "seed reconstruction unavailable"
        if stage == "conditional"
        else "seed criterion unavailable"
    )


@pytest.mark.parametrize(
    ("method", "stage"),
    [("marginal_step", "block"), ("marginal_coordinates", "coordinates")],
)
def test_early_refusal_keeps_the_admitted_cold_loss(
    monkeypatch: pytest.MonkeyPatch, method: str, stage: str
) -> None:
    evaluator, loss, call, budget, _ = _provider(_space(2.0), 1)
    monkeypatch.setattr(
        evaluator.space, method, Mock(side_effect=FloatingPointError("range"))
    )
    assert np.isfinite(loss.loss(**call))
    assert budget.used == len(evaluator.log.profiles) == 1
    work = evaluator.log.frozen().marginal_opening
    assert work is not None
    assert (work.block, work.stage, work.refusal) == (1, stage, "range")


def test_spent_conditional_sweeps_keep_the_original_inner_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator, loss, call, budget, _ = _provider(_space(2.0), 2)
    failure = Mock(side_effect=InnerLimitError("conditional profile spent its sweeps"))
    monkeypatch.setattr(evaluator, "_conditional", failure)
    with pytest.raises(InnerLimitError, match="spent its sweeps"):
        loss.loss(**call)
    failure.assert_called_once()
    assert budget.admitted == "loss"
    assert budget.used == 1
    assert evaluator.log.frozen().marginal_opening == MarginalOpeningWork(
        1, "conditional", "conditional profile spent its sweeps"
    )


_FORMULA = "y ~ x | exporter^year + importer^year + pair"


@pytest.mark.parametrize("tau", [0.85, 2.1])
def test_public_root_initializer_uses_approved_marginal_default(tau: float) -> None:
    frame = threeway_data("wz2", countries=5, years=4).frame
    results, messages = [], []
    assert fe_dispatch._MARGINAL_ROOT_OPENING is True
    for enabled in (False, True):
        with (
            nullcontext()
            if enabled
            else patch.object(fe_dispatch, "_MARGINAL_ROOT_OPENING", False),
            patch.object(
                absorbed_root, "_convex_effects", wraps=absorbed_root._convex_effects
            ) as effects,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = pm.fit(
                _FORMULA,
                frame,
                omega=1,
                tau=tau,
                cluster="pair",
                bread="expected",
                ssc="none",
            )
            messages.append([str(w.message) for w in caught])
            results.append(result)
        effects.assert_called_once()
        work = effects.call_args.args[0].work.marginal_opening
        assert work == (MarginalOpeningWork(2, "accepted") if enabled else None)
    reference, actual = results
    assert actual.success
    assert actual.certificate is None
    assert reference.success
    assert reference.certificate is None
    assert actual.provenance.status == reference.provenance.status
    assert messages[0] == messages[1]
    np.testing.assert_array_equal(actual.sample.positions, reference.sample.positions)
    for a, r, tol in (
        (actual.coef(), reference.coef(), 1e-7),
        (actual.vcov(), reference.vcov(), 1e-7),
        (actual.se(), reference.se(), 1e-7),
        (actual.predict(), reference.predict(), 1e-5),
    ):
        assert (
            np.max(np.abs(np.asarray(a) - np.asarray(r)) / (1 + np.abs(np.asarray(r))))
            <= tol
        )


@pytest.mark.parametrize("certification", ["full", "convergence"])
def test_public_reported_ppml_uses_checked_marginal_opening(certification) -> None:
    frame = threeway_data("wz2", countries=5, years=4).frame
    results, messages = [], []
    for enabled in (False, True):
        with (
            nullcontext()
            if enabled
            else patch.object(
                newton_profiled, "_marginal_opening_family", return_value=False
            ),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = pm.fit(
                _FORMULA,
                frame,
                omega=1,
                tau=1.0,
                certification=certification,
                bread="expected",
                ssc="none",
            )
        results.append(result)
        messages.append([(note.category, str(note.message)) for note in caught])
        history = result._fe.retained_result.envelope.history
        assert history.work.marginal_opening == (
            MarginalOpeningWork(2, "accepted") if enabled else None
        )

    reference, actual = results
    assert actual.provenance.status == reference.provenance.status == (
        "verified" if certification == "full" else "converged"
    )
    assert actual.provenance.level == reference.provenance.level == (
        "strict" if certification == "full" else None
    )
    assert messages[0] == messages[1]
    np.testing.assert_array_equal(actual.sample.positions, reference.sample.positions)
    np.testing.assert_allclose(actual.coef(), reference.coef(), rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(actual.vcov(), reference.vcov(), rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(
        actual.predict(), reference.predict(), rtol=1e-7, atol=1e-10
    )


@pytest.mark.parametrize(
    ("formula", "tau", "start"),
    [
        (_FORMULA, 1.0, [0.125]),
        (_FORMULA, 2.0, None),
        (_FORMULA, 2.1, [0.125]),
        ("y ~ x | pair", 1.0, None),
        ("y ~ x | pair", 2.1, None),
    ],
)
def test_public_direct_fit_explicit_start_and_conditional_largest_leave_seed_unused(
    formula: str, tau: float, start: list[float] | None
) -> None:
    frame = threeway_data("wz2", countries=5, years=4).frame
    with (
        patch.object(
            ConditionalSpace,
            "marginal_step",
            side_effect=AssertionError("unexpected opening"),
        ) as visit,
    ):
        pm.fit(
            formula,
            frame,
            omega=1,
            tau=tau,
            start=start,
            on_failure="return",
            ssc="none",
        )
    visit.assert_not_called()
