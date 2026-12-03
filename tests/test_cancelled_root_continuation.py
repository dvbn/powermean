"""Continuation recovery must preserve both the reference point and covariance."""

import warnings
import sys
from decimal import Decimal, localcontext
from typing import cast

import numpy as np
import pandas as pd
import pytest
from fe_route_panels import arithmetic_effect_mean

import powermean as pm
from powermean.errors import ConvergenceError
from powermean.interface.fe_cancelled_result import CancelledResultBackend
from powermean.model.variance import PowerVariance
from powermean.results.result import Result
from powermean.solve import continuation_path
from powermean.solve.continuation_path import ContinuationPath


def _data(exponent: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [-3.0, 1.0, 1.0, 1.0, 3.0, -1.0, -1.0, -1.0],
            "y": [1.0, 0.0, 0.0, 0.0, 1.0 + 2.0**-exponent, 0.0, 0.0, 0.0],
            "g": [0] * 4 + [1] * 4,
        }
    )


def _reference(exponent: int) -> tuple[float, float, list[float]]:
    # At tau=.5 the scalar root satisfies tanh(3 beta / 2)^3=(b-a)/(b+a).
    # The sandwich uses the exact derivative and two group scores at that root.
    with localcontext() as context:
        context.prec = 70
        a = Decimal(1)
        b = a + Decimal(2) ** -exponent
        width = (((b - a) / (b + a)).ln() / 3).exp()
        beta = ((1 + width) / (1 - width)).ln() / 3
        half, three_halves = Decimal("4.5"), Decimal("1.5")
        denominator_a = (-half * beta).exp() + 3 * (three_halves * beta).exp()
        denominator_b = (half * beta).exp() + 3 * (-three_halves * beta).exp()
        derivative_a = -half * (-half * beta).exp() + half * (three_halves * beta).exp()
        derivative_b = half * (half * beta).exp() - half * (-three_halves * beta).exp()
        hessian = 12 * b * derivative_b / denominator_b**2
        hessian -= 12 * a * derivative_a / denominator_a**2
        group_score = -12 * a / denominator_a
        covariance = 2 * group_score**2 / hessian**2
        means = [a / 4, *([a * (4 * beta).exp() / 4] * 3)]
        means += [b / 4, *([b * (-4 * beta).exp() / 4] * 3)]
        return float(beta), float(covariance), [float(value) for value in means]


@pytest.mark.parametrize("exponent", [18, 26, 30, 34, 36])
@pytest.mark.parametrize("retry", [0, 1])
def test_controlled_deep_path_retains_reference_accuracy(
    exponent: int,
    retry: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Diagnostic only: preserve the independent point/V comparison of this
    # intentionally flat family. R27's DEFAULT cap is tested separately below.
    monkeypatch.setattr(continuation_path, "MAX_REFINEMENTS", 20)
    data = _data(exponent)
    beta, covariance, means = _reference(exponent)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x | g",
            data,
            tau=0.5, certification="full",
            cancel="g",
            cluster="g",
            ssc="none",
            solver_options={"retry": retry},
            on_failure="return",
        )
    assert fit.provenance.certified
    trace = cast("dict[str, object]", fit.provenance.to_dict()["trace"])
    assert trace["continuation_used"]
    np.testing.assert_array_equal(fit.sample.positions, np.arange(len(data)))
    np.testing.assert_allclose(fit.coef(), [beta], rtol=0.0, atol=1e-7)
    if exponent == 18:
        np.testing.assert_allclose(fit.vcov(), [[covariance]], rtol=1e-7, atol=0.0)
    else:
        # R25: the double-precision bisected weak root is returned unchanged.
        # Four reliable SE digits, rather than 1e-7 covariance, are the approved
        # bar on this nearly degenerate family (including k26 without polishing).
        np.testing.assert_allclose(fit.se(), [np.sqrt(covariance)], rtol=1e-4, atol=0.0)
    assert not any(
        getattr(note.message, "identifier", None) == "numerical.recovered_se_precision"
        for note in caught
    )
    np.testing.assert_allclose(arithmetic_effect_mean(fit, data), means, rtol=1e-7, atol=1e-7)


def test_successful_default_keeps_the_existing_selected_root() -> None:
    data = pd.DataFrame(
        {
            "x": [-3.0, 1.0, 2.0, -0.1, 0.1] * 4,
            "y": [1e-8, 100.0, 1e-8, 0.1, 50.0] * 4,
            "g": np.repeat(np.arange(8), [3, 2] * 4),
        }
    )
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x | g", data, tau=1.5, cancel="g", cluster="g", ssc="none"
        )
    assert fit.provenance.status == "converged"
    trace = cast("dict[str, object]", fit.provenance.to_dict()["trace"])
    assert not trace["continuation_used"]
    np.testing.assert_allclose(fit.coef(), [7.642066513080865], rtol=1e-7, atol=0.0)
    np.testing.assert_allclose(fit.se(), [1.9383230940302736], rtol=1e-7, atol=0.0)


@pytest.mark.parametrize("exponent", [18, 26, 30, 34, 36])
@pytest.mark.parametrize("retry", [0, 1])
def test_default_refuses_a_non_small_or_unresolved_tail_step(exponent, retry):
    from powermean.interface import cancelled_fit

    checked = False
    action_code = cancelled_fit.check_newton.__code__
    solve_codes = {
        cancelled_fit.solve_cancelled_root.__code__,
        cancelled_fit.run_cancelled_attempts.__code__,
        cancelled_fit.solve_cancelled_tau1.__code__,
    }

    def observe(frame, event, value):
        nonlocal checked
        if event == "return" and frame.f_code is action_code:
            checked = True
        elif event == "call" and frame.f_code in solve_codes:
            assert not checked, "a failed final Newton check started another solve"

    previous = sys.getprofile()
    try:
        sys.setprofile(observe)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            fit = pm.fit(
                "y ~ 0 + x | g", _data(exponent), tau=.5, cancel="g", cluster="g",
                ssc="none", solver_options={"retry": retry}, on_failure="return",
            )
    finally:
        sys.setprofile(previous)
    assert checked
    assert not fit.success and fit.provenance.status == "equation_check_failed"
    assert fit.certificate is None
    np.testing.assert_array_equal(fit.sample.positions, np.arange(8))
    check = fit.provenance.convergence
    assert check["native_converged"]
    step, = [x for x in check["equations"] if x["name"] == "one more Newton step"]
    assert step["bound"] == 1e-8
    if np.isfinite(step["residual"]):
        envelope = fit._fe.envelope
        state = envelope._capture.equations(envelope.identified_point, variance=PowerVariance(.5))
        identity = np.eye(state.score.size)
        matrix = np.column_stack([state.jac_vec(column) for column in identity])
        delta = np.linalg.solve(matrix, state.score)
        expected = np.sqrt(np.mean(state.design.matvec(delta)**2))
        assert step["residual"] == pytest.approx(expected, rel=1e-8)
        assert step["residual"] > step["bound"]
    else:
        assert "unavailable" in step["reason"]
    with pytest.raises(ConvergenceError):
        fit.se()


def _spent(fit: Result) -> tuple[int, int]:
    envelope = cast("CancelledResultBackend", fit._fe).envelope
    initializer = envelope.initializer
    assert initializer is not None
    stages = envelope.root_stages
    return (
        initializer.iterations + sum(stage.iterations for stage in stages),
        initializer.evaluations + sum(stage.evaluations for stage in stages),
    )


@pytest.mark.parametrize("kind", ["max_iter", "max_evaluations"])
@pytest.mark.parametrize("shortfall", [1, 2])
def test_recovery_respects_shared_allowances_and_returned_accuracy(
    kind: str,
    shortfall: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise budget accounting on a recovered diagnostic point, not an
    # assertion that the production default must chase this deep weak root.
    monkeypatch.setattr(continuation_path, "MAX_REFINEMENTS", 20)
    data = _data(26)
    _, covariance, _ = _reference(26)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        full = pm.fit(
            "y ~ 0 + x | g", data, tau=0.5, certification="full", cancel="g", cluster="g", ssc="none"
        )
        index = 0 if kind == "max_iter" else 1
        limit = _spent(full)[index] - shortfall
        assert limit > 0
        limited = pm.fit(
            "y ~ 0 + x | g",
            data,
            tau=0.5, certification="full",
            cancel="g",
            cluster="g",
            ssc="none",
            solver_options={kind: limit},
            on_failure="return",
        )
    assert _spent(limited)[index] <= limit
    if limited.success:
        # Same R25 weak-root exception; the shared budget adds no polishing work.
        np.testing.assert_allclose(
            limited.se(), [np.sqrt(covariance)], rtol=1e-4, atol=0.0
        )


def test_a_short_failed_interval_is_subdivided_without_repeating_the_origin() -> None:
    path = ContinuationPath(PowerVariance(2.25), 0.5, 10, origin=2.0)
    middle = path.next_variance()
    assert middle == PowerVariance(2.125)
    path.accepted(middle)
    target = path.next_variance()
    assert target == PowerVariance(2.25)
    path.accepted(target)
    assert path.next_variance() is None


def test_an_interval_without_a_representable_midpoint_ends() -> None:
    target = PowerVariance(float(np.nextafter(2.0, np.inf)))
    path = ContinuationPath(target, 0.5, 10, origin=2.0)
    assert path.next_variance() is None


def test_explicit_never_policy_keeps_continuation_disabled() -> None:
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x | g",
            _data(26),
            tau=0.5,
            cancel="g",
            cluster="g",
            ssc="none",
            solver_options={"root_options": {"continuation": "never"}},
            on_failure="return",
        )
    assert not fit.success
    trace = cast("dict[str, object]", fit.provenance.to_dict()["trace"])
    assert not trace["continuation_used"]
    envelope = cast("CancelledResultBackend", fit._fe).envelope
    assert len(envelope.root_stages) == 1


@pytest.mark.parametrize("exponent", [18, 26])
def test_controlled_deep_mixed_path_matches_the_exact_root(
    exponent: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(continuation_path, "MAX_REFINEMENTS", 20)
    beta, variance, means = _reference(exponent)
    pieces: list[pd.DataFrame] = []
    signs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    for rotation in range(4):
        for first, second in signs:
            piece = _data(exponent)
            piece["z"] = first * piece.x
            piece["w"] = second * piece.x
            piece["h"] = (np.arange(len(piece)) % 4 + rotation) % 4
            piece["g"] += 2 * len(pieces)
            pieces.append(piece)
    data = pd.concat(pieces, ignore_index=True)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x + z + w | g + h",
            data,
            tau=0.5, certification="full",
            cancel="g",
            cluster="g",
            ssc="none",
            on_failure="return",
        )
    assert fit.provenance.certified
    np.testing.assert_allclose(fit.coef(), [beta, 0.0, 0.0], rtol=0.0, atol=1e-7)
    # R25 also covers this same nearly degenerate root in a mixed topology.
    # Compare the full covariance in independent SE-product units: off-diagonal
    # roundoff at a large SE scale must not imply lost SE digits. k18 retains
    # the stronger diagonal/SE check; k26 uses the approved four-digit bar.
    np.testing.assert_allclose(
        np.asarray(fit.vcov()) / (variance / len(pieces)),
        np.eye(3),
        rtol=0.0,
        atol=2e-4,
    )
    np.testing.assert_allclose(
        fit.se(),
        np.full(3, np.sqrt(variance / len(pieces))),
        rtol=1e-7 if exponent == 18 else 1e-4,
        atol=0.0,
    )
    np.testing.assert_allclose(
        arithmetic_effect_mean(fit, data), np.tile(means, len(pieces)), rtol=1e-7, atol=1e-7
    )


@pytest.mark.parametrize("exponent", [18, 26, 30, 34, 36, 38, 42, 46])
@pytest.mark.parametrize("retry", [0, 1])
def test_default_cap_withholds_deep_weak_targets(exponent: int, retry: int) -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = pm.fit(
            "y ~ 0 + x | g",
            _data(exponent),
            tau=0.5,
            cancel="g",
            cluster="g",
            ssc="none",
            solver_options={"retry": retry},
            on_failure="return",
        )
    assert not fit.success
    np.testing.assert_array_equal(fit.sample.positions, np.arange(8))
    envelope = cast("CancelledResultBackend", fit._fe).envelope
    assert (
        sum(stage.variance.tau not in (0.5, 1.0, 1.5) for stage in envelope.root_stages)
        <= 2
    )
    assert not any(
        getattr(note.message, "identifier", None) == "numerical.recovered_se_precision"
        for note in caught
    )
    for request in (fit.se, fit.vcov, fit.tidy):
        with pytest.raises(ConvergenceError):
            request()


def test_path_wide_cap_does_not_reset_after_accepted_midpoints() -> None:
    path = ContinuationPath(PowerVariance(2.25), 0.5, 10, origin=2.0)
    middle = path.next_variance()
    assert middle == PowerVariance(2.125)
    path.accepted(middle)
    target = path.next_variance()
    assert target == PowerVariance(2.25)
    assert path.rejected(target)
    middle = path.next_variance()
    assert middle == PowerVariance(2.1875)
    path.accepted(middle)
    target = path.next_variance()
    assert target == PowerVariance(2.25)
    assert not path.rejected(target)
