"""Independent joint-normal references and optional-native failure controls."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import within

from powermean.fe.absorb import AbsorptionState, absorb
from powermean.fe.absorb_numeric import prepare_weights
from powermean.fe.groups import encode_blocks
from powermean.solve import warm_joint_projection
from powermean.solve.absorbed_rhs import RHSGuard, solve_rhs, within_forcing
from powermean.solve.warm_joint_native import NativeProjection, NativeStep
from powermean.solve.warm_joint_projection import (
    ProjectionControls,
    SlopeControls,
    project,
)


def _problem(blocks, columns, draw, zeros):
    rng = np.random.default_rng(6100 + draw)
    first = np.repeat(np.arange(12), 40)
    second = np.tile(np.arange(10), 48)
    codes = [first, second]
    if blocks == 3:
        codes.append(rng.integers(0, 7, first.size))
    grouping = encode_blocks(codes)
    weights = rng.lognormal(0.0, 0.7, first.size)
    if zeros:
        weights[rng.random(first.size) < 0.2] = 0.0
    values = rng.normal(size=(first.size, columns))
    right = rng.normal(size=first.size)
    prepared = prepare_weights(grouping, weights)
    indicators = np.column_stack(
        [np.eye(block.n_levels)[block.codes] for block in grouping.blocks]
    )
    native = NativeProjection(grouping, tuple(f"x{j}" for j in range(columns)))
    controls = ProjectionControls(
        2e-11, 1e-3, RHSGuard(2e-11, float(first.size), 1e-10), 2000, True
    )
    return native, values, prepared, right, controls, indicators


@pytest.mark.parametrize("blocks", [2, 3])
@pytest.mark.parametrize("columns", [0, 3, 7])
@pytest.mark.parametrize("draw", [0, 1, 2])
@pytest.mark.parametrize("zeros", [False, True])
def test_original_joint_normal_equations_agree_with_dense_reference(
    blocks, columns, draw, zeros
):
    native, values, prepared, right, controls, indicators = _problem(
        blocks, columns, draw, zeros
    )
    found = project(native, values, prepared, right, controls)
    assert found.rhs is not None
    assert found.rhs.converged
    assert found.rhs.absolute
    assert found.rhs.relative or found.rhs.native
    assert found.rhs.initial is not None
    assert found.rhs.maximum is not None
    assert within_forcing(found.rhs.maximum, controls.forcing, found.rhs.initial) or (
        found.rhs.final_accuracy and found.rhs.native
    )
    change = found.rhs.h.copy()
    if columns:
        assert found.slopes is not None
        assert found.slopes.converged
        xt = found.slopes.residual
        slope = np.linalg.solve(xt.T @ (prepared.weights[:, None] * xt), xt.T @ right)
        change += xt @ slope
    joint = np.column_stack((values, indicators))
    normal = joint.T @ (prepared.weights[:, None] * joint)
    expected = np.linalg.lstsq(normal, joint.T @ right, rcond=None)[0]
    np.testing.assert_allclose(change, joint @ expected, rtol=0.0, atol=2e-8)
    np.testing.assert_allclose(
        joint.T @ (right - prepared.weights * change), 0.0, rtol=0.0, atol=2e-7
    )
    if zeros:
        assert not any(call.role == "rhs" for call in found.native.calls)
        assert np.any(right[prepared.weights == 0.0] != 0.0)
        # Keeping zero-curvature scores is material, not a vacuous test.
        omitted = np.where(prepared.weights > 0.0, right, 0.0)
        assert np.max(np.abs(indicators.T @ (right - omitted))) > 1e-3


def test_weights_change_reuses_layout_and_checks_the_new_projection():
    native, values, prepared, right, controls, indicators = _problem(3, 3, 0, False)
    first = project(native, values, prepared, right, controls)
    assert first.slopes is not None
    assert first.slopes.converged
    layout = native._design
    changed = prepare_weights(
        native.grouping, prepared.weights * np.linspace(0.3, 2.0, prepared.n_rows)
    )
    second = project(native, values, changed, right, controls, state=first.slopes.state)
    assert native._design is layout
    assert first.native.setups == second.native.setups == 1
    assert second.slopes is not None
    assert second.slopes.converged
    root = np.sqrt(changed.weights)[:, None]
    expected = (
        values
        - indicators @ np.linalg.lstsq(indicators * root, values * root, rcond=None)[0]
    )
    np.testing.assert_allclose(second.slopes.residual, expected, rtol=0.0, atol=2e-8)


def test_checked_warm_slope_seed_passes_before_native_setup(monkeypatch):
    grouping = encode_blocks([[0, 0, 1, 1]])
    native = NativeProjection(grouping, ("x",))
    prepared = prepare_weights(grouping, np.array([1.0, 1.0, 3.0, 3.0]))
    values = np.array([[4.0], [2.0], [6.0], [4.0]])
    seed = AbsorptionState(grouping, native.columns, (np.array([[3.0], [5.0]]),))
    step = NativeStep(native, prepared.weights)

    def unexpected(_weights):
        pytest.fail("the current weighted seed passed before native setup")

    monkeypatch.setattr(native, "solver", unexpected)
    found, refusal = warm_joint_projection._slopes(
        step, values, prepared, SlopeControls(1e-10, 8, True), seed
    )

    assert found is not None
    assert found.converged
    assert not refusal
    assert found.maximum == 0
    assert found.sweeps == found.visits == found.operators == 0
    assert found.diagnostic_passes == prepared.n_blocks
    assert step.work().setups == 0
    assert step.work().calls == ()
    np.testing.assert_array_equal(found.residual[:, 0], [1.0, -1.0, 1.0, -1.0])


def test_changed_weights_check_the_warm_seed_before_offering_it_to_native(monkeypatch):
    grouping = encode_blocks([[0, 0, 1, 1]])
    native = NativeProjection(grouping, ("x",))
    values = np.array([[1.0], [-1.0], [4.0], [0.0]])
    controls = SlopeControls(1e-10, 8, True)
    seed = AbsorptionState(grouping, native.columns, (np.array([[0.0], [2.0]]),))
    changed = prepare_weights(grouping, np.array([3.0, 1.0, 1.0, 3.0]))
    step = NativeStep(native, changed.weights)
    events = []
    evaluate, slopes = warm_joint_projection.evaluate_point, native.slopes

    def observed_check(*args, **kwargs):
        point = evaluate(*args, **kwargs)
        events.append(("check", point.check))
        return point

    def observed_offer(solver, matrix, state, **options):
        events.append(("native", state))
        return slopes(solver, matrix, state, **options)

    monkeypatch.setattr(warm_joint_projection, "evaluate_point", observed_check)
    monkeypatch.setattr(native, "slopes", observed_offer)
    found, refusal = warm_joint_projection._slopes(
        step, values, changed, controls, seed
    )

    assert found is not None
    assert found.converged
    assert not refusal
    assert events[0][0] == "check"
    assert events[0][1].maximum == 1
    assert events[1][0] == "native"
    assert events[1][1] is seed
    assert found.diagnostic_passes == sum(kind == "check" for kind, _ in events)
    assert len(step.calls) == sum(kind == "native" for kind, _ in events)
    assert step.work().setups == 1
    np.testing.assert_allclose(
        found.residual[:, 0], [0.5, -1.5, 3.0, -1.0], rtol=0, atol=1e-10
    )


@pytest.mark.parametrize("raises", [False, True])
def test_declined_tight_offer_retires_with_original_seed(raises, monkeypatch):
    grouping = encode_blocks([[0, 0, 1, 1]])
    native = NativeProjection(grouping, ("x",))
    prepared = prepare_weights(grouping, np.array([3.0, 1.0, 1.0, 3.0]))
    values = np.array([[1.0], [-1.0], [4.0], [0.0]])
    controls = SlopeControls(1e-10, 8, True)
    seed = AbsorptionState(grouping, native.columns, (np.array([[0.0], [2.0]]),))
    loose_seed = AbsorptionState(
        grouping, native.columns, (np.array([[0.25], [1.25]]),)
    )
    seen = []
    original = native.slopes

    def offer(solver, matrix, state, **options):
        seen.append(state)
        trial = original(solver, matrix, state, **options)
        if len(seen) == 1:
            if raises:
                raise FloatingPointError("controlled refusal after the first solve")
            return seed
        if len(seen) == 2:
            return loose_seed
        return trial

    monkeypatch.setattr(native, "slopes", offer)
    first = NativeStep(native, prepared.weights)
    found, refusal = warm_joint_projection._slopes(
        first, values, prepared, controls, seed
    )
    assert found is not None
    assert found.converged
    assert not refusal
    assert seen[0] is seed
    assert seen[1] is seed
    assert seen[2] is loose_seed
    assert found.diagnostic_passes == (3 if raises else 4)
    np.testing.assert_allclose(
        [call.tolerance for call in first.calls],
        [1e-12, 1e-5, 1e-12],
        rtol=1e-13,
        atol=0,
    )

    later = NativeStep(native, prepared.weights)
    found, refusal = warm_joint_projection._slopes(
        later, values, prepared, controls, seed
    )
    assert found is not None
    assert found.converged
    assert not refusal
    assert seen[3] is seed
    assert len(later.calls) == 1
    assert later.calls[0].tolerance == 1e-5

    other = NativeStep(NativeProjection(grouping, native.columns), prepared.weights)
    fresh, refusal = warm_joint_projection._slopes(
        other, values, prepared, controls, seed
    )
    assert fresh is not None
    assert fresh.converged
    assert not refusal
    assert len(other.calls) == 1
    assert other.calls[0].tolerance == first.calls[0].tolerance
    np.testing.assert_allclose(fresh.residual, found.residual, atol=1e-10, rtol=0)


def test_zero_curvature_skips_the_inbound_seed_check_and_uses_cold_fallback(
    monkeypatch,
):
    grouping = encode_blocks([[0, 0, 1, 1]])
    native = NativeProjection(grouping, ("x",))
    prepared = prepare_weights(grouping, np.array([1.0, 0.0, 1.0, 0.0]))
    values = np.array([[4.0], [2.0], [6.0], [4.0]])
    seed = AbsorptionState(grouping, native.columns, (np.array([[4.0], [6.0]]),))
    step = NativeStep(native, prepared.weights)
    fallback = Mock(wraps=absorb)

    def unexpected(*_args, **_kwargs):
        pytest.fail("zero curvature must skip the warm seed check")

    def unavailable(_weights):
        raise RuntimeError("controlled unavailable native solver")

    monkeypatch.setattr(warm_joint_projection, "evaluate_point", unexpected)
    monkeypatch.setattr(warm_joint_projection, "absorb", fallback)
    monkeypatch.setattr(native, "solver", unavailable)
    found, _ = warm_joint_projection._slopes(
        step, values, prepared, SlopeControls(1e-10, 8, True), seed
    )

    assert found is not None
    assert found.converged
    assert fallback.call_args.kwargs["state"] is None
    assert found.diagnostic_passes == 2
    assert step.work().setups == 1
    assert step.work().calls == ()
    np.testing.assert_array_equal(found.residual[:, 0], [0.0, -2.0, 0.0, -2.0])


def test_foreign_columns_still_raise_the_original_seed_binding_error(monkeypatch):
    grouping = encode_blocks([[0, 0]])
    native = NativeProjection(grouping, ("x",))
    prepared = prepare_weights(grouping, np.ones(2))
    seed = AbsorptionState(grouping, ("other",), (np.zeros((1, 1)),))
    step = NativeStep(native, prepared.weights)
    fallback = Mock(wraps=absorb)
    monkeypatch.setattr(native, "solver", lambda _weights: object())
    monkeypatch.setattr(warm_joint_projection, "absorb", fallback)

    with pytest.raises(ValueError, match="another"):
        warm_joint_projection._slopes(
            step, np.zeros((2, 1)), prepared, SlopeControls(1e-10, 8, True), seed
        )

    assert fallback.call_args.kwargs["state"] is seed
    assert step.work().calls == ()


def test_original_absorber_can_still_accept_an_equivalent_grouping_seed(monkeypatch):
    grouping = encode_blocks([[0, 0]])
    native = NativeProjection(grouping, ("x",))
    prepared = prepare_weights(grouping, np.ones(2))
    seed = AbsorptionState(encode_blocks([[0, 0]]), native.columns, (np.ones((1, 1)),))
    step = NativeStep(native, prepared.weights)
    fallback = Mock(wraps=absorb)
    monkeypatch.setattr(native, "solver", lambda _weights: object())
    monkeypatch.setattr(warm_joint_projection, "absorb", fallback)

    found, _ = warm_joint_projection._slopes(
        step, np.array([[0.0], [2.0]]), prepared, SlopeControls(1e-10, 8, True), seed
    )

    assert found is not None
    assert found.converged
    assert found.state.grouping is grouping
    assert fallback.call_args.kwargs["state"] is seed
    assert found.diagnostic_passes == 1
    assert step.work().calls == ()


def test_seed_range_check_preserves_original_refusal_and_attempted_passes(monkeypatch):
    grouping = encode_blocks([[0, 0]])
    native = NativeProjection(grouping, ("x",))
    prepared = prepare_weights(grouping, np.full(2, 2.0))
    values = np.zeros((2, 1))
    seed = AbsorptionState(grouping, native.columns, (np.full((1, 1), 1e308),))
    step = NativeStep(native, prepared.weights)
    controls = SlopeControls(1e-10, 8, False)
    expected = absorb(
        values,
        prepared,
        native.columns,
        tolerance=controls.tolerance,
        max_sweeps=controls.max_sweeps,
        acceleration=controls.acceleration,
        state=seed,
    )
    fallback = Mock(wraps=absorb)

    def unavailable(_weights):
        raise RuntimeError("controlled unavailable native solver")

    monkeypatch.setattr(native, "solver", unavailable)
    monkeypatch.setattr(warm_joint_projection, "absorb", fallback)
    found, _ = warm_joint_projection._slopes(step, values, prepared, controls, seed)

    assert found is not None
    assert expected.status == found.status == "range"
    assert found.reason == expected.reason
    assert found.diagnostic_passes == expected.diagnostic_passes + 1
    assert fallback.call_args.kwargs["state"] is seed
    assert step.work().calls == ()
    np.testing.assert_array_equal(found.residual, expected.residual)


def test_absolute_rhs_bound_alone_does_not_admit_an_unchanged_native_guess(monkeypatch):
    grouping = encode_blocks([np.zeros(12, dtype=int)])
    native = NativeProjection(grouping, ())
    prepared = prepare_weights(grouping, np.ones(12))
    right = np.full(12, 1e-5)
    controls = ProjectionControls(1e-4, 0.0, RHSGuard(1e-12, 12.0, 1e-10), 8, True)

    def zero_guess(*_args, **_kwargs):
        return (np.zeros((1, 1)),)

    monkeypatch.setattr(native, "rhs", zero_guess)
    found = project(native, np.empty((12, 0)), prepared, right, controls)
    assert found.rhs is not None
    assert found.rhs.converged
    assert found.rhs.relative
    assert found.rhs.work.sweeps == 1  # The original recurrence repaired the offer.
    assert "forcing bounds" in found.native.refusal
    np.testing.assert_array_equal(found.rhs.h, right)


def test_failed_native_call_is_recorded_and_original_rhs_still_runs(monkeypatch):
    grouping = encode_blocks([np.zeros(12, dtype=int)])
    native = NativeProjection(grouping, ())
    prepared = prepare_weights(grouping, np.ones(12))
    controls = ProjectionControls(1e-10, 1e-3, RHSGuard(1e-12, 12.0, 1e-10), 8, True)

    class BrokenSolver:
        has_escalated = False

        def solve(self, *_args, **_kwargs):
            raise RuntimeError("native failure witness")

    monkeypatch.setattr(native, "solver", lambda _weights: BrokenSolver())
    found = project(native, np.empty((12, 0)), prepared, np.ones(12), controls)
    assert found.rhs is not None
    assert found.rhs.converged
    assert found.native.setups == 1
    assert len(found.native.calls) == 1
    assert found.native.calls[0].role == "rhs"
    assert found.native.calls[0].failure == "call did not return"
    assert "native failure witness" in found.native.refusal


def test_bad_controls_refuse_before_native_structure_is_built():
    native, values, prepared, right, controls, _ = _problem(2, 3, 0, False)
    with pytest.raises(ValueError, match="forcing"):
        project(native, values, prepared, right, replace(controls, forcing=1.0))
    assert native._design is None


@pytest.mark.parametrize("bad_coefficient", [np.nan, np.inf, 1e308])
def test_bad_native_rhs_candidate_declines_to_the_original_solution(
    monkeypatch, bad_coefficient
):
    grouping = encode_blocks([np.zeros(12, dtype=int)])
    native = NativeProjection(grouping, ())
    prepared = prepare_weights(grouping, np.full(12, 2.0))
    controls = ProjectionControls(1e-10, 1e-3, RHSGuard(1e-12, 12.0, 1e-10), 8, True)

    def broken_guess(*_args, **_kwargs):
        return (np.full((1, 1), bad_coefficient),)

    monkeypatch.setattr(native, "rhs", broken_guess)
    found = project(native, np.empty((12, 0)), prepared, np.arange(12.0), controls)
    assert found.rhs is not None
    assert found.rhs.converged
    assert "declined" in found.native.refusal
    np.testing.assert_array_equal(found.rhs.h, np.full(12, 2.75))


def test_native_slope_lift_overflow_preserves_the_original_seed_and_solver(monkeypatch):
    grouping = encode_blocks([[0, 0, 1, 1], [0, 1, 0, 1]])
    native = NativeProjection(grouping, ("x",))
    prepared = prepare_weights(grouping, np.ones(4))
    values = np.array([[1.0], [-1.0], [-1.0], [1.0]])
    controls = ProjectionControls(1e-10, 1e-3, RHSGuard(1e-12, 4.0, 1e-10), 8, True)
    original = AbsorptionState(
        grouping, ("x",), (np.full((2, 1), 0.125), np.full((2, 1), -0.0625))
    )
    expected = absorb(
        values,
        prepared,
        native.columns,
        tolerance=controls.tolerance,
        max_sweeps=controls.max_sweeps,
        acceleration=controls.acceleration,
        state=original,
    )
    fallback = Mock(wraps=absorb)

    def broken_seed(*_args, **_kwargs):
        return AbsorptionState(
            grouping, ("x",), (np.full((2, 1), 1e308), np.full((2, 1), 1e308))
        )

    monkeypatch.setattr(native, "slopes", broken_seed)
    monkeypatch.setattr(warm_joint_projection, "absorb", fallback)
    found = project(native, values, prepared, np.zeros(4), controls, state=original)
    assert found.slopes is not None
    assert found.slopes.converged
    assert "slopes declined" in found.native.refusal
    assert fallback.call_args.kwargs["state"] is original
    assert found.slopes.diagnostic_passes == expected.diagnostic_passes + 2
    np.testing.assert_array_equal(found.slopes.residual, expected.residual)
    for old, current in zip(
        expected.state.coefficients, found.slopes.state.coefficients, strict=True
    ):
        np.testing.assert_array_equal(old, current)


def test_complete_cold_rhs_guard_avoids_native_setup_and_keeps_zero_sweeps():
    grouping = encode_blocks([np.zeros(12, dtype=int)])
    native = NativeProjection(grouping, ())
    prepared = prepare_weights(grouping, np.ones(12))
    controls = ProjectionControls(1e-4, 0.0, RHSGuard(1e-12, 12.0, 1e-10), 8, True)
    found = project(native, np.empty((12, 0)), prepared, np.full(12, 1e-13), controls)
    assert found.rhs is not None
    assert found.rhs.converged
    assert found.rhs.native
    assert found.rhs.work.sweeps == 0
    assert found.rhs.work.diagnostic_passes == 2
    assert found.native.setups == 0
    assert found.native.calls == ()
    assert native._design is None
    np.testing.assert_array_equal(found.rhs.h, np.zeros(12))


def test_zero_curvature_rhs_without_slopes_never_sets_up_native():
    grouping = encode_blocks([[0, 0]])
    native = NativeProjection(grouping, ())
    prepared = prepare_weights(grouping, np.array([1.0, 0.0]))
    controls = ProjectionControls(1e-10, 1e-3, RHSGuard(1e-12, 2.0, 1e-10), 8, True)
    found = project(native, np.empty((2, 0)), prepared, np.array([1.0, 2.0]), controls)
    assert found.rhs is not None
    assert found.rhs.converged
    assert found.native.setups == 0
    assert found.native.calls == ()
    np.testing.assert_array_equal(found.rhs.h, np.array([3.0, 3.0]))


@pytest.mark.parametrize("failure_type", [RuntimeError, MemoryError])
def test_escalation_diagnostic_failure_cannot_refuse_a_valid_solution(
    monkeypatch, failure_type
):
    grouping = encode_blocks([np.zeros(12, dtype=int)])
    native = NativeProjection(grouping, ())
    prepared = prepare_weights(grouping, np.ones(12))
    controls = ProjectionControls(1e-10, 1e-3, RHSGuard(1e-12, 12.0, 1e-10), 8, True)
    solver = native.solver(prepared.weights)

    class DiagnosticFailure:
        @property
        def has_escalated(self):
            raise failure_type("metadata witness")

        def solve(self, *args, **kwargs):
            return solver.solve(*args, **kwargs)

    monkeypatch.setattr(native, "solver", lambda _weights: DiagnosticFailure())
    found = project(native, np.empty((12, 0)), prepared, np.ones(12), controls)
    assert found.rhs is not None
    assert found.rhs.converged
    assert found.native.escalated is None
    assert found.native.diagnostic_failure == "metadata witness"


def test_failure_before_native_invocation_is_not_recorded_as_an_invocation(monkeypatch):
    grouping = encode_blocks([np.zeros(12, dtype=int)])
    native = NativeProjection(grouping, ())
    prepared = prepare_weights(grouping, np.ones(12))
    controls = ProjectionControls(1e-10, 1e-3, RHSGuard(1e-12, 12.0, 1e-10), 8, True)

    def no_options(**_kwargs):
        raise MemoryError("options witness")

    monkeypatch.setattr(within, "LsmrOptions", no_options)
    found = project(native, np.empty((12, 0)), prepared, np.ones(12), controls)
    assert found.rhs is not None
    assert found.rhs.converged
    assert found.native.calls == ()
    assert "options witness" in found.native.refusal


@pytest.mark.parametrize("accelerated", [False, True])
@pytest.mark.parametrize("budget", [1, 2, 8])
@pytest.mark.parametrize("zeros", [False, True])
def test_checked_cold_fallback_matches_original_rhs_bits_and_work(
    monkeypatch, accelerated, budget, zeros
):
    native, values, prepared, right, controls, _ = _problem(3, 0, 0, zeros)
    controls = replace(controls, acceleration=accelerated, max_sweeps=budget)

    def unavailable(_weights):
        raise RuntimeError("setup witness")

    monkeypatch.setattr(native, "solver", unavailable)
    found = project(native, values, prepared, right, controls)
    expected = solve_rhs(
        right,
        prepared,
        tolerance=controls.tolerance,
        forcing=controls.forcing,
        guard=controls.guard,
        max_sweeps=budget,
        acceleration=accelerated,
    )
    assert found.rhs is not None
    assert found.rhs.status == expected.status
    assert found.rhs.work == expected.work
    assert found.rhs.h.tobytes() == expected.h.tobytes()
    assert found.rhs.u.tobytes() == expected.u.tobytes()
