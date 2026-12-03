"""Original-system regression tests for joint convergence inference."""

import warnings
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from test_cgm_adjustment_note import _indefinite_multiway_frame
from test_joint_convergence_mode import _panel

import powermean as pm
from powermean.fe.certificate_basis import certificate_basis
from powermean.fe.groups import encode_blocks
from powermean.interface import fe_dispatch
from powermean.inference import absorbed_constant, absorbed_convergence, bread
from powermean.inference.absorbed_convergence import BreadInputs, requested_rows
from powermean.inference.vcov import CovarianceWarning as PortWarning
from powermean.results.absorbed_handoff import retain_absorbed_envelope
from powermean.results.absorbed_sample_binding import UNBOUND
from powermean.solve.absorbed_certificate_point import (
    FreshRows,
    InnerControls,
    WorkStep,
)
from powermean.solve import joint_newton_check
from powermean.solve.reduced_execution import ReducedExecution


@pytest.mark.parametrize("signed", [False, True])
def test_selected_bread_and_different_weight_constant_match_joint_solve(
    signed: bool,
) -> None:
    rng = np.random.default_rng(191)
    i = np.arange(105)
    group = encode_blocks([i % 7, i % 5], names=("firm", "year"))
    basis = certificate_basis(group)
    x = rng.normal(size=(i.size, 2))
    score = rng.normal(size=i.size)
    score[::17] = 0.0
    curvature = rng.uniform(0.75, 1.25, size=i.size)
    if signed:
        curvature[0] = -0.125
    fisher = rng.uniform(0.5, 2, size=i.size)
    rows = FreshRows(score, curvature, np.ones(i.size), False)
    inner = InnerControls(1e-11, 500, True, None)
    steps: list[WorkStep] = []
    with (
        patch.object(
            bread, "block_factorized", wraps=bread.block_factorized
        ) as slope_factors,
        patch.object(
            absorbed_constant,
            "block_factorized",
            wraps=absorbed_constant.block_factorized,
        ) as constant_factors,
    ):
        slopes, constant = requested_rows(
            BreadInputs(x, basis, rows, inner, group),
            curvature,
            "observed",
            steps,
            constant_weights=fisher,
        )
    assert slope_factors.call_count == int(signed)
    assert constant_factors.call_count == 0
    assert constant is not None
    e = np.zeros((i.size, basis.n_kept))
    for block, positions in zip(group.blocks, basis.positions, strict=True):
        cols = positions[block.codes]
        included = cols >= 0
        e[i[included], cols[included]] = 1
    design = np.column_stack((x, e))
    hessian = design.T @ (curvature[:, None] * design)
    target = np.zeros((hessian.shape[0], 3))
    target[:2, :2] = np.eye(2)
    target[2:, 2] = (e.T @ fisher) / fisher.sum()
    expected = score[:, None] * (design @ np.linalg.solve(hessian.T, target))
    np.testing.assert_allclose(slopes, expected[:, :2], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        constant.influence, expected[:, 2], rtol=1e-10, atol=1e-12
    )
    assert any(step.name == "requested bread factor" for step in steps) == signed
    assert (
        any(step.name == "requested reporting constant factor" for step in steps)
        == signed
    )


@pytest.mark.parametrize("organization", ["profiled", "index"])
def test_same_final_projection_serves_requested_ppml_bread(organization, monkeypatch):
    frame = _panel()
    opts = {
        "solver_options": {"absorbed_options": {"absorbed": organization}},
        "bread": "expected",
    }
    original = absorbed_convergence._final_rows
    original_check = absorbed_convergence.joint_check

    def without_newton_offer(*args, **kwargs):
        checked = original_check(*args, **kwargs)
        return replace(checked, projection=None, gram=None, factor=None)

    with (
        patch.object(absorbed_convergence, "_final_rows", return_value=None),
        patch.object(absorbed_convergence, "joint_check", without_newton_offer),
    ):
        cold = pm.ppml("y ~ x1 + x2 | a + b", frame, **opts)
    with patch.object(
        absorbed_convergence, "_expected_slope_rows", wraps=bread._expected_slope_rows
    ) as absorbed:
        warm = pm.ppml("y ~ x1 + x2 | a + b", frame, **opts)
    assert warm.success
    assert cold.success
    assert absorbed.call_count == 0
    np.testing.assert_allclose(warm.vcov(), cold.vcov(), rtol=0, atol=1e-10)
    steps = warm.provenance.convergence["work"]
    assert any(item["name"] == "requested bread Newton projection"
               and item["status"] == "completed" for item in steps)

    def invalid_gram(record, final, curvature):
        assert final is not None
        assert final.absorbed is not None
        altered = replace(final.absorbed, matrix=2.0 * final.absorbed.matrix)
        return original(record, replace(final, absorbed=altered), curvature)

    monkeypatch.setattr(absorbed_convergence, "_final_rows", invalid_gram)
    with (
        patch.object(absorbed_convergence, "joint_check", without_newton_offer),
        patch.object(
            absorbed_convergence, "_expected_slope_rows", wraps=bread._expected_slope_rows
        ) as absorbed,
    ):
        fallback = pm.ppml("y ~ x1 + x2 | a + b", frame, **opts)
    assert fallback.success
    assert absorbed.call_count == 1
    np.testing.assert_array_equal(fallback.vcov(), cold.vcov())


def test_profiled_endpoint_uses_its_final_factor_before_rebuilding_work():
    """A real final producer serves the action and its original inference rows."""
    frame = _panel()
    options = {
        "solver_options": {"absorbed_options": {"absorbed": "profiled"}},
        "bread": "expected", "ssc": "none",
    }
    with (
        warnings.catch_warnings(record=True) as cold_notes,
        patch.object(ReducedExecution, "offer", return_value=None),
    ):
        cold = pm.ppml("y ~ x1 + x2 | a + b", frame, **options)
    original = ReducedExecution._direct_step
    final_actions = []

    def observed_action(execution, factor, right):
        if factor is execution.final:
            final_actions.append(factor)
        return original(execution, factor, right)

    with (
        warnings.catch_warnings(record=True) as warm_notes,
        patch.object(ReducedExecution, "_direct_step", observed_action),
        patch.object(joint_newton_check, "_workspace", side_effect=AssertionError("rebuilt endpoint workspace")),
        patch.object(joint_newton_check, "solve", side_effect=AssertionError("repeated endpoint absorption")),
        patch.object(joint_newton_check, "block_factorized", side_effect=AssertionError("repeated endpoint factor")),
    ):
        warm = pm.ppml("y ~ x1 + x2 | a + b", frame, **options)
    assert warm.success and cold.success
    assert len(final_actions) == 1
    assert warm.provenance.status == cold.provenance.status == "converged"
    assert [(n.category, str(n.message)) for n in warm_notes] == [
        (n.category, str(n.message)) for n in cold_notes
    ]
    np.testing.assert_array_equal(warm.sample.positions, cold.sample.positions)
    np.testing.assert_array_equal(warm.coef(), cold.coef())
    np.testing.assert_array_equal(warm.predict(), cold.predict())
    np.testing.assert_allclose(warm.vcov(), cold.vcov(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(warm.se(), cold.se(), rtol=0, atol=1e-10)
    equations = []
    for fit in (warm, cold):
        check = fit.provenance.convergence
        if "check" in check:
            check = check["check"]
        step, = [e for e in check["equations"] if e["name"] == "one more Newton step"]
        assert 0 <= step["residual"] <= step["bound"] == 1e-8
        equations.append(step["residual"])
    assert equations[0] == pytest.approx(equations[1], rel=1e-6, abs=1e-15)
    steps = warm.provenance.convergence["work"]
    assert any(item["name"] == "Newton check final factor" and item["status"] == "completed"
               for item in steps)
    assert any(item["name"] == "requested bread Newton projection"
               and item["status"] == "completed" for item in steps)
    assert not any(item["name"] == "requested bread Newton factor" for item in steps)


@pytest.mark.parametrize("offer", ["zero", "double"])
def test_faulty_optional_newton_gram_keeps_current_inference(offer):
    """A rejected warm cache leaves the real same-point cold calculation."""
    rng = np.random.default_rng(912)
    n = 280
    x = rng.normal(size=n)
    frame = pd.DataFrame({
        "y": np.exp(.1 + .18*x) * rng.gamma(3, 1/3, n),
        "x": x, "g": np.arange(n) % 8, "h": np.arange(n) // 8 % 7,
    })
    original = absorbed_convergence.joint_check

    def without_offer(*args, **kwargs):
        checked = original(*args, **kwargs)
        assert checked.equation.passed
        return replace(checked, projection=None, gram=None, factor=None)

    def faulty_offer(*args, **kwargs):
        checked = original(*args, **kwargs)
        assert checked.equation.passed and checked.gram is not None
        gram = np.zeros_like(checked.gram) if offer == "zero" else 2*checked.gram
        return replace(checked, gram=gram)

    options = {"ssc": "none", "bread": "expected", "on_failure": "return"}
    with patch.object(absorbed_convergence, "joint_check", without_offer):
        cold = pm.ppml("y ~ x | g + h", frame, **options)
    with patch.object(absorbed_convergence, "joint_check", faulty_offer):
        found = pm.ppml("y ~ x | g + h", frame, **options)
    assert cold.success and found.success
    np.testing.assert_array_equal(found.sample.positions, cold.sample.positions)
    np.testing.assert_array_equal(found.coef(), cold.coef())
    np.testing.assert_array_equal(found.predict(), cold.predict())
    np.testing.assert_allclose(found.vcov(), cold.vcov(), rtol=1e-10, atol=0)
    np.testing.assert_allclose(found.se(), cold.se(), rtol=1e-10, atol=0)
    work = found.provenance.convergence["work"]
    assert any(item["name"] == "requested bread Newton projection"
               and item["status"] == "refused" for item in work)


def test_imported_audit_rejects_another_fit_inference_payload():
    """The frozen two-audit witness keeps all recipient links and replaces V/SE."""
    def frame(seed):
        rng = np.random.default_rng(seed)
        n = 222
        g, h = rng.integers(10, size=n), rng.integers(8, size=n)
        x = rng.normal(size=n)
        y = np.exp(.2 + .1*x + .14*np.sin(g) + rng.normal(scale=.25, size=n))
        return pd.DataFrame({"y": y, "x": x, "g": g, "h": h})

    audits = []
    original = fe_dispatch._joint_audit

    def capture(*args, **kwargs):
        audit = original(*args, **kwargs)
        audits.append(audit)
        return audit

    with patch.object(fe_dispatch, "_joint_audit", capture):
        fits = [pm.ppml("y ~ x | g + h", frame(seed)) for seed in (1, 2)]
    assert all(fit.success for fit in fits)
    first, second = audits
    recipient, donor = first.convergence.inference, second.convergence.inference
    assert not np.array_equal(recipient.covariance.covariance, donor.covariance.covariance)
    # The real producer already owns immutable numerical products; binding them
    # needs references, not another scan or copy of the influence rows.
    for array in (recipient.covariance.covariance, recipient.influence):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    copied = replace(recipient)
    clean = replace(first, convergence=replace(first.convergence, inference=copied))
    retained = retain_absorbed_envelope(clean, request=recipient.request)
    assert retained.accepted
    np.testing.assert_array_equal(retained.vcov(), fits[0].vcov())
    np.testing.assert_array_equal(retained.se(), fits[0].se())

    reported = type(recipient.reported)(
        gamma=recipient.reported.gamma, order=recipient.order,
        standard_errors=donor.reported.standard_errors,
    )
    mixed = replace(
        recipient, covariance=donor.covariance, reported=reported,
        details=donor.details, influence=donor.influence,
    )
    self_consistent = tuple(getattr(mixed, name) for name in (
        "point", "basis", "rows", "request", "order", "covariance", "reported",
        "details", "influence",
    ))
    with pytest.raises(TypeError):
        type(recipient._products)()
    for offered in (
        mixed,
        replace(mixed, _products=self_consistent),
        replace(mixed, _products=donor._products),
    ):
        foreign = replace(first, convergence=replace(first.convergence, inference=offered))
        with pytest.raises(ValueError) as refused:
            retain_absorbed_envelope(foreign, request=recipient.request)
        assert str(refused.value) == UNBOUND

    # A read-only buffer still permits a dtype change on its exposed header.
    # The original, genuinely issued receipt must detect that interpretation.
    errors = recipient.reported.standard_errors
    dtype = errors.dtype
    with warnings.catch_warnings():
        # NumPy 2.5 warns about this deliberate hostile header mutation.
        warnings.filterwarnings(
            "ignore", "Setting the dtype on a NumPy array has been deprecated", DeprecationWarning,
        )
        try:
            errors.dtype = np.int64
            with pytest.raises(ValueError) as refused:
                retain_absorbed_envelope(first, request=recipient.request)
            assert str(refused.value) == UNBOUND
        finally:
            errors.dtype = dtype


def test_zero_curvature_support_checks_original_backward_error(monkeypatch):
    ids = np.repeat(np.arange(4), 4)
    group = encode_blocks([ids], names=("g",))
    basis = certificate_basis(group)
    rng = np.random.default_rng(759)
    x = rng.normal(size=(ids.size, 2))
    c = rng.uniform(0.5, 2.0, size=ids.size)
    c[1:4] = 0.0
    scores = rng.normal(size=ids.size)
    inputs = BreadInputs(
        x,
        basis,
        FreshRows(scores, c, np.ones(ids.size), False),
        InnerControls(1e-11, 200, True, None),
        group,
    )
    actual, _ = requested_rows(inputs, c, "observed", [])
    design = np.column_stack([x, np.eye(4)[ids]])
    rhs = np.eye(design.shape[1], x.shape[1])
    columns = np.linalg.solve(design.T @ (c[:, None] * design), rhs)
    expected = scores[:, None] * (design @ columns)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    original = bread._slope_map_and_factor

    def wrong_action(*args, **kwargs):
        mapped, factor = original(*args, **kwargs)
        changed = mapped.columns.copy()
        changed[0, 0] += 0.05
        return replace(mapped, columns=changed), factor

    monkeypatch.setattr(bread, "_slope_map_and_factor", wrong_action)
    with pytest.raises(FloatingPointError, match="original slope equations"):
        requested_rows(inputs, c, "observed", [])


def test_signed_joint_request_refuses_at_fit_but_preserves_explicit_view():
    original = _indefinite_multiway_frame()
    frame = pd.concat([original.assign(g=0), original.assign(g=1)], ignore_index=True)
    raw = {"cluster": "a + b", "psd": "none"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = pm.ppml("y ~ x | g", frame, retain=("a", "b"), keep_influence=True)
        view = fit.with_vcov({**raw, "ssc": "none"})
        assert view.vcov().loc["x", "x"] < 0
        assert np.isnan(view.se().loc["x"])
        with pytest.raises(pm.ConvergenceError) as failed:
            pm.ppml("y ~ x | g", frame, vcov=raw, ssc="none")
        refused = pm.ppml("y ~ x | g", frame, vcov=raw, ssc="none", on_failure="return")
    assert any(issubclass(item.category, (pm.CovarianceWarning, PortWarning)) for item in caught)
    assert failed.value.identifier == "convergence.unusable_covariance"
    assert "'x'" in str(failed.value)
    assert not refused.success
    assert refused.certificate is None
    assert refused.provenance.convergence["unusable_coefficients"] == ("x",)
    with pytest.raises(pm.ConvergenceError) as withheld:
        refused.se()
    assert withheld.value.identifier == failed.value.identifier
