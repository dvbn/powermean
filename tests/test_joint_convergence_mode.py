"""The public joint policy keeps native/fresh admission distinct from full proof."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import powermean as pm


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(20261129)
    n = 480
    frame = pd.DataFrame(
        {
            "a": np.tile(np.arange(12), 40),
            "b": np.repeat(np.arange(10), 48),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
        }
    )
    q = 0.1 + 0.15 * frame.x1 - 0.08 * frame.x2
    q += 0.12 * np.sin(frame.a) + 0.07 * np.cos(frame.b)
    frame["y"] = np.exp(q) * rng.gamma(4.0, 0.25, n)
    return frame


@pytest.mark.parametrize("family", [1.0, 1.5, 2.0, 0.5, 2.1, pm.NB2(0.4)])
@pytest.mark.parametrize("bread", ["observed", "expected"])
def test_joint_modes_have_genuine_inference_and_separate_proof(family, bread):
    frame = _panel()
    variance = {"tau": family} if isinstance(family, float) else {"variance": family}
    options = dict(variance, bread=bread, vcov="HC0", ssc="none")
    # The positive panel's exterior tau>2 exists; tau<1 retains its coverage note.
    with pytest.warns(pm.CoverageWarning) if family == 0.5 else _no_warning_context():
        native = pm.fit("y ~ x1 + x2 | a + b", frame, **options)
    with pytest.warns(pm.CoverageWarning) if family == 0.5 else _no_warning_context():
        full = pm.fit("y ~ x1 + x2 | a + b", frame, certification="full", **options)
    assert native.success and native.provenance.status == "converged"
    assert not native.provenance.certified and native.certificate is None
    assert native.provenance.convergence is not None
    assert native.provenance.options["certification"] == "convergence"
    assert full.provenance.certified and full.certificate is not None
    np.testing.assert_allclose(native.coef(), full.coef(), atol=1e-7, rtol=0)
    np.testing.assert_allclose(native.vcov(), full.vcov(), atol=1e-7, rtol=0)
    left, right = np.asarray(native.predict()), np.asarray(full.predict())
    scale = 1.0 + np.abs(right)
    np.testing.assert_allclose(left / scale, right / scale, atol=1e-5, rtol=0)


def _no_warning_context():
    from contextlib import nullcontext

    return nullcontext()


def test_default_does_not_form_full_point_certificate(monkeypatch):
    import powermean.solve.absorbed_certificate as certificate

    def forbidden(*args, **kwargs):
        raise AssertionError("full point certification was not requested")

    monkeypatch.setattr(certificate, "certify_point", forbidden)
    monkeypatch.setattr(certificate, "positive_support", forbidden)
    result = pm.ppml("y ~ x1 + x2 | a + b", _panel(), bread="expected")
    assert result.success and result.certificate is None
    assert np.isfinite(np.asarray(result.vcov())).all()


def test_external_handoff_cannot_remove_the_mandatory_newton_action(monkeypatch):
    from dataclasses import replace

    from powermean.interface import fe_dispatch
    from powermean.results.absorbed_binding import admit_absorbed_graph

    captured = []
    original = fe_dispatch._joint_audit

    def capture(*args, **kwargs):
        audit = original(*args, **kwargs)
        captured.append(audit)
        return audit

    monkeypatch.setattr(fe_dispatch, "_joint_audit", capture)
    result = pm.ppml("y ~ x1 + x2 | a + b", _panel())
    assert result.success
    audit, = captured
    record = audit.convergence
    assert record is not None and record.newton is not None
    without = replace(
        record, newton=None,
        check=replace(record.check, equations=tuple(
            x for x in record.check.equations if x.name != "one more Newton step"
        )),
    )
    with pytest.raises(ValueError, match="not bound"):
        admit_absorbed_graph(replace(audit, convergence=without))


def test_unavailable_original_action_keeps_its_external_handoff_reason(monkeypatch):
    from powermean.interface import fe_dispatch
    from powermean.results.absorbed_handoff import retain_absorbed_envelope

    captured = []
    original = fe_dispatch._joint_audit

    def capture(*args, **kwargs):
        audit = original(*args, **kwargs)
        captured.append(audit)
        return audit

    monkeypatch.setattr(fe_dispatch, "_joint_audit", capture)
    # At q=0 the score is exactly zero. All slope-bearing rows have zero
    # observed curvature, so the required current action is unavailable.
    frame = pd.DataFrame({
        "y": [.5, .5, 1.5, 1.5], "x": [1., -1., 0., 0.], "g": [0, 0, 0, 0],
    })
    fit = pm.fit(
        "y ~ x | g", frame, tau=3., start=[0.], bread="expected",
        ssc="none", on_failure="return",
    )
    assert not fit.success and fit.provenance.status == "equation_check_failed"
    audit, = captured
    assert audit.convergence.newton.correction is None
    original_step = audit.convergence.newton.equation
    assert original_step.reason == "original Newton action unavailable"
    assert any(step.name == "Newton check action" and step.detail
               for step in audit.convergence.work)
    retained = retain_absorbed_envelope(audit)
    assert not retained.accepted


def test_failed_fresh_joint_replay_is_named_and_does_not_recertify(monkeypatch):
    import powermean.solve.absorbed_certificate as certificate
    import powermean.solve.absorbed_convergence as convergence

    def forbidden(*args, **kwargs):
        raise AssertionError("failed required replay cannot invoke full certification")

    monkeypatch.setattr(certificate, "certify_point", forbidden)
    monkeypatch.setattr(convergence, "_native_gradient", lambda *a, **k: np.ones(1))
    result = pm.ppml(
        "y ~ x1 + x2 | a + b", _panel(), on_failure="return"
    )
    assert result.provenance.status == "equation_check_failed"
    assert not result.success and result.certificate is None
    with pytest.raises(pm.ConvergenceError) as error:
        result.se()
    assert error.value.identifier == "convergence.equation_check_failed"
    assert "units=" in str(error.value) and "bound=" in str(error.value)


def test_failed_required_root_replay_is_terminal_without_a_new_search(monkeypatch):
    import powermean.solve.absorbed_convergence as convergence

    calls = []

    def failed_score(*args):
        calls.append(True)
        return np.ones(1)

    monkeypatch.setattr(convergence, "moment", failed_score)
    result = pm.fit(
        "y ~ x1 + x2 | a + b", _panel(), tau=2.1, on_failure="return"
    )
    assert result.provenance.status == "equation_check_failed"
    assert not result.success and result.certificate is None
    assert len(calls) == 1
    with pytest.raises(pm.ConvergenceError) as error:
        result.vcov()
    assert error.value.identifier == "convergence.equation_check_failed"
