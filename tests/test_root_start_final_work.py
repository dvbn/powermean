"""R43: root starts bind their native work without a terminal slope projection."""

from dataclasses import replace

import pytest

import powermean as pm
from powermean.interface import fe_dispatch, fe_root, retained_admission
from powermean.results.absorbed_assessment_handoff import AssessmentHandoff
from powermean.results.absorbed_binding import admit_absorbed_graph
from powermean.results.numeric_assessment import NumericAssessmentHandoff
from powermean.solve.absorbed_certificate import (
    CandidateAudit,
    certify_candidate,
    certify_point,
)
from powermean.solve.absorbed_certificate_history import profiled_history
from powermean.solve.absorbed_certificate_point import problem_of
from powermean.solve.assessment import certificate_controls
from powermean.solve.profiled_trigger import WholePoint
from powermean.testing import threeway_data


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("tau", [0.85, 2.1])
@pytest.mark.parametrize("owned", [True, False])
def test_root_start_owns_only_its_declared_final_work(
    tau: float, owned: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    solve = fe_root.solve_absorbed_root

    def capture(*args, **kwargs):
        candidate = solve(*args, **kwargs)
        seen.append(candidate)
        return candidate

    monkeypatch.setattr(fe_root, "solve_absorbed_root", capture)
    if not owned:
        monkeypatch.setattr(fe_dispatch, "_OWNED_ROOT_AUDIT", None)
    data = threeway_data("wz2", countries=6, years=4)
    result = pm.fit(
        data.formula,
        data.frame,
        omega=1,
        tau=tau,
        cluster="pair",
        ssc="none",
    )
    assert result.success
    assert result.certificate is None
    (root,) = seen
    start = root.initializer
    assert start.converged
    assert not start.certified
    candidate, history = start.candidate, start.history
    assert candidate.final_work_purpose == "root_initializer"
    final = history.final
    assert final.complete
    assert final.purpose == "root_initializer"
    assert final.point is history.point
    assert final.point.converged
    assert final.point.result.tolerance == candidate.absorbed.profile_tol
    assert final.equations is not None
    assert final.absorbed is None
    assert "absorbed" not in (*history.partials, *history.unreached)
    assert len([c for c in candidate.work.profiles if c.role == "final"]) == 1
    assert not [c for c in candidate.work.absorptions if c.role == "final"]
    # A lighter native record cannot be relabeled as complete result work.
    with pytest.raises(ValueError, match=r"final|history"):
        profiled_history(replace(candidate, final_work_purpose="result"))
    index = candidate.retained
    attempts = list(candidate.attempts)
    attempts[index] = replace(attempts[index], final=replace(final, purpose="result"))
    with pytest.raises(ValueError, match=r"final|history"):
        profiled_history(
            replace(candidate, final_work_purpose="result", attempts=tuple(attempts))
        )


def test_direct_convex_result_keeps_the_terminal_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []
    consume = retained_admission._consume_fit_audit

    def capture(audit, **options):
        seen.append(audit.history)
        return consume(audit, **options)

    monkeypatch.setattr(retained_admission, "_consume_fit_audit", capture)
    data = threeway_data("wz2", countries=6, years=4)
    result = pm.fit(data.formula, data.frame, omega=1, tau=1.5, cluster="pair")
    assert result.success
    assert result.certificate is None
    (history,) = seen
    assert history.candidate.final_work_purpose == "result"
    assert history.final.complete
    assert history.final.purpose == "result"
    assert history.final.absorbed is not None
    assert history.final.absorbed.result.converged


def test_top_level_convex_entries_refuse_an_initializer_record(monkeypatch):
    seen = []
    solve = fe_root.solve_absorbed_root

    def capture(*args, **kwargs):
        candidate = solve(*args, **kwargs)
        seen.append((candidate.initializer, kwargs["scale"]))
        return candidate

    monkeypatch.setattr(fe_root, "solve_absorbed_root", capture)
    data = threeway_data("wz2", countries=6, years=4)
    result = pm.fit(data.formula, data.frame, omega=1, tau=2.1, cluster="pair")
    assert result.success
    assert result.certificate is None
    ((start, scale),) = seen
    candidate, history = start.candidate, start.history
    assert candidate.final_work_purpose == "root_initializer"
    assert history.final.absorbed is None
    controls = certificate_controls(candidate.options)
    # The point itself can pass the numerical certificate. That does not make
    # the lighter initializer history complete work for a reported result.
    certificate = certify_point(
        WholePoint(candidate.sample, candidate.variance, history.point),
        controls,
        absorbed=candidate.absorbed,
        scale=scale,
    )
    assert certificate.accepted
    audit = CandidateAudit(history, controls, certificate)
    assessment = AssessmentHandoff(candidate.absorbed, scale)
    numeric = NumericAssessmentHandoff(
        candidate.sample,
        problem_of(candidate.sample, candidate.variance),
        candidate.absorbed,
        scale,
    )
    entries = (
        lambda: certify_candidate(candidate, scale=scale),
        lambda: assessment.audit(candidate, scale=scale),
        lambda: numeric.audit(candidate, scale=scale),
        lambda: admit_absorbed_graph(audit, keep_influence=True),
    )
    for enter in entries:
        with pytest.raises(ValueError, match="purpose"):
            enter()
