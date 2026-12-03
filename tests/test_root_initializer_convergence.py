"""R41: the same-sample root start converges; certification belongs to the result."""

from dataclasses import replace

import numpy as np
import pytest

import powermean as pm
from powermean.fe.reductions import immutable_array
from powermean.interface import fe_root, retained_admission
from powermean.results import absorbed_binding
from powermean.results.absorbed_assessment_handoff import AssessmentHandoff
from powermean.results.numeric_assessment import NumericAssessmentHandoff
from powermean.solve import newton_absorbed
from powermean.solve.absorbed_certificate_history import root_history
from powermean.testing import threeway_data


@pytest.mark.filterwarnings("ignore:The joint fit:powermean.errors.CoverageWarning")
@pytest.mark.parametrize("tau", [0.85, 2.1])
@pytest.mark.parametrize("organization", ["profiled", "index"])
@pytest.mark.parametrize("gradient_tol", [1e-10, 1e-4, 1e-12])
def test_initializer_has_convergence_history_and_no_certificate(
    tau: float, organization: str, gradient_tol: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a root initializer must not certify")

    for assessor in (AssessmentHandoff, NumericAssessmentHandoff):
        monkeypatch.setattr(assessor, "__call__", forbidden)
        monkeypatch.setattr(assessor, "audit", forbidden)
    seen = []
    original = fe_root.solve_absorbed_root

    def capture(*args, **kwargs):
        candidate = original(*args, **kwargs)
        seen.append(candidate)
        return candidate

    monkeypatch.setattr(fe_root, "solve_absorbed_root", capture)
    data = threeway_data("wz2", countries=5, years=4)
    fit = pm.fit(
        data.formula,
        data.frame,
        omega=1,
        tau=tau,
        cluster="pair",
        ssc="none",
        on_failure="return",
        solver_options={
            "absorbed_options": {"absorbed": organization},
            "gradient_tol": gradient_tol,
        },
    )
    if gradient_tol == 1e-4:
        assert not fit.success and fit.provenance.status == "equation_check_failed"
        failed, = [x for x in fit.provenance.convergence["equations"] if x["name"] == "all original fixed-effect levels"]
        assert failed["residual"] > failed["bound"]
    else:
        assert fit.success, fit.provenance.status
        assert fit.provenance.status == "converged"
    assert fit.certificate is None
    (candidate,) = seen
    start = candidate.initializer
    assert start.converged
    assert not start.certified
    assert start.status == "converged"
    assert start.history is not None
    assert start.candidate is not None
    assert start.history.candidate is start.candidate
    assert start.history.sample is candidate.sample
    assert candidate.options.gradient_tol == gradient_tol
    assert start.candidate.options == replace(
        candidate.options, retry=0, gradient_tol=min(1e-10, gradient_tol)
    )
    assert start.candidate.assessments == 0
    assert start.candidate.initial_assessment is None
    # The native history must remain bound to the actual subsolve controls.
    damaged = replace(
        start.candidate,
        options=replace(
            start.candidate.options, max_iter=start.candidate.options.max_iter + 1
        ),
    )
    initializer = replace(
        start, candidate=damaged, history=replace(start.history, candidate=damaged)
    )
    with pytest.raises(ValueError, match="history"):
        root_history(replace(candidate, initializer=initializer))


@pytest.mark.parametrize(
    "damage", [None, "eta", "effects", "normalization", "residual"]
)
def test_foreign_index_initializer_binds_its_recovered_effects(
    damage: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    recover = newton_absorbed.recover
    consume = retained_admission._consume_fit_audit
    admitted = []

    def recovery(*args, **kwargs):
        found = recover(*args, **kwargs)
        assert found.complete
        if damage == "eta":
            return replace(found, eta=found.eta + 1.0)
        if damage == "effects":
            return replace(
                found, effects=tuple(immutable_array(a + 1.0) for a in found.effects)
            )
        if damage == "normalization":
            return replace(
                found,
                normalization=replace(
                    found.normalization,
                    effects=tuple(
                        immutable_array(a + 1.0) for a in found.normalization.effects
                    ),
                ),
            )
        if damage == "residual":
            return replace(
                found,
                absorption=replace(
                    found.absorption,
                    residual=immutable_array(found.absorption.residual + 1.0),
                ),
            )
        return found

    def foreign(audit, **options):
        start = audit.history.candidate.initializer
        assert start.converged
        assert start.history.point.recovered is not None
        admitted.append(audit)
        absorbed_binding.admit_absorbed_graph(
            audit, keep_influence=options["keep_influence"]
        )
        return consume(audit, **options)

    monkeypatch.setattr(newton_absorbed, "recover", recovery)
    monkeypatch.setattr(retained_admission, "_consume_fit_audit", foreign)
    data = threeway_data("wz2", countries=6, years=4)

    def fit():
        return pm.fit(
            data.formula,
            data.frame,
            omega=1,
            tau=2.1,
            cluster="pair",
            ssc="none",
            solver_options={"absorbed_options": {"absorbed": "index"}},
        )

    if damage is None:
        result = fit()
        assert result.success, result.provenance.status
        assert result.provenance.status == "converged"
        assert result.certificate is None
        assert np.isfinite(result.coef()).all()
    else:
        with pytest.raises(ValueError, match=absorbed_binding.UNBOUND):
            fit()
    assert len(admitted) == 1
