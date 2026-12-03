"""A retained retry assessment needs only the independent handoff replay."""

import pytest

import powermean as pm
from powermean.systems.joint import JointSystem


@pytest.mark.parametrize("retry", [0, 1])
def test_ordinary_ppml_certifies_and_replays_retained_point(counts, monkeypatch, retry):
    evaluated = []
    evaluate = JointSystem.evaluate

    def record(system, gamma):
        evaluated.append((system, gamma.tobytes()))
        return evaluate(system, gamma)

    monkeypatch.setattr(JointSystem, "evaluate", record)
    fitted = pm.ppml(
        "y ~ x1 + x2 + d", counts, certification="full", solver_options={"retry": retry}, ssc="none"
    )

    assert fitted.provenance.certified
    retained = fitted.certificate.gamma.tobytes()
    assert [coefficients for _, coefficients in evaluated] == [retained, retained]
    assert evaluated[0][0] is not evaluated[1][0]
    assert fitted.provenance.trace["assessments"] == retry
