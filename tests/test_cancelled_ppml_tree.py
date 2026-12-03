"""A grounded mixed PPML proof and its original certificate checks."""

from fractions import Fraction

import numpy as np
import pytest
from test_mixed_absorbed import _panel

from powermean.api import fit
from powermean.fe.cancel import CancelStructure, cancel_structure, segment_sum
from powermean.interface.fe_cancelled_result import CancelledResultBackend
from powermean.model.variance import FloatArray
from powermean.solve import cancelled_gamma_certificate, cancelled_signed_certificate
from powermean.solve.cancelled_gamma import GammaInverse
from powermean.solve.cancelled_ppml_tree import retained_lower
from powermean.systems.identified import IdentifiedState


def _exact_hessian(
    layout: CancelStructure,
    curvature: FloatArray,
    shares: FloatArray,
) -> list[list[Fraction]]:
    groups = layout.sorted_codes.tolist()
    codes = layout.retained_sorted_codes[0].tolist()
    levels = range(1, layout.block_sizes[0])
    rows = [[Fraction(int(level == code)) for level in levels] for code in codes]
    matrix = [[Fraction() for _ in levels] for _ in levels]
    k = [Fraction(float(v)) for v in curvature]
    pi = [Fraction(float(v)) for v in shares]
    for g in range(layout.n_groups):
        where = [i for i, group in enumerate(groups) if group == g]
        columns = range(len(levels))
        means = [
            sum((rows[i][j] for i in where), Fraction()) / len(where) for j in columns
        ]
        for i in where:
            rows[i] = [x - y for x, y in zip(rows[i], means, strict=True)]
        moments = [sum((k[i] * rows[i][a] for i in where), Fraction()) for a in columns]
        group_shares = [
            sum((pi[i] * rows[i][a] for i in where), Fraction()) for a in columns
        ]
        for a in columns:
            for b in columns:
                gram = sum((k[i] * rows[i][a] * rows[i][b] for i in where), Fraction())
                outer = group_shares[a] * moments[b] + group_shares[b] * moments[a]
                matrix[a][b] += gram - outer / 2
    return matrix


@pytest.mark.parametrize("exponents", [(0, 0), (-10, 7), (-19, 2)])
def test_grounded_bound_is_below_the_exact_symmetric_curvature(
    exponents: tuple[int, int],
) -> None:
    g = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
    retained = [0, 0, 1, 2, 1, 2, 3, 0, 2, 3]
    layout = cancel_structure(g, [retained])
    lo, hi = exponents
    curvature = np.exp2([lo, hi, 0, 1, hi, lo, 3, 0, lo, hi])
    shares = curvature / segment_sum(layout, curvature)[layout.sorted_codes]
    shares[0] = np.nextafter(shares[0], np.inf)

    bound = retained_lower(layout, curvature, shares, np.arange(1, 4), 0)
    assert bound > 0.0
    matrix = _exact_hessian(layout, curvature, shares)
    floor = Fraction(bound)
    for i, row in enumerate(matrix):
        row[i] -= floor
    # Exact LDL pivots check positive definiteness even when the rounded
    # eigenvalue is close to the tested lower endpoint.
    for j in range(len(matrix)):
        pivot = matrix[j][j]
        assert pivot > 0
        for i in range(j + 1, len(matrix)):
            for k in range(j + 1, len(matrix)):
                matrix[i][k] -= matrix[i][j] * matrix[j][k] / pivot


def test_grounded_bound_declines_a_missing_component_reference() -> None:
    layout = cancel_structure([0, 0, 1, 1], [[0, 1, 2, 3]])
    assert (
        retained_lower(layout, np.ones(4), np.full(4, 0.5), np.arange(1, 4), 0) == 0.0
    )


def test_mixed_ppml_uses_one_weighted_inverse_for_proof_and_checked_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    panel = _panel(11)
    formula = "y ~ x1 + x2 | unit + firm"
    baseline = cancelled_signed_certificate.positive_ppml_bound
    used_proof: list[GammaInverse] = []
    used_check: list[GammaInverse] = []
    original = cancelled_gamma_certificate.checked_certificate_actions

    def proof(
        state: IdentifiedState,
        sweeps: int,
    ) -> tuple[float, GammaInverse | None]:
        bound, inverse = baseline(state, sweeps)
        if inverse is not None:
            used_proof.append(inverse)
        return bound, inverse

    def checked(
        state: IdentifiedState,
        inverse: GammaInverse,
        lower: float,
        *,
        nonuniform: bool,
        symmetric_trial: bool = False,
    ) -> cancelled_gamma_certificate.OperatorCertificateFactor | None:
        used_check.append(inverse)
        return original(
            state,
            inverse,
            lower,
            nonuniform=nonuniform,
            symmetric_trial=symmetric_trial,
        )

    monkeypatch.setattr(cancelled_gamma_certificate, "_condition_lower", lambda *_: 0.0)
    monkeypatch.setattr(cancelled_signed_certificate, "positive_ppml_bound", proof)
    monkeypatch.setattr(
        cancelled_gamma_certificate, "checked_certificate_actions", checked
    )
    offered = fit(formula, panel, certification="full", cancel="unit", tau=1.0)
    assert offered.provenance.certified
    assert len(used_proof) == 1
    assert used_check == used_proof
    assert isinstance(offered._fe, CancelledResultBackend)
    offered_certificate = offered._fe.envelope.certificate
    assert offered_certificate is not None
    offered_measures = offered_certificate.measures
    assert offered_measures.conditioning_method == "operator_lower_bound"

    monkeypatch.setattr(
        cancelled_signed_certificate, "positive_ppml_bound", lambda *_: (0.0, None)
    )
    factored = fit(formula, panel, certification="full", cancel="unit", tau=1.0)
    assert isinstance(factored._fe, CancelledResultBackend)
    factored_certificate = factored._fe.envelope.certificate
    assert factored_certificate is not None
    factored_measures = factored_certificate.measures
    assert factored_measures.conditioning_method == "factor_estimate"
    assert offered.provenance.status == factored.provenance.status
    np.testing.assert_allclose(
        offered.coef().to_numpy(dtype=np.float64),
        factored.coef().to_numpy(dtype=np.float64),
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        offered.vcov().to_numpy(dtype=np.float64),
        factored.vcov().to_numpy(dtype=np.float64),
        rtol=1e-8,
    )
    np.testing.assert_array_equal(offered.sample.positions, factored.sample.positions)
