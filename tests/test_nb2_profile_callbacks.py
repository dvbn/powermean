"""The NB2 curvature offer respects the original score and curvature callbacks."""

from dataclasses import replace

import numpy as np
import pytest

from powermean.fe import profile_arithmetic, profile_nb2
from powermean.fe.groups import encode_blocks
from powermean.model.variance import NB2Variance


@pytest.mark.parametrize(("kind", "expected_calls"), [("rows", 5), ("curvature", 1)])
def test_nb2_curvature_offer_respects_replaced_callbacks(
    monkeypatch: pytest.MonkeyPatch, kind: str, expected_calls: int
) -> None:
    # The existing 36-row replay seeds a matching slot before replacing a producer.
    rng = np.random.default_rng(61249)
    codes = np.tile(np.arange(6), 6)
    z = rng.uniform(0.2, 2.0, 36)
    q = rng.normal(0, 0.2, 36)
    weights = rng.uniform(0.3, 1.4, 36)
    grouping = encode_blocks([codes])
    original_rows = profile_arithmetic.evaluate_rows
    original_curvature = profile_nb2.level_curvatures
    calls = []

    def replacement_rows(*args, **kwargs):
        calls.append("rows")
        found = original_rows(*args, **kwargs)
        return replace(found, observed_curvature=2.0 * found.observed_curvature)

    def legacy_curvature(problem, index, block):
        calls.append("curvature")
        return original_curvature(problem, index, block)

    def visit(*, offer):
        problem = profile_nb2.prepare_profile_nb2(
            grouping, z, q, weights, variance=NB2Variance(0.5)
        )
        coefficients = (np.zeros(6),)
        index = profile_arithmetic.reconstruct_index(problem, coefficients)
        profile_arithmetic._cached_rows(problem, index)
        assert profile_arithmetic._same_q(problem._last_eval[0][0], index)
        scalar = profile_nb2._ScalarCounters()
        calls.clear()
        with monkeypatch.context() as patched:
            if not offer:
                patched.setattr(profile_nb2, "_recent_curvature", lambda *_: None)
            if kind == "rows":
                patched.setattr(profile_arithmetic, "evaluate_rows", replacement_rows)
            else:
                patched.setattr(profile_nb2, "level_curvatures", legacy_curvature)
            after, fitted, _ = profile_nb2._visit(
                problem, coefficients, index, 0, stored=None, tolerance=2e-11, scalar=scalar
            )
        assert calls == [kind] * expected_calls
        return after[0].tobytes(), fitted.tobytes(), scalar.work()

    assert visit(offer=True) == visit(offer=False)
