"""Exterior automatic starts reuse the admitted numeric convex backend."""

import warnings
from unittest.mock import patch

import numpy as np
import pytest

import powermean as pm
from powermean.interface import fe_dispatch
from powermean.solve import absorbed_root, newton_profiled
from powermean.solve.reduced_nonlinear import ConditionalPoint
from powermean.testing import threeway_data


@pytest.mark.parametrize("tau", [0.85, 2.1])
@pytest.mark.parametrize("organization", ["profiled", "index"])
def test_automatic_initializer_uses_the_requested_owned_backend(
    tau: float,
    organization: str,
) -> None:
    data = threeway_data("wz2", countries=5, years=4)
    controls = {"absorbed_options": {"absorbed": organization}}
    with warnings.catch_warnings(record=True) as own_warnings:
        warnings.simplefilter("always")
        with patch.object(
            newton_profiled, "_solve_numeric", wraps=newton_profiled._solve_numeric
        ) as solve:
            result = pm.fit(
                data.formula,
                data.frame,
                omega=1,
                tau=tau,
                cluster="pair",
                ssc="none",
                bread="expected",
                solver_options=controls,
            )
        if organization == "profiled":
            assert solve.call_count == 1
            problem = solve.call_args.args[1]
            # Workspace ownership ends before the result leaves the fit.
            assert "_reduced_execution" not in vars(problem)
            assert "_reduced_nonlinear" not in vars(problem)
        else:
            assert solve.call_count == 0
    with warnings.catch_warnings(record=True) as old_warnings:
        warnings.simplefilter("always")
        with patch.object(fe_dispatch, "_OWNED_ROOT_AUDIT", None):
            reference = pm.fit(
                data.formula,
                data.frame,
                omega=1,
                tau=tau,
                cluster="pair",
                ssc="none",
                bread="expected",
                solver_options=controls,
            )
    assert result.success
    assert result.certificate is None
    assert reference.success
    assert reference.certificate is None
    assert [str(w.message) for w in own_warnings] == [
        str(w.message) for w in old_warnings
    ]
    np.testing.assert_array_equal(result.sample.positions, reference.sample.positions)
    for actual, expected in (
        (result.coef(), reference.coef()),
        (result.vcov(), reference.vcov()),
        (result.se(), reference.se()),
    ):
        assert (
            np.max(
                np.abs(np.asarray(actual) - np.asarray(expected))
                / (1 + np.abs(expected))
            )
            < 1e-7
        )
    assert (
        np.max(
            np.abs(np.asarray(result.predict()) - np.asarray(reference.predict()))
            / (1 + np.abs(reference.predict()))
        )
        < 1e-5
    )


@pytest.mark.parametrize(
    ("limit", "cap", "status"),
    [("max_iter", 3, "iteration_limit"), ("max_evaluations", 7, "evaluation_limit")],
)
def test_stopped_conditional_initializer_preserves_budget_failure(
    limit: str, cap: int, status: str
) -> None:
    data = threeway_data("wz2", countries=6, years=4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with patch.object(
            absorbed_root, "_convex_effects", wraps=absorbed_root._convex_effects
        ) as effects:
            result = pm.fit(
                "y ~ x | pair",
                data.frame,
                omega=1.0,
                tau=2.1,
                on_failure="return",
                solver_options={limit: cap},
            )
    effects.assert_called_once()
    history = effects.call_args.args[0]
    assert isinstance(history.point, ConditionalPoint)
    assert history.native == status
    assert result.provenance.status == status
    assert not caught
