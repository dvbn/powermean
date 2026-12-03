"""A cancelled block of few, large groups is noted (issue #52), and computed as before.

Owner's ruling of 27 November 2026: "warn and don't make it fast, it's not designed
for that".  The note is ``coverage.few_cancelled_groups``: fewer than 30 groups and
more than 100 rows per group on average on the fitted sample.  It is issued for a
certified cancelled fit: not when the joint fit answers the request, not before a
refusal or an invalid request.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.interface.fe_dispatch import FEW_GROUPS, FEW_GROUPS_SIZE


def _panel(units: int, periods: int, seed: int = 31) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    unit = np.repeat(np.arange(units), periods)
    time = np.tile(np.arange(periods), units)
    effect = rng.normal(0.0, 0.4, units)
    x1 = rng.normal(size=unit.size) + 0.5 * effect[unit]
    x2 = rng.normal(size=unit.size)
    y = np.exp(0.2 * x1 - 0.1 * x2 + effect[unit] + 0.05 * time)
    y = y * rng.gamma(2.0, 0.5, unit.size)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit, "t": time})


def _notes(caught: list[warnings.WarningMessage]) -> list[pm.CoverageWarning]:
    return [
        item.message
        for item in caught
        if isinstance(item.message, pm.CoverageWarning)
        and item.message.identifier == "coverage.few_cancelled_groups"
    ]


def _fit(
    frame: pd.DataFrame, formula: str, cancel: str
) -> tuple[Any, list[pm.CoverageWarning]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = pm.fit(formula, frame, omega=1, tau=1.5, cancel=cancel)
    return fit, _notes(caught)


def test_cancelling_the_time_block_of_a_short_panel_is_noted() -> None:
    frame = _panel(300, 4)
    formula = "y ~ x1 + x2 | unit + t"
    fit, notes = _fit(frame, formula, cancel="t")
    assert len(notes) == 1
    note = notes[0]
    assert dict(note.fields) == {
        "block": "t",
        "groups": 4,
        "size": "300",
        "alternative": "cancelling 'unit' instead",
    }
    assert "many small groups" in str(note)
    # The computation is unchanged: the same call with the note filtered.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=pm.CoverageWarning)
        again = pm.fit(formula, frame, omega=1, tau=1.5, cancel="t")
    np.testing.assert_array_equal(
        fit.coef().to_numpy(),
        again.coef().to_numpy(),
    )
    np.testing.assert_array_equal(
        np.asarray(fit.vcov()),
        np.asarray(again.vcov()),
    )
    # The short-group block is the design the method is for: no note.
    _, short = _fit(frame, formula, cancel="unit")
    assert short == []


def test_one_way_note_suggests_the_joint_fit() -> None:
    frame = _panel(150, 4)
    _, notes = _fit(frame, "y ~ x1 + x2 | t", cancel="t")
    assert len(notes) == 1
    assert notes[0].fields["alternative"] == (
        "estimating this block jointly (omit cancel)"
    )


@pytest.mark.parametrize(
    ("groups", "size", "noted"),
    [
        (FEW_GROUPS - 1, FEW_GROUPS_SIZE + 1, True),
        (FEW_GROUPS, FEW_GROUPS_SIZE + 1, False),
        (FEW_GROUPS - 1, FEW_GROUPS_SIZE, False),
        (4, 20, False),
    ],
)
def test_note_threshold(groups: int, size: int, noted: bool) -> None:
    frame = _panel(size, groups, seed=37)
    _, notes = _fit(frame, "y ~ x1 + x2 | unit + t", cancel="t")
    assert len(notes) == int(noted)


def _caught(action: Any) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        action()
    return [
        item
        for item in caught
        if isinstance(item.message, pm.CoverageWarning)
        and item.message.identifier == "coverage.few_cancelled_groups"
    ]


def test_the_note_points_to_the_caller() -> None:
    frame = _panel(150, 4)

    def call() -> Any:
        return pm.fit("y ~ x1 + x2 | unit + t", frame, omega=1, tau=1.5, cancel="t")

    found = [(item.filename, item.lineno) for item in _caught(call)]
    assert found == [(__file__, call.__code__.co_firstlineno + 1)]


def test_a_request_answered_by_the_joint_fit_is_not_noted() -> None:
    """Reviewer's reproducer on #72: no slope is left, so the joint route answers.

    ``x_t`` is constant within ``t``; the result is the joint fit's, which omits the
    regressor by name, and nothing is cancelled.  The same panel with a regressor
    that varies is a cancelled fit and is noted.
    """
    frame = _panel(150, 4)
    frame["x_t"] = frame["t"].astype(float)

    def fallback() -> Any:
        return pm.fit("y ~ x_t | unit + t", frame, omega=1, tau=1.5, cancel="t")

    assert _caught(fallback) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        joint = fallback()
    assert joint.provenance.status == "converged"
    assert len(joint.coef()) == 0
    _, noted = _fit(frame, "y ~ x1 + x2 | unit + t", cancel="t")
    assert len(noted) == 1


def test_a_refused_fit_raises_its_refusal_without_the_note() -> None:
    frame = _panel(150, 4)
    refused = {"max_iter": 1}

    def fit(**kwargs: Any) -> Any:
        return pm.fit(
            "y ~ x1 + x2 | unit + t",
            frame,
            omega=1,
            tau=1.5,
            cancel="t",
            solver_options=refused,
            **kwargs,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", category=pm.CoverageWarning)
        with pytest.raises(pm.ConvergenceError):
            fit()
    assert _caught(lambda: fit(on_failure="return")) == []


def test_an_invalid_request_raises_its_error_without_the_note() -> None:
    """With the note promoted to an error, the caller still gets the request's error.

    A cluster variable with one cluster is refused after the sample is formed.
    """
    frame = _panel(150, 4)
    frame["one_cluster"] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", category=pm.CoverageWarning)
        with pytest.raises(pm.SpecificationError):
            pm.fit(
                "y ~ x1 + x2 | unit + t",
                frame,
                omega=1,
                tau=1.5,
                cancel="t",
                vcov={"cluster": "one_cluster"},
            )
