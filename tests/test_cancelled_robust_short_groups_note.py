"""Robust or HC0 on a cancelled fit with short groups is noted (rulings R30, R31).

The note is ``coverage.robust_short_groups``: the observation-level form ignores the
dependence that centering creates within a cancelled group and understates the
variance when the typical group (row-weighted median size) has fewer than
``SHORT_GROUP_ROWS`` rows.  One note per call; none on the default, on an explicit
cluster, on HC1 to HC5, on long groups, on joint fits, or on a fit that is refused.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

import powermean as pm
from powermean.inference.cancelled_hc import SHORT_GROUP_ROWS

FORMULA = "y ~ x1 + x2 | unit + t"
IDENTIFIER = "coverage.robust_short_groups"


def _frame(sizes: list[int], seed: int = 41) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    counts = np.asarray(sizes)
    unit = np.repeat(np.arange(counts.size), counts)
    time = np.concatenate([np.arange(size) for size in counts])
    effect = rng.normal(0.0, 0.4, counts.size)
    x1 = rng.normal(size=unit.size) + 0.5 * effect[unit]
    x2 = rng.normal(size=unit.size)
    y = np.exp(0.2 * x1 - 0.1 * x2 + effect[unit]) * rng.gamma(2.0, 0.5, unit.size)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "unit": unit, "t": time})


def _notes(action: Callable[[], Any]) -> list[pm.CoverageWarning]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        action()
    return [
        item.message
        for item in caught
        if isinstance(item.message, pm.CoverageWarning)
        and item.message.identifier == IDENTIFIER
    ]


SHORT = _frame([4] * 150)
LONG = _frame([SHORT_GROUP_ROWS + 5] * 30)


def _fit(frame: pd.DataFrame, **kwargs: Any) -> Any:
    return pm.fit(FORMULA, frame, omega=1, tau=1.5, **kwargs)


def test_fit_time_robust_on_short_groups_is_noted_once() -> None:
    notes = _notes(lambda: _fit(SHORT, cancel="unit", vcov="robust"))
    assert len(notes) == 1
    assert dict(notes[0].fields) == {"method": "robust", "block": "unit", "size": 4}
    text = str(notes[0])
    assert "one half at two rows per group" in text
    assert "the default" in text


def test_fit_time_hc0_is_noted_and_hc1_is_not() -> None:
    hc0 = _notes(lambda: _fit(SHORT, cancel="unit", vcov="HC0"))
    assert [note.fields["method"] for note in hc0] == ["HC0"]
    assert _notes(lambda: _fit(SHORT, cancel="unit", vcov="HC1")) == []


@pytest.mark.parametrize("spec", ["robust", "HC0"])
def test_post_fit_requests_are_noted_once_per_call(spec: str) -> None:
    fit = _fit(SHORT, cancel="unit")
    assert len(_notes(lambda: fit.vcov(spec))) == 1
    view: list[Any] = []
    assert len(_notes(lambda: view.append(fit.with_vcov(spec)))) == 1
    # Reading the view's covariance is not another request.
    assert _notes(lambda: (view[0].vcov(), view[0].se(), view[0].tidy())) == []


def test_default_cluster_joint_and_long_groups_are_silent() -> None:
    assert _notes(lambda: _fit(SHORT, cancel="unit")) == []
    fit = _fit(SHORT, cancel="unit")
    assert _notes(lambda: fit.vcov({"cluster": "unit"})) == []
    assert _notes(fit.vcov) == []
    assert _notes(lambda: _fit(SHORT, cancel="unit", vcov={"cluster": "unit"})) == []
    assert _notes(lambda: _fit(SHORT, vcov="robust")) == []
    joint = _fit(SHORT)
    assert _notes(lambda: joint.vcov("robust")) == []
    assert _notes(lambda: _fit(LONG, cancel="unit", vcov="robust")) == []


def test_unbalanced_panel_uses_the_row_weighted_median() -> None:
    # Most rows in groups of 3, a few long groups: noted.
    mostly_short = _frame([3] * 200 + [60] * 4)
    notes = _notes(lambda: _fit(mostly_short, cancel="unit", vcov="robust"))
    assert [note.fields["size"] for note in notes] == [3]
    # Most groups short but most rows in long groups: not noted.
    mostly_long = _frame([3] * 40 + [60] * 12)
    assert _notes(lambda: _fit(mostly_long, cancel="unit", vcov="robust")) == []


def test_summary_notes_the_cluster_default() -> None:
    fit = _fit(SHORT, cancel="unit")
    assert "Std. errors: Clustered (unit, 150 clusters)" in fit.summary()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        robust = fit.with_vcov("robust")
    assert "Std. errors: Robust" in robust.summary()


@pytest.mark.parametrize("spec", ["robust", "HC0"])
def test_a_refused_fit_raises_its_refusal_without_the_note(spec: str) -> None:
    """A fit that withholds inference issues no note about a covariance."""
    refused = {"max_iter": 1}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(pm.ConvergenceError):
            _fit(SHORT, cancel="unit", vcov=spec, solver_options=refused)
    assert [
        item
        for item in caught
        if isinstance(item.message, pm.CoverageWarning)
        and item.message.identifier == IDENTIFIER
    ] == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings("error", category=pm.CoverageWarning)
        with pytest.raises(pm.ConvergenceError):
            _fit(SHORT, cancel="unit", vcov=spec, solver_options=refused)
    returned = _notes(
        lambda: _fit(
            SHORT, cancel="unit", vcov=spec, solver_options=refused, on_failure="return"
        )
    )
    assert returned == []


@pytest.mark.parametrize("spec", ["HC1", "HC2", "HC3", "HC4", "HC4m", "HC5"])
def test_the_other_hc_methods_are_not_noted(spec: str) -> None:
    """Ruling R31: the note is for robust and HC0, the same row-level quantity."""
    assert _notes(lambda: _fit(SHORT, cancel="unit", vcov=spec)) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _fit(SHORT, cancel="unit")
    assert _notes(lambda: result.vcov(spec)) == []


@pytest.mark.parametrize("spec", ["robust", "HC0"])
def test_the_fit_time_note_points_to_the_caller(spec: str) -> None:
    def call() -> Any:
        return pm.fit(FORMULA, SHORT, omega=1, tau=1.5, cancel="unit", vcov=spec)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    found = [
        (item.filename, item.lineno)
        for item in caught
        if isinstance(item.message, pm.CoverageWarning)
        and item.message.identifier == IDENTIFIER
    ]
    assert found == [(__file__, call.__code__.co_firstlineno + 1)]


def test_singletons_do_not_count_as_groups_of_one_row() -> None:
    """The typical size is that of the rows the robust covariance uses.

    Reviewers' reproducer on #72: singleton groups, which the covariance drops,
    beside groups of 40 rows gave a typical size of one row and a note.
    """
    long_groups = _frame([1] * 1300 + [SHORT_GROUP_ROWS + 10] * 30)
    assert _notes(lambda: _fit(long_groups, cancel="unit", vcov="robust")) == []
    short_groups = _frame([1] * 700 + [4] * 150)
    notes = _notes(lambda: _fit(short_groups, cancel="unit", vcov="robust"))
    assert [note.fields["size"] for note in notes] == [4]


def test_a_saturated_fit_has_no_short_group_note_at_fit_time_or_later() -> None:
    """Two groups of two rows and two slopes: no covariance, so nothing to note."""
    saturated = _frame([2, 2])

    def fit(**kwargs: Any) -> Any:
        return pm.fit(
            "y ~ x1 + x2 | unit", saturated, omega=1, tau=1.5, cancel="unit", **kwargs
        )

    assert _notes(lambda: fit(vcov="robust")) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit()
        assert np.isnan(np.asarray(result.vcov("robust"))).all()
    assert _notes(lambda: result.vcov("robust")) == []
