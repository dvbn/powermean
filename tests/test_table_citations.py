"""The BBP citation follows the table and leaves the data intact."""

from io import StringIO
from xml.etree import ElementTree

import pandas as pd
import pytest

import powermean as pm
from powermean.results.table_frame import cite_frame

NOTE = "Benatia et al. (2026)."


@pytest.fixture(scope="module")
def fitted(counts):
    """Exercise the ordinary result and its downstream table methods."""
    return pm.ppml("y ~ x1 + x2 + d", counts)


def _check_frame(frame):
    assert isinstance(frame, pd.DataFrame)
    assert frame.attrs["table_note"] == NOTE
    assert str(frame).count(NOTE) == 1
    assert frame.to_string().count(NOTE) == 1
    assert frame._repr_html_().count(NOTE) == 1
    assert frame.to_csv() == pd.DataFrame(frame).to_csv()


def test_explicit_frame_html_export(tmp_path):
    """HTML exports keep the pandas formatting and the unchanged data export."""
    plain = pd.DataFrame({"coef": [0.125, None], "term": ["a < b", "c"]})
    plain.attrs["preferred"] = "observed"
    frame = cite_frame(plain)
    opts = {"index": False, "classes": "result", "na_rep": "missing"}
    expected = plain.to_html(**opts) + f"\n<p><small>{NOTE}</small></p>"
    assert frame.to_html(**opts) == expected
    buffer = StringIO()
    assert frame.to_html(buffer, **opts) is None
    assert buffer.getvalue() == expected
    path = tmp_path / "result.html"
    assert frame.to_html(path, encoding="utf-16", **opts) is None
    assert path.read_text(encoding="utf-16") == expected
    assert frame.to_csv() == plain.to_csv()
    assert frame.attrs == {"preferred": "observed", "table_note": NOTE}
    with pd.option_context("display.notebook_repr_html", False):
        assert frame._repr_html_() is None


def test_explicit_frame_latex_export(tmp_path):
    """The note stays with a floating LaTeX table and keeps its body intact."""
    pytest.importorskip("jinja2")
    plain = pd.DataFrame({"estimate": [0.125], "term": ["a_b"]})
    frame = cite_frame(plain)
    opts = {"index": False, "escape": True, "caption": "Coefficients"}
    rendered = frame.to_latex(**opts)
    footer = rf"\par\smallskip{{\footnotesize {NOTE}\par}}" + "\n"
    assert rendered.count(NOTE) == 1
    assert rendered.endswith(footer + "\\end{table}\n")
    assert rendered.replace(footer, "") == plain.to_latex(**opts)
    buffer = StringIO()
    assert frame.to_latex(buffer, **opts) is None
    assert buffer.getvalue() == rendered
    path = tmp_path / "result.tex"
    assert frame.to_latex(path, encoding="utf-16", **opts) is None
    assert path.read_text(encoding="utf-16") == rendered


def test_explicit_frame_markdown_export(tmp_path):
    """The Markdown note stays outside the data rows, including on append."""
    pytest.importorskip("tabulate")
    plain = pd.DataFrame({"estimate": [0.125], "term": ["x"]})
    frame = cite_frame(plain)
    opts = {"index": False, "tablefmt": "github"}
    expected = plain.to_markdown(**opts) + f"\n\n{NOTE}\n"
    assert frame.to_markdown(**opts) == expected
    buffer = StringIO()
    assert frame.to_markdown(buffer, **opts) is None
    assert buffer.getvalue() == expected
    path = tmp_path / "result.md"
    path.write_text("Heading\n\n", encoding="utf-8")
    assert frame.to_markdown(path, mode="at", **opts) is None
    assert path.read_text(encoding="utf-8") == "Heading\n\n" + expected


def test_reporting_frames(fitted, tmp_path):
    """Intervals, effects, covariance, influence and restrictions carry the note."""
    for frame in (
        fitted.tidy(),
        fitted.confint(),
        fitted.vcov(),
        fitted.influence(),
        fitted.effects(),
        fitted.contrast(
            {"x1": 0.0, "x2": 0.0, "d": 0.0},
            {"x1": 0.0, "x2": 0.0, "d": 1.0},
        ).to_frame(),
        fitted.lincom("x1 + x2").to_frame(),
        fitted.nlcom("exp(d) - 1").to_frame(),
        fitted.test("x1 = 0").to_frame(),
    ):
        _check_frame(frame)
    assert fitted.summary().count(NOTE) == 1
    frame = fitted.tidy()[["term", "estimate"]]
    _check_frame(frame)
    expected = pd.DataFrame(frame).to_string(index=False) + "\n" + NOTE
    assert frame.to_string(index=False) == expected
    output = StringIO()
    frame.to_string(output, index=False)
    assert output.getvalue() == expected
    path = tmp_path / "table.txt"
    frame.to_string(path, index=False, encoding="utf-16")
    assert path.read_text(encoding="utf-16") == expected


def test_table_exports(counts, fitted):
    """Every package table writer carries one citation below its data."""
    tables = (
        pm.summary_statistics(counts, ["y", "x1"]),
        pm.balance_table(counts, "d", ["x1", "x2"]),
        pm.balance_regression(counts, "d", ["x1", "x2"]),
        pm.outcome_table(counts, "y", "d"),
        pm.etable(fitted, notes=("An existing note.", NOTE)),
    )
    for table in tables:
        assert table.notes.count(NOTE) == 1
        for rendered in (
            str(table),
            table.to_text(),
            table.to_markdown(),
            table.to_latex(),
            table.to_latex(floating=False, booktabs=False),
            table.to_html(),
            table._repr_html_(),
        ):
            assert rendered.count(NOTE) == 1
        root = ElementTree.fromstring(table.to_html())
        assert root.find("./tfoot/tr/td/small").text == NOTE
        _check_frame(table.to_frame())
        _check_frame(table.to_frame(formatted=True))
    for rendered in (tables[-1].to_text(), tables[-1].to_html()):
        assert "An existing note." in rendered


@pytest.mark.parametrize(
    ("blocks", "cancel", "correction"),
    [
        ("firm + group", None, False),
        ("firm + group", "firm", False),
        ("firm", "firm", "short_group"),
    ],
)
def test_fixed_effect_tables(positive, blocks, cancel, correction):
    """A summary has one citation, including a fit with corrected coefficients."""
    fit = pm.gpml(
        f"y ~ 0 + x1 | {blocks}", positive,
        cancel=cancel, bias_correction=correction,
    )
    assert fit.summary().count(NOTE) == 1
    for frame in (fit.tidy(), fit.confint(), fit.vcov(), fit.influence()):
        _check_frame(frame)
