"""Display the package citation below a pandas result table."""

from __future__ import annotations

import html
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, overload

import pandas as pd
from pandas.io.common import get_handle
from pandas.io.formats.format import save_to_buffer

from powermean.results.citations import BBP_TABLE_NOTE
from powermean.results.table_writers import latex_escape

if TYPE_CHECKING:
    from pandas._typing import StorageOptions, WriteBuffer


type _Output = str | PathLike[str] | WriteBuffer[str]
_HTML_NOTE = f"\n<p><small>{html.escape(BBP_TABLE_NOTE)}</small></p>"
_LATEX_NOTE = (
    rf"\par\smallskip{{\footnotesize {latex_escape(BBP_TABLE_NOTE)}\par}}" + "\n"
)


class _CitedFrame(pd.DataFrame):
    """Keep pandas data and formatting with a citation in rendered tables."""

    @property
    def _constructor(self) -> type[Self]:
        return type(self)

    def __repr__(self) -> str:
        """Display the native console representation and its table note."""
        rendered = super().__repr__()
        if rendered.endswith(BBP_TABLE_NOTE):
            return rendered
        return rendered.rstrip("\n") + f"\n{BBP_TABLE_NOTE}"

    @overload
    def to_string(self, buf: None = None, *args: Any, **kwargs: Any) -> str: ...

    @overload
    def to_string(
        self, buf: str | PathLike[str] | WriteBuffer[str], *args: Any, **kwargs: Any
    ) -> None: ...

    def to_string(
        self,
        buf: str | PathLike[str] | WriteBuffer[str] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> str | None:
        """Write the native pandas text followed by the table note."""
        rendered = super().to_string(buf, *args, **kwargs)
        footer = f"\n{BBP_TABLE_NOTE}"
        if rendered is not None:
            return rendered + footer
        if isinstance(buf, (str, PathLike)):
            encoding = kwargs.get("encoding") or "utf-8"
            with Path(buf).open("a", encoding=encoding, newline="") as file:
                file.write(footer)
        elif buf is not None:
            buf.write(footer)
        return None

    def _repr_html_(self) -> str | None:
        """Keep the notebook table and place the note immediately below it."""
        rendered = super()._repr_html_()
        if rendered is None:
            return None
        return rendered + _HTML_NOTE

    @overload
    def to_html(
        self, buf: None = None, *, encoding: str | None = None, **kwargs: Any
    ) -> str: ...

    @overload
    def to_html(
        self, buf: _Output, *, encoding: str | None = None, **kwargs: Any
    ) -> None: ...

    def to_html(
        self, buf: _Output | None = None, *, encoding: str | None = None, **kwargs: Any
    ) -> str | None:
        """Keep pandas' formatted HTML and place the citation below it."""
        rendered = super().to_html(None, **kwargs)
        return save_to_buffer(rendered + _HTML_NOTE, buf, encoding=encoding)

    @overload
    def to_latex(
        self, buf: None = None, *, encoding: str | None = None, **kwargs: Any
    ) -> str: ...

    @overload
    def to_latex(
        self, buf: _Output, *, encoding: str | None = None, **kwargs: Any
    ) -> None: ...

    def to_latex(
        self, buf: _Output | None = None, *, encoding: str | None = None, **kwargs: Any
    ) -> str | None:
        """Write pandas' LaTeX with the note below the tabular content."""
        rendered = super().to_latex(None, **kwargs)
        closing = "\\end{table}\n"
        if rendered.endswith(closing):
            rendered = rendered.removesuffix(closing) + _LATEX_NOTE + closing
        else:
            rendered += _LATEX_NOTE
        return save_to_buffer(rendered, buf, encoding=encoding)

    @overload
    def to_markdown(
        self, buf: None = None, *, mode: str = "wt",
        storage_options: StorageOptions | None = None, **kwargs: Any
    ) -> str: ...

    @overload
    def to_markdown(
        self, buf: _Output, *, mode: str = "wt",
        storage_options: StorageOptions | None = None, **kwargs: Any
    ) -> None: ...

    def to_markdown(
        self, buf: _Output | None = None, *, mode: str = "wt",
        storage_options: StorageOptions | None = None, **kwargs: Any
    ) -> str | None:
        """Write the formatted Markdown table and a separate citation paragraph."""
        rendered = super().to_markdown(None, **kwargs)
        note = f"\n\n{BBP_TABLE_NOTE}\n"
        if buf is None:
            return rendered + note
        with get_handle(buf, mode, storage_options=storage_options) as handles:
            handles.handle.write(rendered)
            handles.handle.write(note)
        return None


def cite_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach the citation to an outward table without copying its values."""
    if not isinstance(frame, _CitedFrame):
        noted = _CitedFrame(frame, copy=False)
        noted.attrs = frame.attrs
        frame = noted
    frame.attrs["table_note"] = BBP_TABLE_NOTE
    return frame
