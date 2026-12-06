"""Helpers that write generated Markdown tables into the reports.

A report mixes two kinds of text: tables produced by code, and analysis written by hand.
Each generated table sits between a BEGIN and an END marker comment (invisible when the
Markdown is rendered). write_section() replaces only the text between the markers, so
re-running a script refreshes every number without touching the hand-written analysis.
"""
import numbers
from pathlib import Path

import pandas as pd


def _format_cell(value, decimals):
    """Whole numbers get thousands separators, decimals are rounded, missing is blank."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, numbers.Integral):
        return f"{value:,}"
    if isinstance(value, numbers.Real):
        return "" if pd.isna(value) else f"{value:,.{decimals}f}"
    return str(value)


def to_markdown(df: pd.DataFrame, decimals: int = 4) -> str:
    """Return a data frame as a Markdown table (the index is not included)."""
    header = "| " + " | ".join(str(col) for col in df.columns) + " |"
    divider = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = [
        "| " + " | ".join(_format_cell(value, decimals) for value in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([header, divider, *rows])


def write_section(path: str, name: str, body: str) -> None:
    """Put body between the markers called name in the report at path.

    If the markers are not in the report yet, the section is added at the end. Markers that
    appear more than once raise an error.
    """
    path = Path(path)
    begin = f"<!-- BEGIN generated:{name} -->"
    end = f"<!-- END generated:{name} -->"
    block = f"{begin}\n{body.strip()}\n{end}"

    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if text.count(begin) > 1 or text.count(end) > 1:
        # Only the first pair would ever be updated; the other would silently go stale.
        raise ValueError(f"{path}: the markers '{name}' appear more than once")
    if begin in text and end in text:
        before, rest = text.split(begin, 1)
        _, after = rest.split(end, 1)
        text = before + block + after
    else:
        text = (text.rstrip() + "\n\n" if text.strip() else "") + block + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
