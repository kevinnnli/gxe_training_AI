"""docs/data_report.md: every data script writes its own section here.

A section is REPLACED when the script runs again (not appended twice), so the report always
matches the latest run and running the pipeline twice gives the same file.
"""
from __future__ import annotations

import re
from pathlib import Path

from common.paths import DATA_REPORT

HEADER = ("# Data report\n\n"
          "Written automatically by the step 0-2 scripts. Each section is replaced when its script "
          "runs again. Counts only: no data rows.\n")


def write_section(title: str, body: str, path: Path | None = None) -> None:
    path = Path(path or DATA_REPORT)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text() if path.exists() else HEADER
    start, end = f"<!-- section: {title} -->", f"<!-- end: {title} -->"
    block = f"{start}\n## {title}\n\n{body.rstrip()}\n{end}"
    pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.S)
    if pattern.search(text):
        text = pattern.sub(lambda _: block, text)
    else:
        text = text.rstrip() + "\n\n" + block
    path.write_text(text.rstrip() + "\n")


def md_table(rows: list[dict] | None, columns: list[str] | None = None) -> str:
    """Small markdown table from a list of dicts."""
    if not rows:
        return "_(none)_"
    columns = columns or list(rows[0])
    out = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c, "")) for c in columns) + " |")
    return "\n".join(out)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.4g}" if abs(v) < 1e4 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v).replace("|", "/")
