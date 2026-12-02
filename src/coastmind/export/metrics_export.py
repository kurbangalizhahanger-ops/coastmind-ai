"""Turn result tables into Markdown for reports and the README."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def df_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.4g}") -> str:
    """Minimal Markdown table writer (no optional 'tabulate' dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(float_fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown_tables(tables: dict[str, pd.DataFrame], path: str | Path, title: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"# {title}", ""]
    for name, df in tables.items():
        parts += [f"## {name}", "", df_to_markdown(df), ""]
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
