from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from src.config import REPORTS_DIR


def markdown_to_simple_pdf(source: Path, target: Path) -> None:
    text = source.read_text(encoding="utf-8")
    lines: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line.strip():
            lines.append("")
            continue
        prefix = ""
        content = raw_line
        if raw_line.startswith("#"):
            content = raw_line.lstrip("#").strip().upper()
        elif raw_line.startswith("- "):
            prefix = "- "
            content = raw_line[2:]
        wrapped = textwrap.wrap(content, width=92) or [""]
        lines.append(prefix + wrapped[0])
        lines.extend("  " + line for line in wrapped[1:])

    with PdfPages(target) as pdf:
        per_page = 42
        for start in range(0, len(lines), per_page):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(
                0.08,
                0.95,
                "\n".join(lines[start : start + per_page]),
                va="top",
                ha="left",
                family="monospace",
                fontsize=9,
            )
            plt.axis("off")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def main() -> None:
    markdown_to_simple_pdf(REPORTS_DIR / "artigo.md", REPORTS_DIR / "artigo.pdf")
    markdown_to_simple_pdf(REPORTS_DIR / "slides.md", REPORTS_DIR / "slides.pdf")


if __name__ == "__main__":
    main()
