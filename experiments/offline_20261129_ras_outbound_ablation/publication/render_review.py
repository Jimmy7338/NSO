"""Render the single-page Chinese review note from its plain Markdown source."""

from pathlib import Path
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def wrap(paragraph, width):
    items = re.findall(r"[A-Za-z0-9_+.@%−-]+|.", paragraph)
    line, occupied, result = "", 0, []
    for token in items:
        slots = sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in token)
        if line and occupied + slots > width and token not in "。，、）】":
            result.append(line.rstrip())
            line, occupied = "", 0
        line += token
        occupied += slots
    return [*result, line.rstrip()]


def main():
    plt.rcParams.update({"font.family": ["DejaVu Sans", "Droid Sans Fallback"], "pdf.fonttype": 42})
    content = (ROOT / "REVIEW_ZH.md").read_text().splitlines()
    page = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    x, y = .085, .946
    for text in content:
        if text.startswith("# "):
            page.text(x, y, text[2:], color="#122237", fontsize=18, weight="bold", va="top")
            y -= .061
        elif text.startswith("## "):
            y -= .012
            page.text(x, y, text[3:], color="#174C61", fontsize=12, weight="bold", va="top")
            y -= .032
        elif text.strip():
            for line in wrap(text.replace("**", "").replace("`", ""), 88):
                page.text(x, y, line, color="#253142", fontsize=10.2, va="top")
                y -= .0198
        else:
            y -= .006
    if y < .06:
        raise ValueError("The review no longer fits a page")
    page.savefig(ROOT / "REVIEW_ZH.pdf", metadata={"Title": "去程评分消融审阅结论", "Subject": "A/B/C 控制仿真"})
    plt.close(page)


if __name__ == "__main__":
    main()
