"""Markdown tables, so the article's numbers come straight from the scripts."""

from __future__ import annotations


# Japanese names for the synthetic sample kinds, as the article's tables print them.
KIND_LABELS = {"good": "良品", "scratch": "傷", "dent": "打痕", "contamination": "異物"}


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def confusion_table(name: str, conf: dict) -> str:
    return markdown_table(
        ["条件", "しきい値", "正検出(NG)", "見逃し", "過検出", "正解率", "再現率"],
        [[
            name,
            f"{conf['threshold']:.1f}",
            str(conf["tp"]),
            str(conf["fn"]),
            str(conf["fp"]),
            f"{conf['accuracy'] * 100:.1f}%",
            f"{conf['recall'] * 100:.1f}%",
        ]],
    )
