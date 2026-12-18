"""Compact Docling markdown tables (see module notes in the repo)."""
from __future__ import annotations

import re

_SEP = re.compile(r"^:?-{2,}:?$")
_PRE = {"$", "€", "£"}
_POST = {")", "%", ")%", "%)"}


def _cells(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    s = s[:-1] if s.endswith("|") else s
    return [c.strip() for c in s.split("|")]


def _dedupe_text_run(row: list[str]) -> list[str]:
    """Drop a text cell equal to the previous non-empty cell in the row (a colspan copy).
    Numbers are never touched: two equal adjacent figures can be genuine (a flat dividend)."""
    out, last = [], None
    for c in row:
        if c and c == last and re.search(r"[A-Za-z]{3}", c):
            continue
        out.append(c)
        if c:
            last = c
    return out

def compact_table(lines: list[str]) -> list[str]:
    rows = [_cells(l) for l in lines]
    rows = [r for r in rows if not all(_SEP.match(c) or c == "" for c in r)]
    rows = [r for r in rows if any(c for c in r)]
    if len(rows) < 2:
        return [" | ".join(c for c in r if c) for r in rows]
    w = max(len(r) for r in rows)
    rows = [r + [""] * (w - len(r)) for r in rows]

    keep = [0]
    for j in range(1, w):
        if not all(r[j] == r[keep[-1]] for r in rows):
            keep.append(j)
    rows = [[r[j] for j in keep] for r in rows]

    for r in rows:
        for k, c in enumerate(r):
            if c in _PRE:
                m = next((i for i in range(k + 1, len(r)) if r[i]), None)
                if m is not None:
                    r[m], r[k] = c + r[m], ""
            elif c in _POST:
                p = next((i for i in range(k - 1, -1, -1) if r[i]), None)
                if p is not None:
                    r[p], r[k] = r[p] + c, ""

    live = [j for j in range(len(rows[0])) if any(r[j] for r in rows)]
    rows = [[r[j] for j in live] for r in rows]
    rows = [_dedupe_text_run(r) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join("---" for _ in rows[0]) + " |"]
    return out + ["| " + " | ".join(r) + " |" for r in rows[1:]]


def compact_tables(md: str) -> str:
    out, buf = [], []
    for line in md.split("\n"):
        if line.lstrip().startswith("|"):
            buf.append(line)
            continue
        if buf:
            out += compact_table(buf); buf = []
        out.append(line)
    if buf:
        out += compact_table(buf)
    return "\n".join(out)