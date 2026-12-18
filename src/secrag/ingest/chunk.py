"""Paragraph/table-aware chunking. Tables are kept as units where they fit and are split by
rows (header repeated) when they don't, so numbers stay next to their column labels."""
from __future__ import annotations

from secrag.config import get_settings
settings = get_settings()
MAX_CHARS = settings.max_characters
OVERLAP_CHARS = settings.overlap_size


def _is_table(block: str) -> bool:
    lines = [l for l in block.splitlines() if l.strip()]
    return len(lines) >= 2 and sum(l.lstrip().startswith("|") for l in lines) >= len(lines) * 0.8


def _split_table(block: str, max_chars: int) -> list[str]:
    lines = [l for l in block.splitlines() if l.strip()]
    header = lines[:2]  # header row + separator
    out, cur = [], list(header)
    for row in lines[2:]:
        if len("\n".join(cur + [row])) > max_chars and len(cur) > len(header):
            out.append("\n".join(cur))
            cur = list(header)
        cur.append(row)
    out.append("\n".join(cur))
    return out


def _split_long_text(block: str, max_chars: int) -> list[str]:
    out, cur = [], ""
    for sent in block.replace("\n", " ").split(". "):
        piece = sent if sent.endswith(".") else sent + "."
        if len(cur) + len(piece) + 1 > max_chars and cur:
            out.append(cur.strip())
            cur = ""
        while len(piece) > max_chars:  # pathological: no sentence breaks
            out.append(piece[:max_chars]); piece = piece[max_chars:]
        cur += " " + piece
    if cur.strip():
        out.append(cur.strip())
    return out


def chunk_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    blocks: list[str] = []
    for b in (b.strip() for b in text.split("\n\n")):
        if not b:
            continue
        if len(b) <= max_chars:
            blocks.append(b)
        elif _is_table(b):
            blocks.extend(_split_table(b, max_chars))
        else:
            blocks.extend(_split_long_text(b, max_chars))

    chunks: list[str] = []
    cur = ""
    for b in blocks:
        if cur and len(cur) + len(b) + 2 > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if (overlap and not _is_table(b)) else ""
            cur = (tail + "\n\n" + b) if tail else b
        else:
            cur = f"{cur}\n\n{b}" if cur else b
    if cur.strip():
        chunks.append(cur)
    return chunks
