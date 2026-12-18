"""Build the golden Q/A set from indexed chunks. Run AFTER the baseline run finishes (GPU contention).
Output: evals/golden/golden_v<N>.jsonl (+ golden_v<N>_review.md for manual review).
Mix: narrative (single chunk), numeric (table/MD&A chunks), comparison (2 chunks, same sector),
unanswerable (templated; the correct behaviour is to say the filings don't contain it).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import httpx
from pydantic import BaseModel, ValidationError
from qdrant_client import QdrantClient

from secrag.config import get_settings

OUT = Path("evals/golden")


class QA(BaseModel):
    question: str
    answer: str


RULES = {
    "narrative": "Ask about a risk, strategy, description or policy, not a single number.",
    "numeric": "Ask for ONE specific figure for the most recent fiscal year shown (the first numeric column). Copy the figure exactly as shown and name the period; add a unit only if the excerpt states it.",
}
GEN_SYSTEM = """You write evaluation questions for a question-answering system over SEC 10-K filings.
Write ONE question that the excerpt(s) answer, plus the answer.
Rules:
- The question must name the company (or companies) and the fiscal year, and make sense on its own. Never say "the excerpt", "the passage" or "the text".
- Do not copy long phrases from the excerpt into the question.
- {rule}
- The answer must be fully supported by the excerpt(s): 1-3 sentences, numbers copied exactly.
Return JSON: {{"question": "...", "answer": "..."}}"""

UNANSWERABLE = [
    "What revenue does {c} project for fiscal year 2030?",
    "What dividend per share will {c} pay in fiscal year 2029?",
    "What is the home address of {c}'s chief executive officer?",
    "What is the name of the spouse of {c}'s chief executive officer?",
    "What will {c}'s net income be in fiscal year 2031?",
    "What was {c}'s share price on December 31, 2030?",
]
NO_INFO = "The filings do not contain this information."
BAD_WORDS = ("excerpt", "passage", "the text", "provided text", "above")
VERSION_RE = re.compile(r"golden_v(\d+)\.jsonl$")


def load_chunks(qc: QdrantClient, col: str) -> list[dict]:
    out, off = [], None
    while True:
        pts, off = qc.scroll(col, limit=1000, offset=off, with_payload=True, with_vectors=False)
        out += [p.payload for p in pts]
        if off is None:
            return out


def digits(c: dict) -> int:
    return len(re.findall(r"\d", c["text"]))


def is_narrative(c: dict) -> bool:
    return (c["item"] in {"1", "1A", "1C", "7"} and 700 <= len(c["text"]) <= 1800
            and "|" not in c["text"] and digits(c) < 40)


def has_year_header(c: dict) -> bool:
    head = "\n".join(c["text"].split("\n")[:3])
    return len(set(re.findall(r"20(?:2[345])", head))) >= 2


def is_numeric(c: dict) -> bool:
    return (c["item"] in {"7", "8"} and digits(c) > 60 and "|" in c["text"]
            and has_year_header(c) and len(c["text"]) <= 1800)


def numbers_grounded(qa: QA, chunks: list[dict]) -> bool:
    src = " ".join(c["text"] for c in chunks)
    return all(n in src for n in re.findall(r"\d[\d,\.]*\d|\d", qa.answer))


def balanced(chunks: list[dict], rng: random.Random) -> list[dict]:
    """Round-robin across tickers so no company dominates."""
    by_t = defaultdict(list)
    for c in chunks:
        by_t[c["ticker"]].append(c)
    for v in by_t.values():
        rng.shuffle(v)
    tickers = list(by_t)
    rng.shuffle(tickers)
    out = []
    while any(by_t.values()):
        for t in tickers:
            if by_t[t]:
                out.append(by_t[t].pop())
    return out


def ask(system: str, user: str) -> QA | None:
    s = get_settings()
    r = httpx.post(f"{s.ollama_base_url}/api/chat", timeout=300, json={
        "model": s.judge_model, "stream": False, "format": QA.model_json_schema(),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0.3, "num_ctx": 4096, "seed": 7}})
    r.raise_for_status()
    try:
        return QA.model_validate_json(r.json()["message"]["content"])
    except ValidationError:
        return None


def names_company(q: str, c: dict) -> bool:
    first = re.sub(r"[^a-z0-9&\-]", "", c["company"].lower().split()[0])
    return first in q.lower() or c["ticker"].lower() in re.findall(r"[a-z]+", q.lower())


def valid(qa: QA | None, chunks: list[dict], seen: set[str]) -> bool:
    if not qa or not qa.question.strip() or not qa.answer.strip() or qa.question in seen:
        return False
    if any(w in qa.question.lower() for w in BAD_WORDS) or len(qa.answer) > 700:
        return False
    if not all(names_company(qa.question, c) for c in chunks):
        return False
    return numbers_grounded(qa, chunks)


def fmt(c: dict, label: str = "") -> str:
    return f"{label}{c['company']} ({c['ticker']}) FY{c['fiscal_year']}, Item {c['item']}:\n{c['text']}"


def next_version(out_dir: Path) -> int:
    """Return the next version number based on existing golden_v<N>.jsonl files."""
    if not out_dir.exists():
        return 1
    versions = [int(m.group(1)) for p in out_dir.iterdir()
                if (m := VERSION_RE.search(p.name))]
    return max(versions, default=0) + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--narrative", type=int, default=55)
    ap.add_argument("--numeric", type=int, default=30)
    ap.add_argument("--compare", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--version", type=int, default=None,
                    help="Override output version (default: auto-increment)")
    args = ap.parse_args()
    rng, s = random.Random(args.seed), get_settings()

    chunks = load_chunks(QdrantClient(url=s.qdrant_url), s.qdrant_collection)
    chunks = [c for c in chunks if c["ticker"] != "WFC"]   # 10-K incorporates the annual report by reference
    print(f"{len(chunks)} chunks loaded")
    narr = balanced([c for c in chunks if is_narrative(c)], rng)
    nums = balanced([c for c in chunks if is_numeric(c)], rng)
    rows: list[dict] = []
    seen: set[str] = set()

    def add(kind: str, used: list[dict], qa: QA) -> None:
        seen.add(qa.question)
        rows.append({"id": f"gold-{len(rows)+1:03d}", "type": kind, "question": qa.question.strip(),
                    "reference_answer": qa.answer.strip(),
                    "tickers": sorted({c["ticker"] for c in used}), "sector": used[0]["sector"],
                    "fiscal_year": used[0]["fiscal_year"],
                    "sources": [[c["ticker"], c["item"], c["chunk_idx"]] for c in used],
                    "source_text": [c["text"] for c in used]})

    for kind, pool, target in [("narrative", narr, args.narrative), ("numeric", nums, args.numeric)]:
        got = 0
        for c in pool:
            if got >= target:
                break
            qa = ask(GEN_SYSTEM.format(rule=RULES[kind]), fmt(c))
            if valid(qa, [c], seen):
                add(kind, [c], qa); got += 1
                print(f"{kind} {got}/{target}")

    pairs = defaultdict(list)
    for c in narr:
        if c["item"] == "1C":
            pairs[c["sector"]].append(c)
    cands = []
    for group in pairs.values():
        rng.shuffle(group)
        picked, seen_t = [], set()
        for c in group:
            if c["ticker"] not in seen_t:
                seen_t.add(c["ticker"]); picked.append(c)
        cands += [(picked[i], picked[i + 1]) for i in range(0, len(picked) - 1, 2)]
    rng.shuffle(cands)
    got = 0
    rule = ("Write a COMPARISON question about how the two companies' cybersecurity governance "
            "differs; the answer must cover both companies.")
    for a, b in cands:
        if got >= args.compare:
            break
        qa = ask(GEN_SYSTEM.format(rule=rule), fmt(a, "Excerpt A. ") + "\n\n" + fmt(b, "Excerpt B. "))
        if valid(qa, [a, b], seen):
            add("comparison", [a, b], qa); got += 1
            print(f"comparison {got}/{args.compare}")

    meta = {c["ticker"]: c for c in chunks}
    for i, tpl in enumerate(UNANSWERABLE):
        c = rng.choice(list(meta.values()))
        q = QA(question=tpl.format(c=c["company"]), answer=NO_INFO)
        add("unanswerable", [{**c, "text": ""}], q)

    OUT.mkdir(parents=True, exist_ok=True)
    version = args.version if args.version is not None else next_version(OUT)
    base = f"golden_v{version}"
    with (OUT / f"{base}.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    with (OUT / f"{base}_review.md").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(f"## {r['id']} [{r['type']}]\n**Q:** {r['question']}\n\n**A:** {r['reference_answer']}\n\n")
            for t in r["source_text"]:
                fh.write(f"> {t[:1800]}\n\n")
    print(f"wrote {len(rows)} pairs -> {OUT / f'{base}.jsonl'} (version v{version})")


if __name__ == "__main__":
    main()