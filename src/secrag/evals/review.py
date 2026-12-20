"""Terminal review tool for the golden set (resumable; decisions are saved after every item).

    python -m secrag.evals.review evals/golden/<file>          # review
    python -m secrag.evals.review evals/golden/<file> --export   # write the reviewed set + counts
Writes <name>_decisions.jsonl (your decisions) and <name>_reviewed.jsonl (kept pairs, edits applied).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

REASONS = {"w": "wrong row/column/year/scope", "u": "unsupported by source",
            "a": "ambiguous question", "g": "generic or trivial", "o": "other"}
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_decisions(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in load(path)} if path.exists() else {}   # later lines override


def show(r: dict, i: int, n: int, full: bool = False) -> None:
    print("\n" + "=" * 100)
    print(f"[{i}/{n}] {r['id']}   type={r['type']}   companies={', '.join(r['tickers'])}")
    print(f"\nQ: {r['question']}\nA: {r['reference_answer']}\n")
    texts = [t for t in r["source_text"] if t.strip()]
    if not texts:
        print("(no source text: the correct behaviour is to say the filings don't contain this)")
    for k, text in enumerate(texts, 1):
        print(f"--- source {k} ---")
        if r["type"] == "numeric" and not full:
            lines = text.split("\n")
            hits = set(NUM.findall(r["reference_answer"]))
            print("TABLE TOP (check column and year):")
            print("\n".join(l[:240] for l in lines[:3]))
            print("ROWS CONTAINING THE ANSWER:")
            found = [l for l in lines if any(h in l for h in hits)]
            print("\n".join(">> " + l[:240] for l in found) if found else "   (none: answer may be unsupported)")
            print("[f] shows the full chunk")
        else:
            print(text[:2600])


def review(items: list[dict], dec_path: Path, redo: bool) -> None:
    dec = load_decisions(dec_path)
    todo = [r for r in items if redo or r["id"] not in dec]
    print(f"{len(items)} pairs, {len(items) - len(todo)} already decided, {len(todo)} to review.")
    print("keys: k keep | r reject | e edit answer | w edit question | f full source | s skip | x save and exit")
    with dec_path.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(todo, 1):
            cur = dict(r)
            show(cur, i, len(todo))
            while True:
                try:
                    c = input("\n> ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print("\nsaved."); return
                if c == "k":
                    fh.write(json.dumps({"id": r["id"], "decision": "keep", "question": cur["question"],
                                            "reference_answer": cur["reference_answer"]}) + "\n"); fh.flush(); break
                if c == "r":
                    code = input("reason: [w]rong row/col/year/scope [u]nsupported [a]mbiguous [g]eneric [o]ther > ").strip().lower()
                    fh.write(json.dumps({"id": r["id"], "decision": "reject",
                                            "reason": code if code in REASONS else "o"}) + "\n"); fh.flush(); break
                if c == "e":
                    cur["reference_answer"] = input("new answer (include units): ").strip() or cur["reference_answer"]
                    show(cur, i, len(todo))
                elif c == "w":
                    cur["question"] = input("new question: ").strip() or cur["question"]
                    show(cur, i, len(todo))
                elif c == "f":
                    show(cur, i, len(todo), full=True)
                elif c == "s":
                    break
                elif c == "x":
                    print("saved."); return
    print("\nAll items decided. Run again with --export.")


def export(items: list[dict], dec_path: Path, out_path: Path) -> None:
    dec = load_decisions(dec_path)
    kept, edited, rejected = [], 0, Counter()
    for r in items:
        d = dec.get(r["id"])
        if not d:
            continue
        if d["decision"] == "keep":
            if d["question"] != r["question"] or d["reference_answer"] != r["reference_answer"]:
                edited += 1
            kept.append({**r, "question": d["question"], "reference_answer": d["reference_answer"]})
        else:
            rejected[REASONS.get(d.get("reason"), "other")] += 1
    out_path.write_text("".join(json.dumps(k) + "\n" for k in kept), encoding="utf-8")
    undecided = len(items) - len(kept) - sum(rejected.values())
    print(f"generated {len(items)} | kept {len(kept)} ({edited} edited) | rejected {sum(rejected.values())} "
            f"| undecided {undecided}")
    print("kept by type:", dict(Counter(k["type"] for k in kept)))
    print("rejected by reason:", dict(rejected))
    print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--redo", action="store_true", help="revisit items you already decided")
    a = ap.parse_args()
    src = Path(a.path)
    dec_path = src.with_name(src.stem + "_decisions.jsonl")
    items = load(src)
    if a.export:
        export(items, dec_path, src.with_name(src.stem + "_reviewed.jsonl"))
    else:
        review(items, dec_path, a.redo)


if __name__ == "__main__":
    main()