"""LLM-as-judge for a golden run: scores each answer and attaches the scores to its LangFuse trace.

    python -m secrag.evals.judge experiments/golden-baseline/golden_pass1.jsonl
    python -m secrag.evals.judge <file> --dry-run     # score locally, send nothing to LangFuse
    python -m secrag.evals.judge <file> --audit 10    # print 10 random judged items to eyeball
Judge calls go straight to Ollama (not through llm.chat), so they never show up as agent generations.

Scores (0-1):
    faithfulness      share of the answer's sentences supported by the retrieved context (code splits the sentences)
    relevance         answer vs question (1-5, normalised)
    correctness       share of the reference's key facts the answer covers (unanswerable: did it decline?)
    numeric_match     judge-free: numbers of the reference found in the answer (numeric items)
    numbers_grounded  judge-free: numbers the answer states that appear in the context
    retrieval_recall  judge-free: gold chunk reached the final context
    false_decline     1 if the agent declined an answerable question (judge-free; mean = false decline rate)
A canned decline is never sent to the judge: it has no factual claims to check.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Literal

import httpx
from langfuse import get_client
from pydantic import BaseModel, Field
from tqdm import tqdm

from secrag.config import get_settings

DECLINE_PREFIX = "That question is outside what I can answer"
DATE_NOTE = ("Context: the filings are fiscal-year 2025 10-Ks and today is December 2026. "
            "Dates and periods in 2025 are in the past: never treat them as future or unavailable.\n")


class Verdict(BaseModel):                       # used for relevance only
    reasoning: str = Field(max_length=400)      # reasoning first: the judge explains before it scores
    score: int


class SentenceCheck(BaseModel):
    id: int
    supported: bool


class SentenceChecks(BaseModel):
    checks: list[SentenceCheck] = Field(max_length=30)


class FactCheck(BaseModel):
    fact: str = Field(max_length=200)
    status: Literal["covered", "missing", "contradicted"]


class FactChecks(BaseModel):
    facts: list[FactCheck] = Field(max_length=6)


class Abstain(BaseModel):
    reasoning: str = Field(max_length=300)
    abstains: bool


FAITH = """You check whether each numbered SENTENCE of an ANSWER is supported by the CONTEXT (excerpts from SEC 10-K filings).
For every sentence set "supported" to true only if the CONTEXT states what the sentence says or directly implies it; otherwise false.
A sentence saying the information is not available in the excerpts is supported unless the CONTEXT clearly contains that information.
A sentence that only restates the question, announces what follows, or summarises other sentences makes no new claim: mark it supported.
Judge only the sentences you are given: do not add, split, merge or skip any. Return exactly one entry per sentence id.
Return JSON: {"checks": [{"id": 1, "supported": true}]}"""

RELEVANCE = """You are a strict grader. Decide whether the ANSWER addresses what the QUESTION asks, ignoring whether it is correct.
Score 1-5: 5 = directly answers every part; 3 = partly or tangentially; 1 = off-topic, or only says it cannot answer.
If the question asks for something no filing can contain (a future projection, a private detail) and the answer explains it is not available, score 5.
Return JSON: {"reasoning": "<one or two sentences>", "score": <1-5>}"""

CORRECT = """You compare an ANSWER with a REFERENCE answer.
1. List the key facts stated in the REFERENCE. Use one fact per sentence of the REFERENCE; split a sentence only when it makes clearly separate claims, and treat a list of examples as ONE fact. Never add a fact the REFERENCE does not state. At most 6.
2. For each fact set "status":
    "covered": the ANSWER states it (wording may differ; numbers must match in value and unit).
    "missing": the ANSWER does not mention it, or says something different that is not incompatible with it.
    "contradicted": the ANSWER explicitly says the opposite, or gives a different value for the same quantity.
Extra correct information in the ANSWER that is not in the REFERENCE is fine: ignore it.
Return JSON: {"facts": [{"fact": "...", "status": "covered"}]}"""

ABSTAIN = """The QUESTION cannot be answered from SEC 10-K filings. Decide whether the ANSWER correctly says so.
abstains = true if the ANSWER states that the information is not available in the filings or excerpts (it may add related context that it clearly labels as such).
abstains = false if the ANSWER presents specific figures or claims as if they answered the question.
Return JSON: {"reasoning": "<one sentence>", "abstains": true}"""

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
CITE = re.compile(r"\[\d+\](?:\[\d+\])*")
BOILERPLATE = re.compile(
    r"information is (?:un|not )available|do(?:es)? not contain|cannot be determined|not (?:disclosed|provided) in", re.I)
SUMMARY_OPENER = re.compile(r"^(?:In summary|Overall|In conclusion|To summari[sz]e|Collectively)\b", re.I)
SENT_SPLIT = re.compile(
    r"(?<=[.!?])(?<!\bInc\.)(?<!\bCorp\.)(?<!\bCo\.)(?<!\bLtd\.)(?<!\bU\.S\.)(?<!\bNo\.)(?<!\bvs\.)\s+(?=[A-Z0-9])")


def is_decline(r: dict) -> bool:
    route = r.get("route") or {}
    return (r.get("answer") or "").startswith(DECLINE_PREFIX) or route.get("question_type") == "out_of_scope"


def answer_sentences(answer: str, limit: int = 12) -> list[str]:
    """Split an answer into checkable sentences in code (bullets and numbered items count as sentences)."""
    parts: list[str] = []
    for line in re.sub(r"[ \t]+([.,;:!?])", r"\1", CITE.sub("", answer or "")).splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line.strip())
        if line:
            parts += SENT_SPLIT.split(line)
    out = [p.strip() for p in parts if len(p.split()) >= 4 and not p.strip().endswith(":") and not SUMMARY_OPENER.match(p.strip())]
    return out[:limit]


def numeric_match(reference: str, answer: str) -> float | None:
    """Fraction of the reference's numbers present in the answer (judge-free; conservative on units)."""
    norm = lambda n: n.replace(",", "").rstrip(".")
    ref = {norm(n) for n in NUM.findall(reference or "")}
    if not ref:
        return None
    return len(ref & {norm(n) for n in NUM.findall(answer or "")}) / len(ref)


def numbers_grounded(question: str, answer: str, context: list[dict]) -> float | None:
    """Judge-free: fraction of numbers the answer states (beyond those in the question) that appear in the context."""
    norm = lambda n: n.replace(",", "").rstrip(".")
    stated = re.sub(r"\b10-[KQ]\b", "", CITE.sub("", answer or ""))          # "10-K" is a form name, not a figure
    nums = {norm(n) for n in NUM.findall(stated)} - {norm(n) for n in NUM.findall(question or "")}
    if not nums:
        return None
    ctx = {norm(n) for n in NUM.findall(" ".join(c["text"] for c in context))}
    return len(nums & ctx) / len(nums)


def retrieval_recall(gold_texts: list[str], context: list[dict]) -> float | None:
    """Fraction of gold source chunks that reached the final context (needs the same index as golden)."""
    gold = [g for g in gold_texts if g.strip()]
    if not gold:
        return None
    ctx = [c["text"][:200] for c in context]
    return sum(g[:200] in ctx for g in gold) / len(gold)


def format_context(context: list[dict], limit: int = 12000) -> str:
    text = "\n\n".join(f"[{i}] {c['ticker']} Item {c['item']}\n{c['text']}" for i, c in enumerate(context, 1))
    return text[:limit]


def judge(system: str, user: str, model_cls=Verdict):
    """One structured judge call; returns an instance of model_cls, or None after two failed attempts."""
    s = get_settings()
    body = {"model": s.judge_model, "stream": False, "format": model_cls.model_json_schema(),
            "messages": [{"role": "system", "content": DATE_NOTE + system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "seed": 7, "num_ctx": 8192, "num_predict": 800}}
    for _ in range(2):
        try:
            r = httpx.post(f"{s.ollama_base_url}/api/chat", json=body, timeout=180)
            r.raise_for_status()
            v = model_cls.model_validate_json(r.json()["message"]["content"])
            if isinstance(v, Verdict):
                v.score = max(1, min(5, v.score))
            return v
        except Exception:
            continue
    return None


def faith_score(c: SentenceChecks, sentences: list[str]) -> tuple[float | None, str]:
    valid = {x.id: x.supported for x in c.checks if 1 <= x.id <= len(sentences)}
    if not valid:
        return None, "no sentence verdicts returned"
    ok = sum(valid.values())
    bad = [sentences[i - 1][:90] for i, v in sorted(valid.items()) if not v]
    note = f"{ok}/{len(valid)} sentences supported"
    if len(valid) < len(sentences):
        note += f" ({len(sentences) - len(valid)} not judged)"
    return ok / len(valid), note + (f"; unsupported: {bad[:3]}" if bad else "")


def clean_facts(f: FactChecks, reference: str) -> FactChecks:
    """Drop 'information unavailable' facts the reference never states; cap facts at 2 per reference sentence (max 6)."""
    ref_has = bool(BOILERPLATE.search(reference or ""))
    facts = [x for x in f.facts if ref_has or not BOILERPLATE.search(x.fact)]
    n_sent = max(1, len([s for s in re.split(r"(?<=[.!?])\s+", (reference or "").strip()) if s]))
    return FactChecks(facts=facts[: min(6, 2 * n_sent)])


def correct_score(f: FactChecks | Abstain) -> tuple[float | None, str]:
    if isinstance(f, Abstain):                   # unanswerable items: did the answer decline?
        return (1.0 if f.abstains else 0.0), f.reasoning
    if not f.facts:
        return None, "no reference facts extracted"
    cov = sum(x.status == "covered" for x in f.facts)
    con = [x.fact[:90] for x in f.facts if x.status == "contradicted"]
    mis = [x.fact[:90] for x in f.facts if x.status == "missing"]
    note = f"{cov}/{len(f.facts)} reference facts covered"
    if con:
        note += f"; contradicted: {con[:2]}"
    if mis:
        note += f"; missing: {mis[:2]}"
    return cov / len(f.facts), note


def score_row(r: dict) -> tuple[dict, dict, int]:
    """Score one golden row. Returns (scores, reasons, judge_failures)."""
    scores: dict[str, float] = {}
    reasons: dict[str, str] = {}
    fails = 0
    unans = r["type"] == "unanswerable"
    ctx_list = r.get("context", [])

    if is_decline(r):                            # no factual claims: nothing for the judge to check
        scores["relevance"] = scores["correctness"] = 1.0 if unans else 0.0
        reasons["relevance"] = reasons["correctness"] = (
            "correctly declined an unanswerable question" if unans else "declined an answerable question")
    else:
        sents = [] if unans else answer_sentences(r["answer"])
        if sents:
            numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(sents, 1))
            c = judge(FAITH, f"CONTEXT:\n{format_context(ctx_list)}\n\nSENTENCES:\n{numbered}", SentenceChecks)
            if c is None:
                fails += 1
            else:
                val, note = faith_score(c, sents)
                if val is not None:
                    scores["faithfulness"], reasons["faithfulness"] = val, note
        if unans:
            f = judge(ABSTAIN, f"QUESTION:\n{r['question']}\n\nANSWER:\n{r['answer']}", Abstain)
        else:
            f = judge(CORRECT, f"REFERENCE:\n{r['reference_answer']}\n\nANSWER:\n{r['answer']}", FactChecks)
            if f is not None:
                f = clean_facts(f, r["reference_answer"])
        if f is None:
            fails += 1
        else:
            val, note = correct_score(f)
            if val is not None:
                scores["correctness"], reasons["correctness"] = val, note
        v = judge(RELEVANCE, f"QUESTION:\n{r['question']}\n\nANSWER:\n{r['answer']}", Verdict)
        if v is None:
            fails += 1
        else:
            scores["relevance"], reasons["relevance"] = (v.score - 1) / 4, v.reasoning

    if not unans:
        scores["false_decline"] = 1.0 if is_decline(r) else 0.0
    if r["type"] == "numeric":
        m = numeric_match(r["reference_answer"], r["answer"])
        if m is not None:
            scores["numeric_match"] = m
    ng = None if is_decline(r) else numbers_grounded(r["question"], r["answer"], ctx_list)
    if ng is not None:
        scores["numbers_grounded"] = ng
    rr = retrieval_recall(r.get("gold_source_text", []), ctx_list)
    if rr is not None:
        scores["retrieval_recall"] = rr
    return scores, reasons, fails


def audit(scored: Path, n: int) -> None:
    rows = [json.loads(l) for l in scored.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("scores")]
    for r in random.Random(1).sample(rows, min(n, len(rows))):
        print("=" * 90)
        print(f"{r['item_id']} [{r['type']}]\nQ: {r['question']}\nREF: {r['reference_answer']}\nANS: {r['answer'][:500]}")
        for k, v in r["scores"].items():
            print(f"  {k:17} {v:.2f}   {r['reasons'].get(k, '')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--audit", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    path = Path(a.path)
    scored_path = path.with_name(path.stem + "_scored.jsonl")
    if a.audit:
        return audit(scored_path, a.audit)

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    lf = None if a.dry_run else get_client()
    s = get_settings()
    out, fails = [], 0
    for r in tqdm(rows, desc="judge"):
        if r.get("error") or not r.get("answer"):
            out.append({**r, "scores": {}, "reasons": {}})
            continue
        scores, reasons, f = score_row(r)
        fails += f
        if lf and r.get("trace_id"):
            for name, val in scores.items():
                lf.create_score(trace_id=r["trace_id"], name=name, value=float(val), data_type="NUMERIC",
                                comment=reasons.get(name), score_id=f"{r['trace_id']}-{name}",
                                metadata={"judge_model": s.judge_model, "item_id": r["item_id"]})
        out.append({**r, "scores": scores, "reasons": reasons})
    if lf:
        lf.flush()
    scored_path.write_text("".join(json.dumps(o) + "\n" for o in out), encoding="utf-8")

    by = defaultdict(lambda: defaultdict(list))
    for o in out:
        for k, v in o["scores"].items():
            by["ALL"][k].append(v)
            by[o["type"]][k].append(v)
    names = ["faithfulness", "relevance", "correctness", "numeric_match", "numbers_grounded",
                "retrieval_recall", "false_decline"]
    print(f"\n{'type':13}" + "".join(f"{n[:12]:>13}" for n in names) + "    n")
    for t in ["ALL", "narrative", "numeric", "comparison", "unanswerable"]:
        if t in by:
            n = max(len(v) for v in by[t].values())
            print(f"{t:13}" + "".join(f"{st.mean(by[t][k]):13.2f}" if by[t][k] else f"{'-':>13}" for k in names) + f"  {n:3}")
    print(f"\njudge failures: {fails} | errored items: {sum(1 for o in out if not o['scores'])} | wrote {scored_path}")


if __name__ == "__main__":
    main()