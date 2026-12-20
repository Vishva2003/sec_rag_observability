from __future__ import annotations
import json
from pathlib import Path
from typing import TypedDict
import httpx
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from secrag.agent.llm import chat
from secrag.agent.prompt_store import system_text
from secrag.agent.schemas import Facts, Route
from secrag.config import get_settings
from secrag.ingest.tickers import TICKERS
from secrag.retrieval.rerank import rerank
from secrag.retrieval.search import retrieve


def _manifest() -> list[dict]:
    lines = Path("data/raw/manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l) for l in lines]


MANIFEST = _manifest()
COMPANIES = ", ".join(f"{m['ticker']} = {m['company']}" for m in MANIFEST)
VALID_TICKERS = {m["ticker"] for m in MANIFEST}


class AgentState(TypedDict, total=False):
    question: str
    route: dict
    candidates: list[dict]
    context: list[dict]
    facts: list[dict]
    extract_attempts: int
    extract_error: str
    answer: str


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] {c['company']} ({c['ticker']}) FY{c['fiscal_year']}, Item {c['item']} "
        f"{c['item_title']}\n{c['text']}" for i, c in enumerate(chunks, 1))


def classify(state: AgentState) -> dict:
    s = get_settings()
    system, prompt = system_text("secrag-classify", companies=COMPANIES)
    out = chat(
        max_tokens=s.classify_max_tokens,
        model=s.classify_model,
        messages=[{"role": "system", "content": system},
                {"role": "user", "content": state["question"]}],
        think=s.classify_think, purpose="classify", fmt=Route.model_json_schema(), prompt=prompt)
    try:
        route = Route.model_validate_json(out["text"])
        route.tickers = [t.upper() for t in route.tickers if t.upper() in VALID_TICKERS]
    except ValidationError:
        route = Route(question_type="narrative", tickers=[])
    return {"route": route.model_dump()}


def after_classify(state: AgentState) -> str:
    return "decline" if state["route"]["question_type"] == "out_of_scope" else "retrieve"


def retrieve_node(state: AgentState) -> dict:
    return {"candidates": retrieve(state["question"], tickers=state["route"]["tickers"] or None)}


def rerank_node(state: AgentState) -> dict:
    n_tickers = len(state["route"]["tickers"])
    top_k = get_settings().top_k_rerank if n_tickers <= 1 else 8
    return {"context": rerank(state["question"], state["candidates"], top_k=top_k)}


def extract(state: AgentState) -> dict:
    s = get_settings()
    system, prompt = system_text("secrag-extract")
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"Excerpts:\n\n{build_context(state['context'])}\n\n"
                                        f"Question: {state['question']}"}]
    for attempt in (1, 2):
        try:
            out = chat(model=s.synth_model, messages=msgs, think=s.synth_think, purpose="extract",
                    fmt=Facts.model_json_schema(), max_tokens=s.extract_max_tokens, prompt=prompt)
        except httpx.TimeoutException:
            # degrade: synthesise from the excerpts alone instead of failing the whole run
            return {"facts": [], "extract_attempts": attempt, "extract_error": "timeout"}
        try:
            if out.get("done_reason") == "length":   # runaway: retrying with the garbage appended repeats it
                return {"facts": [], "extract_attempts": attempt, "extract_error": "length"}
            facts = Facts.model_validate_json(out["text"])
            return {"facts": [f.model_dump() for f in facts.facts], "extract_attempts": attempt}
        except ValidationError as e:
            msgs += [{"role": "assistant", "content": out["text"]},
                    {"role": "user", "content": f"Invalid output ({str(e)[:300]}). Return valid JSON."}]
    return {"facts": [], "extract_attempts": 2}


def synthesise(state: AgentState) -> dict:
    s = get_settings()
    system, prompt = system_text("secrag-synthesise", label=s.synth_prompt_label)
    excerpts = f"Excerpts:\n\n{build_context(state['context'])}\n\nQuestion: {state['question']}"
    if s.use_extract:
        facts = "\n".join(f"- {f['ticker']}: {f['statement']} [{f['source']}]" for f in state["facts"]) or "(none)"
        user = f"Extracted facts:\n{facts}\n\n{excerpts}"
    else:                                         # ablation: excerpts only, no extraction stage
        user = excerpts
    out = chat(
        max_tokens=s.synth_max_tokens,
        model=s.synth_model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        think=s.synth_think, purpose="synthesise", prompt=prompt)
    return {"answer": out["text"]}


def decline(state: AgentState) -> dict:
    return {"answer": "That question is outside what I can answer: I only cover the 10-K filings in my corpus."}


def build_graph():
    s = get_settings()
    g = StateGraph(AgentState)
    nodes = [("classify", classify), ("retrieve", retrieve_node), ("rerank", rerank_node)]
    if s.use_extract:
        nodes.append(("extract", extract))        # the node only exists when it is reachable
    nodes += [("synthesise", synthesise), ("decline", decline)]
    for name, fn in nodes:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", after_classify, {"retrieve": "retrieve", "decline": "decline"})
    g.add_edge("retrieve", "rerank")
    if s.use_extract:
        g.add_edge("rerank", "extract")
        g.add_edge("extract", "synthesise")
    else:
        g.add_edge("rerank", "synthesise")
    g.add_edge("synthesise", END)
    g.add_edge("decline", END)
    return g.compile()


GRAPH = build_graph()