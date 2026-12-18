"""Reproduce the hung extract call:  python scripts/repro_hang.py"""
import time

from secrag.agent.graph import build_context, classify, rerank_node, retrieve_node
from secrag.agent.llm import chat
from secrag.agent.prompts import EXTRACT_SYSTEM
from secrag.agent.schemas import Facts
from secrag.config import get_settings

Q = "Which company reported higher revenue in its latest fiscal year, Salesforce, Inc. or Alphabet Inc.?"
s = get_settings()
st = {"question": Q}
st.update(classify(st))
print("route:", st["route"])
st.update(retrieve_node(st))
st.update(rerank_node(st))
ctx = build_context(st["context"])
print(f"context: {len(st['context'])} chunks, {len(ctx)} chars")
for c in st["context"]:
    print(f"   {c['ticker']:6} item {c['item']:4} {len(c['text']):5} chars  rerank {c['rerank_score']:.2f}")

msgs = [{"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": f"Excerpts:\n\n{ctx}\n\nQuestion: {Q}"}]
t0 = time.perf_counter()
try:
    out = chat(s.synth_model, msgs, think=s.synth_think, purpose="repro",
                fmt=Facts.model_json_schema(), max_tokens=1024)
except Exception as e:
    print(f"FAILED after {time.perf_counter() - t0:.0f}s: {e!r}")
    raise SystemExit(1)
print(f"\n{time.perf_counter() - t0:.1f}s  prompt={out['prompt_tokens']}  "
    f"completion={out['completion_tokens']}  done_reason={out['done_reason']}  num_ctx={s.num_ctx}")
print(out["text"][:800])