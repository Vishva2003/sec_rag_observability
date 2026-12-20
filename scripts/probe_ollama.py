# scripts/probe_ollama.py
import httpx, os, time

URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("CLASSIFY_MODEL", "qwen3:8b")
SCHEMA = {"type": "object", "properties": {
    "question_type": {"type": "string", "enum": ["factual_lookup", "narrative", "comparison", "out_of_scope"]},
    "tickers": {"type": "array", "items": {"type": "string"}}},
    "required": ["question_type", "tickers"]}

def call(use_format: bool) -> None:
    body = {"model": MODEL, "stream": False, "think": False,
            "messages": [{"role": "user", "content": "Classify: What was Apple's revenue in FY2025? Reply as JSON."}],
            "options": {"num_predict": 64, "temperature": 0}}
    if use_format:
        body["format"] = SCHEMA
    t = time.perf_counter()
    r = httpx.post(f"{URL}/api/chat", json=body, timeout=120).json()
    wall = time.perf_counter() - t
    ms = lambda k: r.get(k, 0) / 1e6
    print(f"format={str(use_format):5} wall {wall:.2f}s | load {ms('load_duration'):.0f}ms | "
            f"prompt_eval {ms('prompt_eval_duration'):.0f}ms ({r.get('prompt_eval_count')} tok) | "
            f"gen {ms('eval_duration'):.0f}ms ({r.get('eval_count')} tok)")

for flag in (False, False, True, True):   # first call may include model load: ignore it
    call(flag)