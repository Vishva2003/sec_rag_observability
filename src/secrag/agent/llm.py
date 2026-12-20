from __future__ import annotations

import httpx
from langfuse import get_client, observe

from secrag.config import get_settings
from secrag.observability.pricing import cost_details


def _chat(model, messages, temperature, think, fmt, max_tokens, prompt = None) -> dict:
    s = get_settings()
    options = {"temperature": temperature, "num_ctx": s.num_ctx, "seed": 42}
    if max_tokens:
        options["num_predict"] = max_tokens          # hard cap on generated tokens
    body = {"model": model, "messages": messages, "stream": False, "options": options}
    if think is not None:
        body["think"] = think
    if fmt is not None:
        body["format"] = fmt
    r = httpx.post(f"{s.ollama_base_url}/api/chat", json=body, timeout=s.llm_timeout_s)
    r.raise_for_status()
    d = r.json()
    pt, ct = d.get("prompt_eval_count") or 0, d.get("eval_count") or 0
    m = d.get("model", model)
    ms = lambda k: round((d.get(k) or 0) / 1e6, 1)  # Ollama reports nanoseconds
    get_client().update_current_generation(
        model=m,
        prompt=prompt,
        model_parameters={"temperature": temperature, "num_ctx": s.num_ctx,
                            "think": str(think), "max_tokens": max_tokens or 0},
        usage_details={"input": pt, "output": ct},
        cost_details=cost_details(m, pt, ct),
        metadata={"load_ms": ms("load_duration"), "prompt_eval_ms": ms("prompt_eval_duration"),
                    "eval_ms": ms("eval_duration"), "total_ms": ms("total_duration"),
                    "done_reason": d.get("done_reason")},   # "length" = hit the cap
    )
    return {"text": d["message"]["content"], "thinking": d["message"].get("thinking"),
            "prompt_tokens": pt, "completion_tokens": ct, "done_reason": d.get("done_reason")}


def chat(model: str, messages: list[dict], temperature: float = 0.0, think: bool | None = None,
            purpose: str = "llm", fmt: dict | None = None, max_tokens: int | None = None,
            prompt=None) -> dict:
    def call(model, messages, temperature, think, fmt, max_tokens):   # prompt stays out of the traced args,
        return _chat(model, messages, temperature, think, fmt, max_tokens, prompt)   # so it isn't serialised into the input
    traced = observe(name=f"llm.{purpose}", as_type="generation")(call)
    return traced(model, messages, temperature, think, fmt, max_tokens)