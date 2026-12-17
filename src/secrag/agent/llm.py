from __future__ import annotations

import httpx
from langfuse import get_client, observe

from secrag.config import get_settings
from secrag.observability.pricing import cost_details


def _chat(model, messages, temperature, think, fmt) -> dict:
    s = get_settings()
    body = {
        "model": model, "messages": messages, "stream": False,
        "options": {"temperature": temperature, "num_ctx": s.num_ctx, "seed": 42},
    }
    if think is not None:
        body["think"] = think
    if fmt is not None:
        body["format"] = fmt            # JSON schema -> Ollama structured output
    r = httpx.post(f"{s.ollama_base_url}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    d = r.json()
    pt, ct = d.get("prompt_eval_count") or 0, d.get("eval_count") or 0
    m = d.get("model", model)
    ms = lambda k: round((d.get(k) or 0) / 1e6, 1)  # Ollama reports nanoseconds
    get_client().update_current_generation(
        model=m,
        model_parameters={"temperature": temperature, "num_ctx": s.num_ctx, "think": str(think)},
        usage_details={"input": pt, "output": ct},
        cost_details=cost_details(m, pt, ct),
        metadata={"load_ms": ms("load_duration"), "prompt_eval_ms": ms("prompt_eval_duration"),
                "eval_ms": ms("eval_duration"), "total_ms": ms("total_duration")},
    )
    return {"text": d["message"]["content"], "thinking": d["message"].get("thinking"),
            "prompt_tokens": pt, "completion_tokens": ct}


def chat(model: str, messages: list[dict], temperature: float = 0.0,
        think: bool | None = None, purpose: str = "llm", fmt: dict | None = None) -> dict:
    """One Ollama call, recorded as a LangFuse generation named llm.<purpose>."""
    traced = observe(name=f"llm.{purpose}", as_type="generation")(_chat)
    return traced(model, messages, temperature, think, fmt)