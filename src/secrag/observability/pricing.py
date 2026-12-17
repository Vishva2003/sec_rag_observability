"""NOTIONAL prices, USD per 1M tokens. Local inference costs ~£0 in cash; these numbers exist so
LangFuse cost charts are comparable across models and optimisations. Scaled roughly with model
size. The README should say plainly that absolute $ are notional and only ratios are meaningful.
"""
PRICES: dict[str, tuple[float, float]] = {   # model -> (input, output)
    "qwen3:8b": (0.05, 0.20),
    "llama3.1:8b": (0.05, 0.20),
    "qwen3:1.7b": (0.01, 0.04),
}
DEFAULT = (0.05, 0.20)


def cost_details(model: str, prompt_tokens: int, completion_tokens: int) -> dict[str, float]:
    p_in, p_out = PRICES.get(model, DEFAULT)
    return {"input": prompt_tokens * p_in / 1e6, "output": completion_tokens * p_out / 1e6}