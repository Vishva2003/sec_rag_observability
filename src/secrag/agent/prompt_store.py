import os

from langfuse import get_client

LABEL = os.getenv("PROMPT_LABEL", "production")


def system_text(name: str, label: str | None = None, **variables):
    """Returns (compiled text, prompt client). No silent local fallback: a missing prompt should fail loudly."""
    p = get_client().get_prompt(name, label=label or LABEL, type="text", cache_ttl_seconds=600)
    return p.compile(**variables), p