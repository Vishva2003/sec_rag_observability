"""Push the agent prompts to LangFuse Prompt Management (label: production). Run once."""
from langfuse import get_client

from secrag.agent import prompts

PROMPTS = {
    "secrag-classify": prompts.CLASSIFY_SYSTEM.replace("{companies}", "{{companies}}"),  # LangFuse variables use {{var}}
    "secrag-extract": prompts.EXTRACT_SYSTEM,
    "secrag-synthesise": prompts.SYNTH_SYSTEM,
}

lf = get_client()
for name, text in PROMPTS.items():
    if "{" in text.replace("{{companies}}", ""):
        print(f"WARNING {name}: contains other braces; check they are not meant as variables")
    try:
        lf.get_prompt(name, label="production", type="text", max_retries=0)
        print(name, "already exists, skipping")
        continue
    except Exception:
        pass
    p = lf.create_prompt(name=name, prompt=text, labels=["production"], type="text",
                            commit_message="initial: copied from prompts.py")
    print(name, "-> version", p.version)
lf.flush()