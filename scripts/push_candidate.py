from langfuse import get_client

from secrag.agent import prompts

OLD = "the extracted facts and numbered\nexcerpts provided"
assert OLD in prompts.SYNTH_SYSTEM, "SYNTH_SYSTEM text changed: edit this script"
NEW = prompts.SYNTH_SYSTEM.replace(OLD, "the numbered excerpts provided")

lf = get_client()
p = lf.create_prompt(name="secrag-synthesise", prompt=NEW, labels=["candidate"], type="text",
                    commit_message="no-extract ablation: excerpts only")
print("created candidate version", p.version)
print("production still ->", lf.get_prompt("secrag-synthesise", label="production", type="text", cache_ttl_seconds=0).version)
print(NEW)
lf.flush()