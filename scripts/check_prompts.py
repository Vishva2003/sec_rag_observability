from langfuse import get_client

from secrag.agent import prompts

lf = get_client()
CASES = {
    "secrag-classify": ({"companies": "<<C>>"}, prompts.CLASSIFY_SYSTEM.format(companies="<<C>>")),
    "secrag-extract": ({}, prompts.EXTRACT_SYSTEM),
    "secrag-synthesise": ({}, prompts.SYNTH_SYSTEM),
}
for name, (variables, local) in CASES.items():
    p = lf.get_prompt(name, label="production", type="text")
    same = p.compile(**variables) == local
    print(f"{name:20} v{p.version}  roundtrip {'OK' if same else 'DIFFERS'}")