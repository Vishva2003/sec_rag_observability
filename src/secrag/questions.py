from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

SINGLE = [
    ("narrative", "What are the main risk factors {name} describes in its latest 10-K?"),
    ("narrative", "How does {name} describe its competitive environment?"),
    ("narrative", "What does {name} disclose about cybersecurity risk and governance?"),
    ("narrative", "Summarise {name}'s business and its main products or services."),
    ("factual_lookup", "What was {name}'s total revenue in its latest fiscal year?"),
    ("factual_lookup", "What was {name}'s net income in its latest fiscal year?"),
    ("factual_lookup", "How many employees does {name} report?"),
]
COMPARE = [
    "Compare the main risk factors of {a} and {b}.",
    "Which company reported higher revenue in its latest fiscal year, {a} or {b}?",
    "How do {a} and {b} differ in how they describe competition?",
]
OOS = ["What is the weather in London today?", "Write me a poem about the ocean.",
    "Who won the most recent Premier League season?", "What is a good recipe for carbonara?",
    "How do I reset my home router?"]


def build_questions(manifest_path: str = "data/raw/manifest.jsonl", seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    meta = [json.loads(l) for l in Path(manifest_path).read_text(encoding="utf-8").splitlines()]
    qs: list[dict] = []
    for m in meta:                                        # ~3 per company, one session per company
        for typ, tpl in rng.sample(SINGLE, 3):
            qs.append({"question": tpl.format(name=m["company"]), "expected_type": typ,
                        "session_id": f"co-{m['ticker']}"})
    by_sector = defaultdict(list)
    for m in meta:
        by_sector[m["sector"]].append(m)
    sectors = [s for s, v in by_sector.items() if len(v) >= 2]
    for i in range(40):                                   # comparisons within a sector
        a, b = rng.sample(by_sector[rng.choice(sectors)], 2)
        qs.append({"question": rng.choice(COMPARE).format(a=a["company"], b=b["company"]),
                   "expected_type": "comparison", "session_id": f"cmp-{i // 2}"})
    for q in OOS * 2:
        qs.append({"question": q, "expected_type": "out_of_scope", "session_id": "oos-0"})
    return qs