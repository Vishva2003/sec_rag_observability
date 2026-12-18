"""Upload the reviewed golden set to LangFuse Datasets. Idempotent via fixed item ids."""
import json
import sys
from pathlib import Path

from langfuse import get_client

NAME = "sec-10k-golden"
path = Path(sys.argv[1] if len(sys.argv) > 1 else "evals/golden/golden_v0.jsonl")
rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]

lf = get_client()
try:
    lf.create_dataset(name=NAME, description="Golden Q/A over 49 SEC FY2025 10-Ks, built from indexed chunks",
                        metadata={"version": "v0", "n": len(rows)})
except Exception as e:                       # dataset may already exist
    print("create_dataset:", repr(e)[:120])
for r in rows:
    lf.create_dataset_item(
        dataset_name=NAME, id=r["id"],
        input={"question": r["question"]},
        expected_output={"answer": r["reference_answer"]},
        metadata={"type": r["type"], "tickers": r["tickers"], "sector": r["sector"],
                    "sources": r["sources"]},
    )
lf.flush()
print(f"uploaded {len(rows)} items to dataset '{NAME}'")