import json, sys

for r in map(json.loads, open(sys.argv[1], encoding="utf-8")):
    s = r["scores"]
    if min(s.get("faithfulness", 1), s.get("relevance", 1)) < 0.9:
        print("=" * 80)
        print(r["item_id"], r["type"], {k: round(v, 2) for k, v in s.items()})
        print("Q:", r["question"])
        print("REF:", r["reference_answer"][:300])
        print("ANS:", r["answer"][:700])
        print("FAITH:", r["reasons"].get("faithfulness"))
        print("REL:", r["reasons"].get("relevance"))