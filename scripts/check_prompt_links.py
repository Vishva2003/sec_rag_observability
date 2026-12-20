import json, sys

from langfuse import get_client

lf = get_client()
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
for r in rows[:n]:
    tid = r.get("trace_id")
    if not tid:
        print("row has no trace_id:", r.get("error"))
        continue
    for o in lf.api.observations.get_many(trace_id=tid, fields="basic,prompt", limit=200).data:
        if o.name.startswith("llm."):
            print(tid[:8], f"{o.name:16}", "->", o.prompt_name, o.prompt_version)