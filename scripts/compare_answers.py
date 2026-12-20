import json, sys
key = sys.argv[3] if len(sys.argv) > 3 else "question"
load = lambda p: {r[key]: r.get("answer") for r in map(json.loads, open(p, encoding="utf-8")) if r.get(key)}
a, b = load(sys.argv[1]), load(sys.argv[2])
print(f"{sum(a[q] == b.get(q) for q in a)}/{len(a)} answers identical")