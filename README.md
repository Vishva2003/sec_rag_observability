# Observability-driven optimisation of a multi-step RAG agent

A LangGraph agent (classify, retrieve, rerank, extract, synthesise) answers questions over 49 SEC 10-K filings. Every LLM call, retrieval step and rerank step is traced in LangFuse. I used the traces to find where cost and latency go, then made **one** measured change and checked it against a quality gate fixed before the run.

Everything runs locally (RTX 5070 Ti 16GB, Ollama, Qdrant, local embeddings and reranker), so real marginal cost is zero. Costs below are **notional**: a fixed per-token price applied to the token counts LangFuse records, so the cost dashboard behaves like a paid deployment.

# Result

Removing the extract stage (single-step synthesis from the reranked excerpts):

| | Baseline | No-extract | Change |
|---|---|---|---|
| Latency p50 (303 runs each) | 2.79 s | 1.52 s | **-45%** |
| Latency p95 | 6.07 s | 4.06 s | **-33%** |
| Latency mean | 3.24 s | 1.92 s | -41% |
| Notional cost per trace | $0.000322 | $0.000174 | **-46%** |
| Input tokens per trace | 5,382 | 2,896 | -46% |
| Output tokens per trace | 264 | 147 | -44% |
| Correctness (n=102) | 0.732 | 0.792 | +0.060, 95% CI [-0.007, +0.124] |
| Faithfulness (n=94 answered) | 0.937 | 0.967 | +0.030, 95% CI [+0.005, +0.062] |
| Retrieval recall | 0.729 | 0.729 | unchanged (same retrieval) |
| False declines | 2/96 | 2/96 | unchanged |

**Gate (fixed before the run):** the lower bound of the paired-bootstrap 95% CI of the per-item difference must exceed -0.03 for correctness and for faithfulness. Both pass. Correctness is shown to be **non-inferior, not shown to be better**: its interval includes zero.

# Where it got worse

| Type | n | Correctness change | Faithfulness change | p50 latency |
|---|---|---|---|---|
| narrative | 54 | +0.110 [+0.009, +0.208] (length-confounded, see Caveats) | +0.019 [-0.001, +0.048] | 3.29 s to 1.74 s |
| numeric | 28 | +0.036 [+0.000, +0.089] | +0.037 [+0.000, +0.111] | 2.32 s to 1.35 s |
| comparison | 14 | **-0.131 [-0.351, +0.071]** | +0.057 [-0.031, +0.159] | 5.42 s to 3.01 s |
| unanswerable | 6 | +0.167 (one item) | n/a | 1.03 s to 0.77 s |

Per-type results were reported, not gated. The comparison interval includes zero, so this is not a demonstrated regression, but the point estimate is negative and comparison answers are the longest and hardest. Three of the five largest comparison drops (gold-088, gold-090, gold-099) had the gold passages fully in context, so they are not simply retrieval misses. A plausible but untested explanation is that extraction helps organise per-company facts for side-by-side answers. I would not ship this variant for comparison questions without a separate test. See "Next". The unanswerable gain is a single item (gold-100): the baseline answered a 2030 revenue question, the variant abstained.

# Architecture

```
question -> classify -> (decline | retrieve -> rerank -> [extract] -> synthesise) -> cited answer
```

- Retrieval: bge-small-en embeddings, Qdrant, ticker filter from the classifier, top 20.
- Rerank: bge-reranker-base, top 5 (top 8 when two or more companies are named).
- Classify, extract, synthesise: qwen3:8b via Ollama, thinking off. Extract is a Pydantic-validated JSON call.
- Judge: llama3.1:8b, a different model family from the generator.

# LangFuse features used

| Feature | Where |
|---|---|
| Traces | One per question, wrapping the graph run |
| Spans | `retrieve`, `rerank`, each graph node |
| Generations | `llm.classify`, `llm.extract`, `llm.synthesise` with model, tokens, latency, and Ollama load / prompt-eval / eval timings in metadata |
| Cost tracking | Per-model prices configured, so the dashboard cost is computed from recorded usage |
| Sessions | Multi-turn grouping via `propagate_attributes(session_id=...)` |
| Scores | Faithfulness, correctness, relevance, numeric_match, numbers_grounded, retrieval_recall, false_decline attached to traces (204 scored traces: 102 baseline, 102 variant) |
| Datasets | `sec-10k-golden`, 102 reviewed Q/A pairs with source passages |
| Experiments | Golden runs executed as dataset runs |
| Prompt management | All three prompts versioned in LangFuse and linked to generations; the variant is prompt v2 with label `candidate` |

# What the traces showed

I expected synthesis to dominate cost and retrieval plus rerank to dominate latency. Neither was true here. Baseline, 102 golden traces:

| Stage | Share of latency | Share of notional cost |
|---|---|---|
| classify | 8% | 11% |
| retrieve | 1% | n/a |
| rerank | 10% | n/a |
| **extract** | **46%** | **46%** |
| synthesise | 34% | 43% |

Extract, an intermediate step whose output synthesis also re-reads from the excerpts, cost as much as synthesis and took longer. That made it the candidate. Output tokens drive latency (about 140 tokens/s generation, prefill is nearly instant), and input tokens drive notional cost.

After the change, synthesis is 66% of latency and 80% of cost, so it is the next target.

# Problems found with the traces

1. **Router false declines.** The classifier sent in-scope questions to `out_of_scope`: 26 of 195 generated questions. Fixed; 0 afterwards.
2. **Runaway extract.** Some extract calls generated until timeout. Fixed with a token cap, a timeout, and no retry after a `length` stop. The earlier "extract failures: 0" was blind: `extract_error` was missing from the LangGraph state schema and was silently dropped. Added to `AgentState`.
3. **About 2 s of overhead per Ollama call.** Resolving `localhost` cost 2.35 s versus 0.31 s for the same call at `127.0.0.1`. Switching the base URL cut p50 from 9.5 s to 3.4 s, p95 from 13.9 s to 7.7 s, with identical tokens, cost and quality counters. The IPv6-first explanation is my inference; the measured fact is the 2.35 s vs 0.31 s.
4. **256 empty Qdrant payloads** after an unclean Docker shutdown. Found with a client-side scroll (the server-side empty-payload filter missed them) and fixed by re-indexing. The baseline was built on the repaired index.

# Evaluation

- **Golden set:** 102 pairs (54 narrative, 28 numeric, 14 comparison, 6 unanswerable), generated from filing passages and reviewed by hand.
- **Determinism:** the pipeline is deterministic on a fixed index (seed 42): pass 1 and pass 2 gave 102/102 identical answers. Repeat passes therefore measure latency only; quality uncertainty comes from a paired bootstrap over items.
- **Judge:** the answer is split into sentences in code and the model only labels each as supported or not. Unanswerable items and declines skip the judge. Judge-free scores back it up: numeric match, numbers grounded in context, retrieval recall.
- **Judge validation:** a random audit of 8 items found 7 judged correctly. Known failure modes: numbers drawn from tables, abstentions, framing sentences in comparison answers. The latter two were patched. The judge is deterministic, so identical answers get identical scores and these errors cancel in the paired comparison, but absolute scores are conservative.
- **Retrieval is the quality ceiling.** Recall is 0.73 and correctness tracks it. An offline analysis showed cutting `top_k_rerank` from 5 to 3 would lose about 7 points of all-gold-in-context, so that optimisation was rejected on data. Comparison questions are the weakest: all gold passages reach the context for only 21% of them at k=5.

# Caveats

- Costs are notional; real cost is zero.
- The variant changes two things that cannot be separated: the extract stage is removed, and the synthesis prompt no longer mentions extracted facts. The second is mechanically required.
- **Answer length confound.** The variant's answers are 37% longer (71.8 to 98.4 words): narrative +45%, comparison +32%, numeric unchanged (18.2 to 18.3). Correctness rewards covering reference facts, so the narrative gain (+0.110) cannot be separated from length, and I do not claim a quality improvement. Numeric items, where length did not change, show +0.036 [+0.000, +0.089]. Faithfulness, which penalises unsupported claims and so should fall if longer answers were padded, rose slightly. Correlation between change in length and change in correctness: CORR_PLACEHOLDER.
- **Scores on items where the gold passage never reached the context (recall 0) swing in both directions** (for example gold-049 scored 1.0 in the baseline on an answer about cash flow where the reference is about cost reduction, a judge false positive; gold-020 and gold-049 are two of the three largest drops). These items add noise to both runs.
- One judge (a small local model), one scored pass per variant, 102 items.
- Corpus is 49 of 50 intended companies (XOM missing). WFC's filing is thin (annual report incorporated by reference). Five filings were indexed as full documents rather than by item.
- Jan fiscal-year-end companies have fiscal-year labelling quirks.
- The Qdrant image was `latest`; pin it. Re-indexing changes the ANN graph, so any re-index requires re-running the baseline.

# Next

1. Keep extraction only for comparison questions (route-conditional) and re-test. This would be a second change, so it needs its own before/after.
2. Context compaction before synthesis, now the dominant cost.
3. Improve comparison retrieval (per-company retrieval, then merge) since recall caps quality there.
4. Regression gate in CI: run the golden set through LangFuse experiments and fail if faithfulness or correctness drops past the margin.

# Reproduce

```powershell
docker compose up -d
secrag-download; secrag-index
python scripts\push_prompts.py                 # prompt v1, label production
python -m secrag.evals.run_golden --golden experiments\evals\golden\golden_v3_reviewed.jsonl --dataset sec-10k-golden --variant golden-baseline --pass-n 1
python -m secrag.evals.judge experiments/golden-baseline/golden_pass1.jsonl

python scripts\push_candidate.py               # prompt v2, label candidate
$env:USE_EXTRACT = "false"; $env:SYNTH_PROMPT_LABEL = "candidate"
python -m secrag.evals.run_golden --golden experiments\evals\golden\golden_v3_reviewed.jsonl --dataset sec-10k-golden --variant opt-no-extract --pass-n 1
Remove-Item Env:USE_EXTRACT, Env:SYNTH_PROMPT_LABEL
python -m secrag.evals.judge experiments/opt-no-extract/golden_pass1.jsonl
python scripts\compare_variants.py experiments/golden-baseline/golden_pass1_scored.jsonl experiments/opt-no-extract/golden_pass1_scored.jsonl
python scripts\variant_checks.py experiments/golden-baseline/golden_pass1_scored.jsonl experiments/opt-no-extract/golden_pass1_scored.jsonl
```

# Screenshots
## Tracing view
![Tracing view](docs/tracing.png)

## Prompt versions
![Prompt versions](docs/prompt_versions.png)

## Latency summary, baseline vs no-extract
![Latency summary, baseline vs no-extract](docs/dataset_runs.png)

## Per-generation prompt versions and cost
![Per-generation prompt versions and cost](docs/dashboard_cost.png)

## Human review export
![Human review export](docs/human_review.png)

## Chunks per ticker
![Chunks per ticker](docs/chunks_example.png)
