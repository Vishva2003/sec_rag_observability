# Roadmap: rebuild this project from scratch

A step-by-step path to recreate "Observability-driven optimisation of a multi-step RAG agent": a LangGraph agent over SEC 10-K filings, fully traced in LangFuse, with one measured optimisation.

The point is not the agent. The point is the **evidence loop**: instrument, measure, diagnose, change one thing, re-measure against a gate you fixed in advance. Every phase below ends with an exit check. Do not move on until it passes.

Time estimates are rough and assume the hardware below. Most of the wall-clock time is waiting for the GPU.

## What you need

| Item | Requirement |
|---|---|
| GPU | NVIDIA, 16 GB VRAM (7-8B models at 8k context) |
| OS | Windows, macOS or Linux; commands below show PowerShell |
| Python | 3.11 or newer, in a virtual environment |
| Services | Docker (Qdrant, Postgres), Ollama |
| Accounts | LangFuse Cloud free tier (50k units per month) |
| SEC access | A contact string for EDGAR (see Phase 1) |
| Spend | None. Costs in the dashboards are notional |

**Things that leave your machine:** traces sent to LangFuse Cloud. SEC filings are public, so this is fine here. Do not reuse this setup for confidential documents without self-hosting LangFuse.

**Secrets:** keep LangFuse keys and your SEC contact string in `.env`, gitignored. Commit a `.env.example` with variable names only.

## Suggested layout

```
sec_rag_observability/
  src/secrag/
    config.py            settings (pydantic-settings; env vars beat .env beat defaults)
    ingest/              download, parse, section split, chunk, tables, index
    retrieval/           search.py, rerank.py
    agent/               graph.py, llm.py, schemas.py, prompts.py, prompt_store.py
    evals/               golden.py, review.py, upload_dataset.py, run_golden.py, judge.py
    run.py               question harness
  scripts/               analysis and comparison scripts
  experiments/           one folder per variant, one jsonl per pass
  docker-compose.yml     Qdrant, Postgres (pin image versions)
  .env / .env.example
```

---

## Phase 0: Environment (1 hour)

1. Create the venv and install the project in editable mode (`pip install -e .`) so `secrag-*` commands work.
2. Install Ollama. Pull your generator model and judge model. Use **two different model families** (generator and judge) so the judge is not grading its own style.
3. `docker compose up -d` for Qdrant and Postgres. **Pin the image tags**; do not use `latest`.
4. Write `config.py` with every model name, token cap, timeout, `top_k` and URL as a setting.

**Use `127.0.0.1`, not `localhost`, for the Ollama URL.** On Windows, `localhost` added about 2 s per call in this project. Check with a probe script that times the same call both ways.

**Exit check:** a script that pings Ollama, Qdrant, Postgres and LangFuse and prints OK for each.

## Phase 1: Corpus (2 to 3 hours)

1. Write an EDGAR downloader for about 50 large companies' latest 10-K. EDGAR requires a descriptive User-Agent with a contact address; read it from `SEC_USER_AGENT` in `.env`.
2. Write a manifest (`manifest.jsonl`: ticker, company, fiscal year, path). Check coverage against your target list. One company was missing here, and it is better to know than to assume.
3. Parse the filings, split them into Items (1A, 7, 8, ...), and chunk by structure rather than fixed windows. Keep tables as their own chunks.
4. Embed and upsert to Qdrant with **deterministic point ids** (for example uuid5 of ticker, year, chunk index) so re-indexing is idempotent.

**Pitfalls seen:** section splitting that kept only the longest span; filings that incorporate the annual report by reference (very little text); filings where the Item structure could not be detected and had to be indexed whole.

**Exit check:** a client-side scroll over the whole collection reports zero points without a `ticker` payload. A server-side "empty payload" filter will miss points whose payload is entirely absent.

## Phase 2: Minimal RAG (1 hour)

Retrieve top 20 with a ticker filter, rerank with a cross-encoder, answer with citations. No agent, no tracing yet.

**Exit check:** 5 hand-written questions with sensible, cited answers, including one numeric lookup and one two-company comparison.

## Phase 3: The agent (3 hours)

Build the LangGraph graph: classify, then either decline or retrieve, rerank, extract, synthesise.

- Classification returns a validated route (question type and tickers). Filter tickers against the manifest.
- Extract returns Pydantic-validated JSON facts. Give it a token cap, a timeout, and no retry after a `length` stop.
- Synthesise gets the facts and the excerpts.
- **Every key a node returns must exist in the state TypedDict.** LangGraph silently drops unknown keys. Here, a missing `extract_error` field hid extract failures for a long time.
- Use a fixed seed and temperature 0 so runs are deterministic. This changes how you do statistics later.

**Exit checks:**
- Run 200 generated questions through a harness (`python -m secrag.run --n 200 --variant X`).
- Zero errors, and false declines (in-scope questions routed to out-of-scope) near zero. The first classifier here declined 26 of 195.
- Per-question latency and token counts are recorded to a jsonl.

## Phase 4: Instrument with LangFuse (3 hours)

Pin the SDK version and read its source or docs for your version; tutorials for older versions use APIs that no longer exist. This project used SDK 5.3.0, where session and tag attributes are set with `propagate_attributes(...)` and there is no `update_current_trace`.

1. One trace per question. Spans for retrieve, rerank and each graph node.
2. Wrap the Ollama call as a **generation** (`observe(..., as_type="generation")`) and record model, token counts and Ollama's load, prompt-eval and eval durations in metadata.
3. Configure per-model prices so the cost dashboard is computed, not blank.
4. Group harness runs into sessions and tag them with a variant name.
5. Do not pass large objects (such as a prompt client) as arguments of a traced function; the decorator records arguments as the input. Use a closure.

**Exit check:** open one trace and see classify, retrieve, rerank, extract and synthesise with times, tokens and cost on the generations.

**Watch your quota.** Note observations per trace, multiply by planned runs, and check the billing page before long runs.

## Phase 5: Baseline diagnosis (2 hours)

Write a script that fetches observations through the API and prints per-stage latency (mean, p50, p95, share of trace) and per-LLM-call tokens and notional cost, plus the composition of the slowest 5%.

Do this **before** deciding what to optimise. Your expectation is a hypothesis. Here, the expected culprits (synthesis for cost, retrieval and rerank for latency) were wrong: the extract stage was the largest share of both.

**Exit check:** a table of stage shares you can defend, from at least 100 traces.

If one stage has a constant cost that does not scale with compute (here classify took about 2.3 s for 0.3 s of work), investigate the infrastructure before you optimise the model.

## Phase 6: Golden dataset (4 hours, mostly review)

1. Generate about 100 Q/A pairs from real passages, with the source chunk id attached. Mix types: narrative, numeric, comparison, and a few unanswerable (the correct answer is "the filings do not contain this").
2. **Review them by hand.** Fix or drop bad items. This is the slowest step and the one that makes the project credible.
3. Upload them to a LangFuse Dataset. Keep the reviewed file as the source of truth.
4. Write a runner that executes the agent over the dataset, in a stable order, recording the answer, route, context chunks and trace id for each item.

**Exit check:** the same dataset runs twice and gives identical answers (determinism). If not, find out why before continuing.

## Phase 7: Evaluation (6 hours, including iterations)

Build the judge, then **validate it before trusting it**.

- Split the answer into sentences in code; ask the judge only "is this sentence supported by the context?" per sentence. Asking an 8B model to extract its own claims produced padding and invented claims.
- Score correctness against the reference by facts covered. Score relevance separately.
- Skip the judge for declines and score them directly.
- Add **judge-free metrics**: numeric match against the reference, numbers in the answer present in the context, retrieval recall (the gold chunk appears in the context), false-decline rate.
- Tell the judge the current date if your corpus is newer than its training data; otherwise it calls real recent dates "in the future".
- Audit: read at least 8 random items and a list of the lowest scores. Write down the judge's known failure modes and patch what is cheap to patch. Here: table-sourced numbers, abstentions scored as unsupported, framing sentences ("In summary...") scored as unsupported.
- Attach every score to its trace with a stable score id so re-scoring overwrites instead of duplicating.

**Exit check:** a per-type table (narrative, numeric, comparison, unanswerable) and a README line such as "judge right on k of 8 random items".

Freeze the judge version. **Re-score the baseline with the final judge** before comparing anything.

## Phase 8: Prompt management (1 hour)

Push each prompt to LangFuse as version 1 with label `production`, using `{{var}}` placeholders. Load them at run time by label, and link them to the generation so traces show prompt name and version. Fail loudly if a prompt is missing; do not silently fall back.

**Exit check:** fetch observations through the API and confirm each LLM generation reports the right prompt name and version.

## Phase 9: Pick one optimisation and fix the gate (1 hour of thinking, before any run)

1. Choose from the diagnosis, not from a template. Reject candidates with data where possible (here, an offline analysis of gold-chunk rank showed cutting `top_k` from 5 to 3 would lose about 7 points).
2. **Write down the gate before running the variant.** Example used here: the lower bound of the paired-bootstrap 95% CI of the per-item difference must exceed -0.03 for both correctness and faithfulness. Report per-type results even if you do not gate on them.
3. Define the variant as one switch (an environment variable or config flag) so the baseline path is unchanged.

**Exit check:** with the flag off, the new code gives answers identical to the baseline on a small slice (10 of 10 identical).

## Phase 10: Run the experiment (3 hours, mostly waiting)

1. Baseline: 3 passes (latency repeats; quality is deterministic so one judged pass is enough).
2. Variant: 3 passes with its own variant name, then judge pass 1 only.
3. Compare with a paired bootstrap over items (not over repeat runs). Print baseline, variant, difference, 95% CI and pass or fail for each gated metric.
4. Report latency p50, p95 and mean, tokens and notional cost per trace.
5. **Clear the environment variables afterwards.** They override `.env`, and a forgotten one turns every later run into the variant.

## Phase 11: Check for confounds before you write it up (1 hour)

- Did answer length change? Longer answers can score higher on "facts covered".
- Did any question type get worse even though the overall gate passed? Look at the largest per-item drops and ask whether the gold passage was in context.
- Did two things change at once (for example a stage removed and a prompt reworded)? Say so.
- Are the large swings on items where retrieval failed? Those add noise to both runs.

Claim what the data supports: "non-inferior" is not "better".

## Phase 12: README and evidence (3 hours)

Include: the result table with before and after numbers, the gate you fixed in advance, the per-type table, the diagnosis table, problems found and fixed, evaluation method and its limits, caveats, how to reproduce, and screenshots (cost dashboard, latency dashboard, dataset run comparison, prompt versions).

State plainly: notional cost, small local judge, one scored pass, corpus gaps, and anything that did not hold up.

Never put numbers in a README or on a resume before you have measured them.

---

## Checklist of lessons (what cost the most time here)

| Lesson | Cost if ignored |
|---|---|
| Use `127.0.0.1` for Ollama on Windows | About 2 s per LLM call, p50 9.5 s instead of 3.4 s |
| State keys must exist in the LangGraph TypedDict | Failures invisible for weeks |
| Token caps, timeouts and no retry on a `length` stop | Runaway generations hung runs |
| Validate the classifier with false-decline rate | 13% of questions wrongly declined |
| Client-side payload scan of Qdrant | 256 empty points, crashes in retrieval |
| Pin Docker image tags | Silent changes between runs |
| Code-side sentence splitting for the judge | Padded and invented "claims" |
| Re-score baseline with the final judge | Incomparable baselines |
| Fix the gate before the variant run | Post-hoc threshold shopping |
| Paired bootstrap over items | Fake precision from repeat passes of a deterministic system |
| Check answer length and per-type regressions | Overclaiming quality gains |

## Stretch goals

- Route-conditional extraction (keep it for comparison questions only) with its own before and after.
- Context compaction before synthesis.
- Per-company retrieval merged for comparison questions.
- A CI gate that runs the golden set through LangFuse experiments and fails on regression.
- Self-hosted LangFuse (Docker Compose) for confidential corpora.
- Local versus frontier-API comparison on the same traces, treated as an experiment and flagged as spend.