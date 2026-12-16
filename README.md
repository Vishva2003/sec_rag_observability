# secrag: observability-driven optimisation of a RAG agent

LangGraph agent (classify -> retrieve -> rerank -> extract -> synthesise) over 50 SEC 10-Ks,
fully instrumented with LangFuse. Traces are used to find and fix a real cost/latency problem.

> Results (filled in Week 4): see `experiments/` and the table below.

| Metric | Baseline | Optimised | Delta |
|---|---|---|---|
| Cost / query | | | |
| p50 latency | | | |
| p95 latency | | | |
| Faithfulness | | | |

## Setup (Windows)
```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
copy .env.example .env      # fill in LangFuse keys + SEC_USER_AGENT
docker compose up -d
ollama pull qwen2.5:7b; ollama pull llama3.1:8b
python scripts/check_stack.py
```

## Layout
- `src/secrag/ingest` - EDGAR download, Docling parsing, chunking, embedding into Qdrant
- `src/secrag/retrieval` - Qdrant search + cross-encoder rerank (`@observe` spans)
- `src/secrag/agent` - LangGraph graph, nodes, state
- `src/secrag/observability` - LangFuse setup, pricing config, scoring helpers
- `src/secrag/evals` - golden dataset, LLM-as-judge, score attachment
- `src/secrag/api` - FastAPI service
- `experiments/baseline|optimised` - exported trace stats for before/after
