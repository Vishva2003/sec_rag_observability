"""Week 1 sanity check: GPU, Ollama, Qdrant, Postgres, LangFuse auth.
Run: python scripts/check_stack.py
"""
import sys
import httpx
from dotenv import load_dotenv

load_dotenv()
from secrag.config import get_settings  # noqa: E402

s = get_settings()
ok = True


def report(name: str, passed: bool, detail: str = "") -> None:
    global ok
    ok &= passed
    print(f"[{'OK' if passed else 'FAIL'}] {name} {detail}")


# GPU
try:
    import torch
    has = torch.cuda.is_available()
    report("CUDA", has, torch.cuda.get_device_name(0) if has else
           "-> install a CUDA build of torch (e.g. --index-url https://download.pytorch.org/whl/cu124)")
except Exception as e:
    report("CUDA", False, str(e))

# Ollama
try:
    tags = httpx.get(f"{s.ollama_base_url}/api/tags", timeout=5).json()
    have = {m["name"] for m in tags.get("models", [])}
    for m in {s.synth_model, s.classify_model, s.judge_model}:
        report(f"Ollama model {m}", any(h.startswith(m) for h in have),
               "" if any(h.startswith(m) for h in have) else f"-> ollama pull {m}")
except Exception as e:
    report("Ollama", False, str(e))

# Qdrant
try:
    r = httpx.get(s.qdrant_url, timeout=5)
    report("Qdrant", r.status_code == 200, r.text[:80])
except Exception as e:
    report("Qdrant", False, f"{e} -> docker compose up -d")

# Postgres
try:
    import psycopg
    with psycopg.connect(s.postgres_dsn, connect_timeout=5) as conn:
        conn.execute("select 1")
    report("Postgres", True)
except Exception as e:
    report("Postgres", False, str(e))

# LangFuse
try:
    from langfuse import Langfuse
    report("LangFuse auth", bool(Langfuse().auth_check()), s.langfuse_host)
except Exception as e:
    report("LangFuse auth", False, str(e))

sys.exit(0 if ok else 1)
