from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    max_characters: int = 1800   # ~450 tokens, well inside bge-small's 512-token limit
    overlap_size: int = 300

    # LangFuse reads LANGFUSE_* from the environment itself; kept here for check_stack
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    ollama_base_url: str = "http://127.0.0.1:11434"
    qdrant_url: str = "http://localhost:6333"
    postgres_dsn: str = "postgresql://secrag:secrag@localhost:5432/secrag"

    synth_model: str = "qwen3:8b"
    classify_model: str = "qwen3:8b"
    judge_model: str = "llama3.1:8b"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"

    sec_user_agent: str = ""
    qdrant_collection: str = "sec_10k_chunks"

    ollama_think: bool | None = None    # None = don't send the flag
    synth_think: bool | None = False      # qwen3 supports it; set None for non-thinking models
    classify_think: bool | None = False
    extract_max_tokens: int = 1024
    synth_max_tokens: int = 1024
    classify_max_tokens: int = 128
    llm_timeout_s: float = 180.0      # normal calls take 3-10s; this is a generous ceiling
    num_ctx: int = 8192
    top_k_retrieve: int = 20
    top_k_rerank: int = 5

    use_extract: bool = True             # False = ablation: skip the extract stage
    synth_prompt_label: str = "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
