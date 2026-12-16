from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LangFuse reads LANGFUSE_* from the environment itself; kept here for check_stack
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    ollama_base_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    postgres_dsn: str = "postgresql://secrag:secrag@localhost:5432/secrag"

    synth_model: str = "qwen3.5-64k:latest"
    classify_model: str = "gemma4-64k:latest"
    judge_model: str = "llama3.1:8b"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"

    sec_user_agent: str = "Vishva MV vishvavishva587@gmail.com"
    qdrant_collection: str = "sec_10k_chunks"


@lru_cache
def get_settings() -> Settings:
    return Settings()
