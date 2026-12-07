from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    sec_user_agent: str = "Your Name your.email@example.com"

    embed_model: str = "BAAI/bge-small-en-v1.5"
    rerank_model: str = "BAAI/bge-reranker-base"
    qdrant_url: str | None = None
    collection: str = "filings"

    chunk_words: int = 350
    chunk_overlap: int = 60

    llm_provider: str = "anthropic"  # anthropic | ollama
    llm_model: str = "claude-sonnet-5-5"
    ollama_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    anthropic_api_key: str | None = None
    llm_timeout_s: float = 60.0

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
