"""Central configuration for the RAG pipeline.

Values can be overridden via environment variables or a `.env` file
(see `.env.example`). All paths default to a `data/` tree at the repo root.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root = three levels up from this file: src/rag_pipeline/config.py -> repo
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_",
        extra="ignore",
    )

    # --- Ollama (open-source LLM + embeddings) ---
    ollama_base_url: str = Field(default="http://localhost:11434")
    llm_model: str = Field(default="llama3.1:8b")
    embed_model: str = Field(default="nomic-embed-text")
    llm_temperature: float = Field(default=0.1)

    # --- Medallion data layers ---
    data_dir: Path = Field(default=REPO_ROOT / "data")

    # --- Chunking (silver layer) ---
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=150)

    # --- Retrieval (gold layer) ---
    collection_name: str = Field(default="financial_docs")
    retrieval_k: int = Field(default=4)

    # --- LangSmith tracing (optional) ---
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: str | None = Field(default=None)
    langsmith_project: str = Field(default="rag-financial-pdfs")
    langsmith_endpoint: str = Field(default="https://api.smith.langchain.com")

    # --- API server ---
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000)
    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")

    # ---- Derived paths ----
    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def bronze_dir(self) -> Path:
        return self.data_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.data_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.data_dir / "gold"

    @property
    def chroma_dir(self) -> Path:
        return self.gold_dir / "chroma"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        """Create the medallion directory tree if missing."""
        for path in (
            self.upload_dir,
            self.bronze_dir,
            self.silver_dir,
            self.gold_dir,
            self.chroma_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def apply_langsmith_env(self) -> None:
        """Export LangSmith env vars so LangChain/LangGraph auto-trace."""
        import os

        if self.langsmith_tracing and self.langsmith_api_key:
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key
            os.environ["LANGSMITH_PROJECT"] = self.langsmith_project
            os.environ["LANGSMITH_ENDPOINT"] = self.langsmith_endpoint


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    settings.apply_langsmith_env()
    return settings
