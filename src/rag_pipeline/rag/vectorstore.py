"""Gold-layer vector store: a persistent Chroma collection over Ollama embeddings."""

from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma

from rag_pipeline.config import get_settings
from rag_pipeline.rag.models import get_embeddings


@lru_cache
def get_vectorstore() -> Chroma:
    s = get_settings()
    s.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=s.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(s.chroma_dir),
    )


def get_retriever(k: int | None = None):
    s = get_settings()
    return get_vectorstore().as_retriever(search_kwargs={"k": k or s.retrieval_k})
