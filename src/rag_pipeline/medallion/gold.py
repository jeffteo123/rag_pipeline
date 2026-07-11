"""Gold layer: embed + index.

Takes a silver record and upserts its chunks into the persistent Chroma vector
store. Chunk ids are deterministic (`doc_id:page:idx`) so re-ingesting the same
document overwrites rather than duplicates.
"""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document

from rag_pipeline.config import Settings, get_settings
from rag_pipeline.rag.vectorstore import get_vectorstore


def build_gold(silver: dict[str, Any], settings: Settings | None = None) -> dict[str, Any]:
    """Embed silver chunks and index them in the gold vector store."""
    settings = settings or get_settings()
    store = get_vectorstore()

    chunks = silver["chunks"]
    if not chunks:
        return {"doc_id": silver["doc_id"], "indexed": 0}

    ids = [c["chunk_id"] for c in chunks]
    documents = [Document(page_content=c["text"], metadata=c["metadata"]) for c in chunks]

    # Deterministic ids -> idempotent upsert (Chroma overwrites matching ids).
    store.add_documents(documents=documents, ids=ids)

    return {"doc_id": silver["doc_id"], "source": silver["source"], "indexed": len(ids)}
