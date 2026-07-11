"""Orchestrates the full bronze -> silver -> gold flow for a single PDF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_pipeline.config import Settings, get_settings
from rag_pipeline.medallion.bronze import ingest_bronze
from rag_pipeline.medallion.gold import build_gold
from rag_pipeline.medallion.silver import build_silver


def run_pipeline(pdf_path: str | Path, settings: Settings | None = None) -> dict[str, Any]:
    """Run a PDF through all three medallion layers and index it for retrieval."""
    settings = settings or get_settings()

    bronze = ingest_bronze(pdf_path, settings)
    silver = build_silver(bronze, settings)
    gold = build_gold(silver, settings)

    return {
        "doc_id": bronze["doc_id"],
        "source": bronze["source"],
        "num_pages": bronze["num_pages"],
        "num_chunks": silver["num_chunks"],
        "indexed": gold["indexed"],
    }
