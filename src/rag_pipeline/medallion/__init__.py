"""Medallion architecture: bronze (raw) -> silver (cleaned/chunked) -> gold (embedded)."""

from rag_pipeline.medallion.bronze import ingest_bronze
from rag_pipeline.medallion.silver import build_silver
from rag_pipeline.medallion.gold import build_gold
from rag_pipeline.medallion.pipeline import run_pipeline

__all__ = ["ingest_bronze", "build_silver", "build_gold", "run_pipeline"]
