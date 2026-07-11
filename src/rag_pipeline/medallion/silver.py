"""Silver layer: clean + chunk.

Takes a bronze record, normalizes the raw text (whitespace, de-hyphenation,
page-number noise) and splits it into overlapping, retrieval-sized chunks with
provenance metadata. Financial PDFs are dense with tables and footnotes, so we
keep chunks moderately large with overlap to preserve context across breaks.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_pipeline.config import Settings, get_settings


def _clean_text(text: str) -> str:
    # Join words split across line breaks by hyphenation: "reve-\nnue" -> "revenue"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse intra-line runs of spaces/tabs.
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines to a paragraph break.
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Drop lines that are just a bare page number.
    lines = [ln for ln in text.splitlines() if not re.fullmatch(r"\s*\d{1,4}\s*", ln)]
    return "\n".join(lines).strip()


def build_silver(bronze: dict[str, Any], settings: Settings | None = None) -> dict[str, Any]:
    """Clean and chunk a bronze record into the silver layer."""
    settings = settings or get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    doc_id = bronze["doc_id"]
    source = bronze["source"]
    chunks: list[dict[str, Any]] = []

    for page in bronze["pages"]:
        cleaned = _clean_text(page["text"])
        if not cleaned:
            continue
        for local_idx, piece in enumerate(splitter.split_text(cleaned)):
            piece = piece.strip()
            if len(piece) < 30:  # skip tiny fragments (stray headers etc.)
                continue
            chunk_id = f"{doc_id}:{page['page']}:{local_idx}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "text": piece,
                    "metadata": {
                        "doc_id": doc_id,
                        "source": source,
                        "page": page["page"],
                        "chunk_id": chunk_id,
                    },
                }
            )

    record = {
        "doc_id": doc_id,
        "source": source,
        "num_chunks": len(chunks),
        "chunks": chunks,
    }

    settings.silver_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.silver_dir / f"{doc_id}.json"
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    return record


def load_silver(doc_id: str, settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    path = settings.silver_dir / f"{doc_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))
