"""Bronze layer: raw ingestion.

Extracts text page-by-page from a source PDF *exactly as parsed* (no cleaning)
and persists it as JSON alongside provenance metadata. This is the immutable
"landing zone" — everything downstream is derived and reproducible from here.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from rag_pipeline.config import Settings, get_settings


def _file_hash(path: Path) -> str:
    """Stable content hash used as the document id (dedupes re-uploads)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def ingest_bronze(pdf_path: str | Path, settings: Settings | None = None) -> dict[str, Any]:
    """Parse a PDF into the bronze layer.

    Returns the bronze record (also written to `data/bronze/<doc_id>.json`).
    """
    settings = settings or get_settings()
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc_id = _file_hash(pdf_path)
    reader = PdfReader(str(pdf_path))

    pages: list[dict[str, Any]] = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page": i + 1, "text": text})

    pdf_meta = reader.metadata or {}
    record: dict[str, Any] = {
        "doc_id": doc_id,
        "source": pdf_path.name,
        "source_path": str(pdf_path.resolve()),
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "num_pages": len(pages),
        "pdf_title": str(pdf_meta.get("/Title", "") or ""),
        "pdf_author": str(pdf_meta.get("/Author", "") or ""),
        "pages": pages,
    }

    settings.bronze_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.bronze_dir / f"{doc_id}.json"
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    return record


def load_bronze(doc_id: str, settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    path = settings.bronze_dir / f"{doc_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))
