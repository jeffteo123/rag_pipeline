"""Command-line ingestion: run PDFs through the medallion pipeline.

Usage:
    uv run rag-ingest path/to/report.pdf [more.pdf ...]
    uv run rag-ingest data/uploads/*.pdf
    uv run rag-ingest --query "What was FY24 revenue?"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_pipeline.config import get_settings
from rag_pipeline.medallion.pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest financial PDFs into the RAG store.")
    parser.add_argument("pdfs", nargs="*", help="PDF file paths to ingest.")
    parser.add_argument("--query", "-q", help="Ask a question after ingestion (quick test).")
    args = parser.parse_args(argv)

    get_settings()  # creates the data/ tree

    for raw in args.pdfs:
        path = Path(raw)
        if not path.exists():
            print(f"  ! skipping missing file: {path}", file=sys.stderr)
            continue
        print(f"-> ingesting {path.name} ...")
        summary = run_pipeline(path)
        print(
            f"   done: {summary['num_pages']} pages -> "
            f"{summary['num_chunks']} chunks -> {summary['indexed']} indexed "
            f"(doc_id={summary['doc_id']})"
        )

    if args.query:
        # Imported lazily so plain ingestion doesn't spin up the LLM client.
        from rag_pipeline.rag.graph import answer_question

        print(f"\nQ: {args.query}")
        result = answer_question(args.query)
        print(f"\nA: {result['answer']}\n")
        print("Sources:")
        for s in result["sources"]:
            print(f"  - {s['source']} p.{s['page']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
