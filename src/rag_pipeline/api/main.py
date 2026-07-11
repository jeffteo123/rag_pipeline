"""FastAPI app: upload/ingest PDFs, list documents, and query the RAG pipeline."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from rag_pipeline.api.schemas import (
    DocumentInfo,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from rag_pipeline.config import get_settings
from rag_pipeline.medallion.pipeline import run_pipeline

app = FastAPI(
    title="Financial RAG Pipeline",
    description="Medallion-architecture RAG over financial PDFs (LangChain + LangGraph + Ollama).",
    version="0.1.0",
)

settings = get_settings()

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _list_documents() -> list[DocumentInfo]:
    docs: list[DocumentInfo] = []
    for path in sorted(settings.bronze_dir.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
            docs.append(
                DocumentInfo(
                    doc_id=rec["doc_id"],
                    source=rec["source"],
                    num_pages=rec["num_pages"],
                    ingested_at=rec["ingested_at"],
                )
            )
        except (json.JSONDecodeError, KeyError):
            continue
    return docs


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    reachable = False
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=2.0)
        reachable = resp.status_code == 200
    except httpx.HTTPError:
        reachable = False

    return HealthResponse(
        status="ok",
        llm_model=settings.llm_model,
        embed_model=settings.embed_model,
        ollama_base_url=settings.ollama_base_url,
        ollama_reachable=reachable,
        num_documents=len(_list_documents()),
    )


@app.get("/api/documents", response_model=list[DocumentInfo])
def documents() -> list[DocumentInfo]:
    return _list_documents()


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.upload_dir / Path(file.filename).name
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        summary = run_pipeline(dest)
    except Exception as exc:  # noqa: BLE001 - surface parsing/embedding errors to the client
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return IngestResponse(**summary)


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    from rag_pipeline.rag.graph import answer_question

    result = answer_question(req.question)
    return QueryResponse(**result)


@app.post("/api/query/stream")
async def query_stream(req: QueryRequest):
    """Stream the answer token-by-token via Server-Sent Events.

    Emits: one `sources` event, many `token` events, then a `done` event.
    """
    from rag_pipeline.rag.graph import (
        _sources,
        build_prompt_messages,
    )
    from rag_pipeline.rag.models import get_llm
    from rag_pipeline.rag.vectorstore import get_retriever

    docs = get_retriever().invoke(req.question)

    async def event_generator():
        yield {"event": "sources", "data": json.dumps(_sources(docs))}
        messages = build_prompt_messages(req.question, docs)
        for chunk in get_llm().stream(messages):
            text = chunk.content
            if text:
                yield {"event": "token", "data": json.dumps(text)}
        yield {"event": "done", "data": "{}"}

    return EventSourceResponse(event_generator())


def run() -> None:
    """Entry point for `uv run rag-api`."""
    import uvicorn

    uvicorn.run(
        "rag_pipeline.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    run()
