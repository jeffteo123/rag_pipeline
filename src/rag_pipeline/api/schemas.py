"""Pydantic request/response models for the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question.")


class Source(BaseModel):
    source: str
    page: int | None = None
    chunk_id: str | None = None
    snippet: str = ""


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]


class IngestResponse(BaseModel):
    doc_id: str
    source: str
    num_pages: int
    num_chunks: int
    indexed: int


class DocumentInfo(BaseModel):
    doc_id: str
    source: str
    num_pages: int
    ingested_at: str


class HealthResponse(BaseModel):
    status: str
    llm_model: str
    embed_model: str
    ollama_base_url: str
    ollama_reachable: bool
    num_documents: int
