# Financial RAG Pipeline (Medallion Architecture)

A retrieval-augmented-generation pipeline for **financial PDFs** (annual reports,
10-Ks, earnings releases) built on a **medallion data architecture** and a fully
**open-source** LLM stack.

- **LangChain** — document loading, splitting, embeddings, vector store
- **LangGraph** — the `retrieve → generate` RAG graph
- **LangSmith** — optional end-to-end tracing
- **Ollama** — open-source LLM (`llama3.1:8b`) + embeddings (`nomic-embed-text`), fully local
- **Chroma** — persistent vector store
- **FastAPI** — backend API (upload, ingest, query, streaming)
- **React + Vite** — chat frontend with PDF upload and source citations

## Medallion architecture

Every PDF flows through three reproducible layers under `data/`:

| Layer | Location | What it holds |
|-------|----------|---------------|
| 🥉 **Bronze** | `data/bronze/*.json` | Raw text extracted page-by-page, plus provenance (source, page, hash, timestamp). Immutable landing zone. |
| 🥈 **Silver** | `data/silver/*.json` | Cleaned + chunked text with metadata (overlapping, retrieval-sized chunks). |
| 🥇 **Gold** | `data/gold/chroma` | Embedded chunks indexed in a persistent Chroma vector store, ready for retrieval. |

```
PDF ──► bronze.py ──► silver.py ──► gold.py ──► Chroma
        (extract)     (clean+chunk)  (embed)      │
                                                   ▼
        question ──► LangGraph: retrieve ──► generate ──► answer + citations
```

## Prerequisites

1. **[uv](https://docs.astral.sh/uv/)** (already present) — Python packaging
2. **[Node.js](https://nodejs.org/) 18+** — for the React frontend
3. **[Ollama](https://ollama.com/download)** — runs the open-source models locally

### Install & start Ollama

```bash
# after installing Ollama, pull the two models:
ollama pull llama3.1:8b        # the LLM (~4.7 GB)
ollama pull nomic-embed-text   # the embedding model (~275 MB)

# Ollama usually runs as a service; if not:
ollama serve
```

> Lower on RAM? Set `RAG_LLM_MODEL=qwen2.5:3b` (or `llama3.2:3b`) in `.env`
> and `ollama pull qwen2.5:3b`.

## Setup

```bash
# 1. Python backend
uv sync

# 2. Frontend
cd frontend && npm install && cd ..

# 3. (optional) configuration
cp .env.example .env   # then edit if you want to change models / enable LangSmith
```

## Usage

### Option A — CLI ingestion (quick test)

```bash
# ingest one or more PDFs and optionally ask a question
uv run rag-ingest path/to/annual-report.pdf --query "What was FY2024 revenue?"
```

### Option B — full app (backend + frontend)

Open two terminals:

```bash
# terminal 1 — API on http://127.0.0.1:8000  (docs at /docs)
uv run rag-api

# terminal 2 — UI on http://localhost:5173
cd frontend && npm run dev
```

Then open **http://localhost:5173**, upload a financial PDF from the sidebar,
and start asking questions. Answers stream token-by-token with source
citations (`[report.pdf p.12]`).

## API endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/api/health` | Status + whether Ollama is reachable |
| `GET`  | `/api/documents` | List ingested documents |
| `POST` | `/api/ingest` | Upload a PDF (multipart) → runs bronze→silver→gold |
| `POST` | `/api/query` | Ask a question → answer + sources (JSON) |
| `POST` | `/api/query/stream` | Ask a question → SSE token stream |

## Enable LangSmith tracing (optional)

Set these in `.env`, then every retrieve/generate run is traced:

```
RAG_LANGSMITH_TRACING=true
RAG_LANGSMITH_API_KEY=ls__your_key_here
RAG_LANGSMITH_PROJECT=rag-financial-pdfs
```

## Project layout

```
src/rag_pipeline/
  config.py              # pydantic-settings config (RAG_* env vars)
  cli.py                 # `rag-ingest` command
  medallion/
    bronze.py            # PDF → raw JSON
    silver.py            # clean + chunk
    gold.py              # embed + index into Chroma
    pipeline.py          # orchestrates bronze→silver→gold
  rag/
    models.py            # Ollama LLM + embeddings factories
    vectorstore.py       # persistent Chroma store / retriever
    graph.py             # LangGraph retrieve→generate graph
  api/
    main.py              # FastAPI app (`rag-api`)
    schemas.py           # request/response models
frontend/                # React + Vite chat UI
data/                    # bronze / silver / gold layers (generated)
```

## Notes on financial documents

- Chunking keeps ~1000-char overlapping windows to preserve context across
  tables and footnotes; tune `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` in `.env`.
- The system prompt forbids inventing figures and requires per-figure citations
  — important for financial accuracy.
- Scanned/image-only PDFs won't extract text (no OCR). Use text-based PDFs, or
  add an OCR step in the bronze layer.
