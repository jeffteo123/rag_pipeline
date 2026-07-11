"""The RAG graph, built with LangGraph.

Flow:  retrieve  ->  generate

`retrieve` pulls the top-k chunks from the gold vector store; `generate` stuffs
them into a grounded, citation-aware prompt and calls the open-source LLM.

The prompt and retrieval helpers are also exported so the API's streaming
endpoint can reuse the exact same logic without re-implementing it.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from rag_pipeline.rag.models import get_llm
from rag_pipeline.rag.vectorstore import get_retriever

SYSTEM_PROMPT = (
    "You are a meticulous financial-analysis assistant. Answer the user's "
    "question using ONLY the context extracted from the financial documents "
    "below. The context comes from PDFs such as annual reports, 10-Ks and "
    "earnings releases.\n\n"
    "Rules:\n"
    "- If the answer is not in the context, say you cannot find it in the "
    "provided documents. Do not invent figures.\n"
    "- Cite the source and page for every figure or claim, like "
    "[source.pdf p.12].\n"
    "- Preserve units and currencies exactly as written.\n"
    "- Be concise and precise; prefer bullet points for multiple figures."
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Question:\n{question}\n\nContext:\n{context}"),
    ]
)


def format_context(docs: list[Document]) -> str:
    """Render retrieved chunks into a numbered, citation-friendly context block."""
    blocks = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        blocks.append(f"[{i}] ({src} p.{page})\n{d.page_content}")
    return "\n\n".join(blocks) if blocks else "(no documents retrieved)"


def build_prompt_messages(question: str, docs: list[Document]):
    return PROMPT.format_messages(question=question, context=format_context(docs))


# --------------------------------------------------------------------------- #
# LangGraph state + nodes
# --------------------------------------------------------------------------- #
class RAGState(TypedDict, total=False):
    question: str
    documents: list[Document]
    answer: str


def _retrieve_node(state: RAGState) -> RAGState:
    retriever = get_retriever()
    docs = retriever.invoke(state["question"])
    return {"documents": docs}


def _generate_node(state: RAGState) -> RAGState:
    messages = build_prompt_messages(state["question"], state.get("documents", []))
    response = get_llm().invoke(messages)
    return {"answer": response.content}


def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("generate", _generate_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


# Compiled once and reused (also gives LangSmith a stable run name).
RAG_GRAPH = build_graph()


def _sources(docs: list[Document]) -> list[dict[str, Any]]:
    seen = []
    for d in docs:
        seen.append(
            {
                "source": d.metadata.get("source", "unknown"),
                "page": d.metadata.get("page"),
                "chunk_id": d.metadata.get("chunk_id"),
                "snippet": d.page_content[:280],
            }
        )
    return seen


def answer_question(question: str) -> dict[str, Any]:
    """Run the full graph and return the answer plus source citations."""
    result = RAG_GRAPH.invoke({"question": question})
    docs = result.get("documents", [])
    return {
        "question": question,
        "answer": result.get("answer", ""),
        "sources": _sources(docs),
    }
