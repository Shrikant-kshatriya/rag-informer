"""Pydantic request and response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


DocType = Literal["rule", "policy", "procedure"]


class QueryRequest(BaseModel):
    """Input payload for POST /query."""

    question: str = Field(..., min_length=1, description="User question to answer.")
    doc_types: list[DocType] | None = Field(
        default=None,
        description="Optional manual doc_type filter override (skips LLM router).",
    )
    think: bool = Field(
        default=False,
        description="Enable generator reasoning mode (slower, higher accuracy on complex legal queries).",
    )
    use_reranker: bool = Field(
        default=False,
        description="Re-score retrieved child chunks with a Hugging Face Cross-Encoder.",
    )
    use_rag_fusion: bool = Field(
        default=False,
        description="Expand the query into multiple variants and fuse results with RRF.",
    )


class MatchedChildResponse(BaseModel):
    """Child chunk evidence that matched the query and pulled in its ParentChunk."""

    chunk_id: str
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_score: float
    rerank_score: float | None = None


class UsedChunkResponse(BaseModel):
    """ParentChunk returned as citation evidence alongside matched children."""

    parent_id: str
    doc_type: str
    source: str
    section: str
    score: float
    text: str
    matched_children: list[MatchedChildResponse] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Structured answer, LangGraph trace, and cited chunks from POST /query."""

    question: str
    intent: str
    doc_types: list[str]
    route_reason: str
    answer: str
    trace: list[str]
    used_chunks: list[UsedChunkResponse]


class DocIngestSummary(BaseModel):
    """Per-document chunk summary returned by POST /ingest."""

    doc_type: str
    source: str
    parents: int
    children: int
    max_parent_chars: int
    max_child_chars: int


class IngestResponse(BaseModel):
    """Summary returned after re-indexing docs/ into SQLite and ChromaDB."""

    status: str
    parents_count: int
    children_count: int
    documents: list[DocIngestSummary]


class HealthResponse(BaseModel):
    """System configuration and index readiness returned by GET /health."""

    status: str
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    sqlite_parents: int
    sqlite_children: int
    chroma_count: int
