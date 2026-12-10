"""Graph state and structured-output schemas for the RAG LangGraph agent."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

from rag_informer.retrieval.hybrid_retriever import RetrievedParent


IntentType = Literal["rule", "policy", "procedure", "multi", "out_of_scope"]
DocType = Literal["rule", "policy", "procedure"]


class RouteDecision(BaseModel):
    """Structured classification produced by the intent_router node."""

    intent: IntentType = Field(
        description=(
            "Best category for the query: 'rule', 'policy', 'procedure', "
            "'multi' (spans 2+ document types), or 'out_of_scope' (unrelated topic)."
        )
    )
    doc_types: list[DocType] = Field(
        default_factory=list,
        description=(
            "Document types to search. Empty only when intent is 'out_of_scope'. "
            "For 'multi', include all relevant types (2 or 3)."
        ),
    )
    reason: str = Field(
        description="One concise sentence explaining why this route was chosen."
    )


class RelevanceGrade(BaseModel):
    """Structured relevance judgment produced by the grade_relevance node."""

    is_relevant: bool = Field(
        description="True if at least one retrieved passage helps answer the user question."
    )
    reason: str = Field(description="Brief justification for the relevance decision.")
    rewritten_query: str = Field(
        default="",
        description="If is_relevant is False, a clearer keyword-rich search query to retry.",
    )


class QueryVariants(BaseModel):
    """Alternative search queries generated when RAG-Fusion is enabled."""

    queries: list[str] = Field(
        default_factory=list,
        description="2 to 3 complementary search queries capturing synonyms or statutory terms.",
    )


class AgentState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes."""

    query: str
    search_query: str
    fusion_queries: list[str]
    use_rag_fusion: bool
    use_reranker: bool
    intent: IntentType
    doc_types: list[str]
    route_reason: str
    retrieved_parents: list[RetrievedParent]
    used_chunks: list[dict[str, Any]]
    relevance_ok: bool
    retry_count: int
    answer: str
    trace: list[str]
