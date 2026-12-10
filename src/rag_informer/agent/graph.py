"""LangGraph workflow: intent_router -> retrieve -> grade_relevance -> generate."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from rag_informer.agent.prompts import (
    GENERATOR_SYSTEM_PROMPT,
    GRADER_SYSTEM_PROMPT,
    QUERY_EXPANSION_PROMPT,
    ROUTER_SYSTEM_PROMPT,
)
from rag_informer.agent.state import (
    AgentState,
    QueryVariants,
    RelevanceGrade,
    RouteDecision,
)
from rag_informer.config import Settings, get_settings
from rag_informer.llm_factory import build_chat_llm
from rag_informer.retrieval.hybrid_retriever import HybridParentRetriever, RetrievedParent


ALL_DOC_TYPES = ["rule", "policy", "procedure"]


def _normalize_doc_types(intent: str, doc_types: list[str]) -> list[str]:
    """Ensure doc_types aligns consistently with the predicted intent."""
    if intent == "out_of_scope":
        return []
    valid = [dt for dt in dict.fromkeys(doc_types) if dt in ALL_DOC_TYPES]
    if intent in ALL_DOC_TYPES:
        return [intent]
    return valid if len(valid) >= 2 else list(ALL_DOC_TYPES)


def _serialize_used_chunks(retrieved: list[RetrievedParent]) -> list[dict[str, Any]]:
    """Convert RetrievedParent objects into JSON-friendly citation payloads."""
    serialized: list[dict[str, Any]] = []
    for hit in retrieved:
        p = hit.parent
        serialized.append(
            {
                "parent_id": p.parent_id,
                "doc_type": p.doc_type,
                "source": p.source,
                "section": p.section,
                "score": round(hit.score, 4),
                "text": p.text,
                "matched_children": [
                    {
                        "chunk_id": c.chunk_id,
                        "dense_rank": c.dense_rank,
                        "bm25_rank": c.bm25_rank,
                        "rrf_score": round(c.rrf_score, 4),
                        "rerank_score": (
                            round(c.rerank_score, 4)
                            if c.rerank_score is not None
                            else None
                        ),
                    }
                    for c in hit.matched_children
                ],
            }
        )
    return serialized


def _retrieve_balanced(
    retriever: HybridParentRetriever,
    queries: list[str],
    doc_types: list[str] | None,
    top_k_parents: int,
    use_reranker: bool = False,
) -> list[RetrievedParent]:
    """Retrieve per doc_type (standard or RAG-Fusion) and interleave when multi-type."""
    def _run_bucket(bucket_types: list[str] | None, k_parents: int) -> list[RetrievedParent]:
        if len(queries) > 1:
            return retriever.retrieve_rag_fusion(
                queries=queries,
                doc_types=bucket_types,
                top_k_parents=k_parents,
                use_reranker=use_reranker,
            )
        return retriever.retrieve(
            query=queries[0],
            doc_types=bucket_types,
            top_k_parents=k_parents,
            use_reranker=use_reranker,
        )

    if not doc_types or len(doc_types) == 1:
        return _run_bucket(doc_types, top_k_parents)

    per_type_k = 4 if len(doc_types) == 2 else 3
    max_total = max(top_k_parents, per_type_k * len(doc_types))
    buckets = [_run_bucket([dt], per_type_k) for dt in doc_types]

    merged: list[RetrievedParent] = []
    seen_ids: set[str] = set()
    for idx in range(per_type_k):
        for bucket in buckets:
            if idx >= len(bucket):
                continue
            hit = bucket[idx]
            if hit.parent.parent_id not in seen_ids:
                seen_ids.add(hit.parent.parent_id)
                merged.append(hit)
                if len(merged) >= max_total:
                    return merged
    return merged


def _format_context(retrieved: list[RetrievedParent]) -> str:
    """Format retrieved ParentChunks with explicit [source_id=...] citation headers."""
    blocks = []
    for hit in retrieved:
        p = hit.parent
        blocks.append(
            f"[source_id={p.parent_id}] (type={p.doc_type}, source={p.source}, section={p.section})\n"
            f"{p.text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_rag_graph(
    retriever: HybridParentRetriever | None = None,
    llm: Any = None,
    generator_llm: Any = None,
    settings: Settings | None = None,
    top_k_parents: int = 4,
    think: bool = False,
):
    """Compile the Phase 3 LangGraph RAG workflow."""
    cfg = settings or get_settings()
    active_retriever = retriever or HybridParentRetriever(cfg)
    active_llm = llm or build_chat_llm(cfg, reasoning=False)
    active_generator_llm = generator_llm or (
        llm if llm is not None else build_chat_llm(cfg, reasoning=think)
    )

    router_llm = active_llm.with_structured_output(RouteDecision)
    grader_llm = active_llm.with_structured_output(RelevanceGrade)
    expander_llm = active_llm.with_structured_output(QueryVariants)

    def intent_router(state: AgentState) -> dict[str, Any]:
        query = state["query"]
        trace = list(state.get("trace", []))

        # Respect an explicit manual override (useful in UI/testing) when provided.
        if state.get("doc_types"):
            override_types = [dt for dt in state["doc_types"] if dt in ALL_DOC_TYPES]
            intent = override_types[0] if len(override_types) == 1 else "multi"
            trace.append(f"intent_router -> {intent} (manual override: {override_types})")
            return {
                "intent": intent,
                "doc_types": override_types,
                "route_reason": "Manual doc_type filter override.",
                "search_query": query,
                "retry_count": 0,
                "trace": trace,
            }

        decision: RouteDecision = router_llm.invoke(
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=query),
            ]
        )
        doc_types = _normalize_doc_types(decision.intent, list(decision.doc_types))
        trace.append(f"intent_router -> {decision.intent} (doc_types={doc_types})")
        return {
            "intent": decision.intent,
            "doc_types": doc_types,
            "route_reason": decision.reason,
            "search_query": query,
            "retry_count": 0,
            "trace": trace,
        }

    def retrieve(state: AgentState) -> dict[str, Any]:
        search_query = state.get("search_query") or state["query"]
        doc_types = state.get("doc_types") or None
        use_fusion = bool(state.get("use_rag_fusion", False))
        use_rerank = bool(state.get("use_reranker", False))
        trace = list(state.get("trace", []))

        queries = [search_query]
        if use_fusion:
            expanded: QueryVariants = expander_llm.invoke(
                [
                    SystemMessage(content=QUERY_EXPANSION_PROMPT),
                    HumanMessage(content=search_query),
                ]
            )
            for variant in expanded.queries[:3]:
                clean_v = variant.strip()
                if clean_v and clean_v not in queries:
                    queries.append(clean_v)

        hits = _retrieve_balanced(
            active_retriever,
            queries=queries,
            doc_types=doc_types,
            top_k_parents=top_k_parents,
            use_reranker=use_rerank,
        )
        mode_tags = []
        if len(queries) > 1:
            mode_tags.append(f"rag_fusion={len(queries)}q")
        if use_rerank:
            mode_tags.append("rerank=on")
        suffix = f", {', '.join(mode_tags)}" if mode_tags else ""
        trace.append(f"retrieve -> {len(hits)} parents (filter={doc_types or 'all'}{suffix})")
        return {
            "fusion_queries": queries,
            "retrieved_parents": hits,
            "used_chunks": _serialize_used_chunks(hits),
            "trace": trace,
        }

    def grade_relevance(state: AgentState) -> dict[str, Any]:
        hits = state.get("retrieved_parents", [])
        trace = list(state.get("trace", []))
        if not hits:
            trace.append("grade_relevance -> fail (0 chunks)")
            return {"relevance_ok": False, "trace": trace}

        preview_blocks = []
        for h in hits:
            child_snippet = (
                f"Matched excerpt:\n{h.matched_children[0].text}\n"
                if h.matched_children
                else ""
            )
            preview_blocks.append(
                f"[{h.parent.parent_id}] ({h.parent.doc_type} | {h.parent.section}):\n"
                f"{child_snippet}Parent text:\n{h.parent.text[:2200]}"
            )
        preview_context = "\n\n".join(preview_blocks)
        grade: RelevanceGrade = grader_llm.invoke(
            [
                SystemMessage(content=GRADER_SYSTEM_PROMPT),
                HumanMessage(
                    content=f"Question: {state['query']}\n\nRetrieved Passages:\n{preview_context}"
                ),
            ]
        )
        retry_count = state.get("retry_count", 0)
        next_query = (
            grade.rewritten_query.strip()
            if (not grade.is_relevant and grade.rewritten_query.strip())
            else state.get("search_query", state["query"])
        )
        trace.append(
            f"grade_relevance -> {'pass' if grade.is_relevant else 'fail'} "
            f"(retry={retry_count}, reason={grade.reason[:60]})"
        )
        return {
            "relevance_ok": grade.is_relevant,
            "search_query": next_query,
            "trace": trace,
        }

    def fallback_unfiltered_retrieve(state: AgentState) -> dict[str, Any]:
        """Broaden search across all doc types with rewritten query on first miss."""
        search_query = state.get("search_query") or state["query"]
        use_rerank = bool(state.get("use_reranker", False))
        hits = _retrieve_balanced(
            active_retriever,
            queries=[search_query],
            doc_types=list(ALL_DOC_TYPES),
            top_k_parents=max(top_k_parents, 6),
            use_reranker=use_rerank,
        )
        trace = list(state.get("trace", []))
        trace.append(
            f"fallback_unfiltered_retrieve -> {len(hits)} parents (query={search_query!r})"
        )
        return {
            "doc_types": list(ALL_DOC_TYPES),
            "retrieved_parents": hits,
            "used_chunks": _serialize_used_chunks(hits),
            "retry_count": state.get("retry_count", 0) + 1,
            "trace": trace,
        }

    def generate(state: AgentState) -> dict[str, Any]:
        hits = state.get("retrieved_parents", [])
        context = _format_context(hits)
        response = active_generator_llm.invoke(
            [
                SystemMessage(content=GENERATOR_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Question: {state['query']}\n\n"
                        f"Context Passages:\n{context}\n\n"
                        "Answer strictly from the context passages above and cite [source_id=...]."
                    )
                ),
            ]
        )
        answer = (
            response.content if isinstance(response.content, str) else str(response.content)
        )
        trace = list(state.get("trace", []))
        trace.append(f"generate -> answered using {len(hits)} parent chunks")
        return {"answer": answer.strip(), "trace": trace}

    def refuse_out_of_scope(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace", []))
        trace.append("refuse_out_of_scope -> returned grounded refusal")
        return {
            "used_chunks": [],
            "answer": (
                "The provided documents (IT Rules, 2021 [updated Feb 2026], "
                "National Cyber Security Policy, 2013, and NCII SOP vers.1) "
                "do not contain information to answer this question."
            ),
            "trace": trace,
        }

    def route_after_intent(state: AgentState) -> str:
        return "refuse_out_of_scope" if state.get("intent") == "out_of_scope" else "retrieve"

    def route_after_grade(state: AgentState) -> str:
        if state.get("relevance_ok"):
            return "generate"
        if state.get("retry_count", 0) == 0:
            return "fallback_unfiltered_retrieve"
        return "refuse_out_of_scope"

    builder = StateGraph(AgentState)
    builder.add_node("intent_router", intent_router)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_relevance", grade_relevance)
    builder.add_node("fallback_unfiltered_retrieve", fallback_unfiltered_retrieve)
    builder.add_node("generate", generate)
    builder.add_node("refuse_out_of_scope", refuse_out_of_scope)

    builder.add_edge(START, "intent_router")
    builder.add_conditional_edges(
        "intent_router",
        route_after_intent,
        {"retrieve": "retrieve", "refuse_out_of_scope": "refuse_out_of_scope"},
    )
    builder.add_edge("retrieve", "grade_relevance")
    builder.add_conditional_edges(
        "grade_relevance",
        route_after_grade,
        {
            "generate": "generate",
            "fallback_unfiltered_retrieve": "fallback_unfiltered_retrieve",
            "refuse_out_of_scope": "refuse_out_of_scope",
        },
    )
    builder.add_edge("fallback_unfiltered_retrieve", "grade_relevance")
    builder.add_edge("generate", END)
    builder.add_edge("refuse_out_of_scope", END)

    return builder.compile()
