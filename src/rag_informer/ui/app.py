"""Streamlit UI for interacting with RAG-Informer over FastAPI."""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st


DEFAULT_API_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")

SAMPLE_QUESTIONS = [
    "Within how many hours must an intermediary remove unlawful content under Rule 3(1)(d)?",
    "How many skilled cyber security professionals does the National Cyber Security Policy target?",
    "How can a victim report NCII through One Stop Centres?",
    "Compare the NCII takedown timeline in the Oct 2025 SOP versus the Feb 2026 IT Rules.",
    "What is the penalty fee for late filing of GST returns?",
]


def fetch_health(api_url: str) -> dict[str, Any] | None:
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def render_assistant_metadata(msg: dict[str, Any]) -> None:
    """Render route metadata, LangGraph execution trace, and Parent/Child chunks."""
    intent = msg.get("intent", "-")
    doc_types = msg.get("doc_types", [])
    route_reason = msg.get("route_reason", "")
    st.caption(
        f"**Intent:** `{intent}` | **Filter:** `{doc_types or ['none']}`"
        + (f" — {route_reason}" if route_reason else "")
    )

    trace = msg.get("trace", [])
    if trace:
        with st.expander(f"LangGraph Trace ({len(trace)} steps)", expanded=False):
            for step in trace:
                st.code(step, language=None)

    chunks = msg.get("used_chunks", [])
    with st.expander(f"Sources & Retrieved Chunks ({len(chunks)})", expanded=False):
        if not chunks:
            st.info("No document chunks used (out-of-scope or no relevant matches).")
            return
        for idx, chunk in enumerate(chunks, start=1):
            st.markdown(
                f"**[{idx}] `{chunk['parent_id']}`** · `{chunk['doc_type']}` · "
                f"`{chunk['source']}` · RRF score `{chunk['score']}`"
            )
            st.caption(f"Section: {chunk['section']}")
            children = chunk.get("matched_children", [])
            if children:
                child_summary = ", ".join(
                    f"`{c['chunk_id']}` (dense={c.get('dense_rank')}, bm25={c.get('bm25_rank')}, rrf={c['rrf_score']}"
                    + (
                        f", rerank={c['rerank_score']}"
                        if c.get("rerank_score") is not None
                        else ""
                    )
                    + ")"
                    for c in children
                )
                st.markdown(f"Matched children: {child_summary}")
            st.text_area(
                label=f"Parent text ({chunk['parent_id']})",
                value=chunk["text"],
                height=160,
                disabled=True,
                label_visibility="collapsed",
                key=f"chunk_{msg.get('msg_id', id(msg))}_{idx}_{chunk['parent_id']}",
            )


def main() -> None:
    st.set_page_config(page_title="RAG-Informer", page_icon="📜", layout="wide")
    st.title("RAG-Informer — Indian Gov Docs Assistant")
    st.caption(
        "Multi-type RAG (`rule` | `policy` | `procedure`) with Parent-Child ChromaDB + SQLite retrieval & LangGraph routing."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None

    with st.sidebar:
        st.header("Settings")
        api_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL)

        health = fetch_health(api_url)
        if health:
            badge = "Ready" if health["status"] == "ok" else "Needs Ingest"
            st.success(f"Backend: {badge}")
            st.markdown(
                f"- **LLM:** `{health['llm_provider']}` / `{health['llm_model']}`\n"
                f"- **Embeddings:** `{health['embedding_model']}`\n"
                f"- **SQLite:** `{health['sqlite_parents']}` parents, `{health['sqlite_children']}` children\n"
                f"- **ChromaDB:** `{health['chroma_count']}` vectors"
            )
        else:
            st.error("FastAPI backend unreachable. Start uvicorn first.")

        st.divider()
        routing_mode = st.radio(
            "Document Routing",
            options=["Auto-Route (LangGraph)", "Manual Filter"],
            index=0,
        )
        manual_types: list[str] | None = None
        if routing_mode == "Manual Filter":
            manual_types = st.multiselect(
                "Select doc_types",
                options=["rule", "policy", "procedure"],
                default=["rule"],
            )

        think_mode = st.checkbox(
            "Deep Reasoning (--think)",
            value=False,
            help="Enables Qwen3 thinking mode on the final answer generator (slower, stronger on multi-clause comparisons).",
        )
        use_reranker = st.checkbox(
            "Cross-Encoder Reranker",
            value=False,
            help="Re-scores top hybrid child candidates with BAAI/bge-reranker-base.",
        )
        use_rag_fusion = st.checkbox(
            "RAG-Fusion (Multi-Query)",
            value=False,
            help="Expands query into multiple phrasings and merges hits via RRF.",
        )

        st.divider()
        st.subheader("Sample Questions")
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                st.session_state.pending_question = sample

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Re-index Docs", use_container_width=True):
                with st.spinner("Chunking & indexing docs/..."):
                    try:
                        resp = requests.post(f"{api_url.rstrip('/')}/ingest", timeout=300)
                        resp.raise_for_status()
                        data = resp.json()
                        st.success(
                            f"Indexed {data['parents_count']} parents / {data['children_count']} children."
                        )
                    except Exception as exc:
                        st.error(f"Ingest failed: {exc}")
        with col2:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

    for idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                render_assistant_metadata({**msg, "msg_id": idx})

    typed_prompt = st.chat_input("Ask a question about IT Rules, Cyber Security Policy, or NCII SOP...")
    prompt = typed_prompt or st.session_state.pending_question
    st.session_state.pending_question = None

    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing, retrieving parents, and generating answer..."):
            try:
                payload: dict[str, Any] = {
                    "question": prompt,
                    "think": think_mode,
                    "use_reranker": use_reranker,
                    "use_rag_fusion": use_rag_fusion,
                }
                if manual_types:
                    payload["doc_types"] = manual_types
                resp = requests.post(
                    f"{api_url.rstrip('/')}/query",
                    json=payload,
                    timeout=180,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                assistant_msg = {
                    "role": "assistant",
                    "content": answer,
                    "intent": data["intent"],
                    "doc_types": data["doc_types"],
                    "route_reason": data["route_reason"],
                    "trace": data["trace"],
                    "used_chunks": data["used_chunks"],
                }
            except Exception as exc:
                answer = f"Error calling backend: `{exc}`"
                assistant_msg = {"role": "assistant", "content": answer}

        st.markdown(answer)
        if "intent" in assistant_msg:
            render_assistant_metadata(
                {**assistant_msg, "msg_id": len(st.session_state.messages)}
            )
        st.session_state.messages.append(assistant_msg)


if __name__ == "__main__":
    main()
