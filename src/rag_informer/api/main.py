"""FastAPI application exposing /health, /query, and /ingest."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Callable

from fastapi import FastAPI, HTTPException

# Allow direct execution or uvicorn invocation without requiring editable install.
SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_informer.agent.graph import build_rag_graph
from rag_informer.api.schemas import (
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from rag_informer.config import Settings, get_settings
from rag_informer.ingestion.pipeline import run_full_ingest
from rag_informer.retrieval.hybrid_retriever import HybridParentRetriever
from rag_informer.storage.parent_store import ParentStore


def _read_chroma_count(cfg: Settings) -> int:
    """Read vector count from ChromaDB without loading the embedding model."""
    if not cfg.chroma_dir.exists():
        return 0
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
        collection = client.get_collection(cfg.chroma_collection)
        return int(collection.count())
    except Exception:
        return 0


def create_app(
    settings: Settings | None = None,
    graph_factory: Callable[[bool], Any] | None = None,
) -> FastAPI:
    """Create the FastAPI app with lazy cached retriever and LangGraph graphs."""
    cfg = settings or get_settings()
    app = FastAPI(
        title="RAG-Informer API",
        description="Multi-type Indian government document RAG over LangGraph, ChromaDB, and SQLite.",
        version="0.1.0",
    )
    app.state.cfg = cfg
    app.state.retriever = None
    app.state.graphs = {}

    def get_graph(think: bool) -> Any:
        if think not in app.state.graphs:
            if graph_factory is not None:
                app.state.graphs[think] = graph_factory(think)
            else:
                if app.state.retriever is None:
                    app.state.retriever = HybridParentRetriever(cfg)
                app.state.graphs[think] = build_rag_graph(
                    retriever=app.state.retriever,
                    settings=cfg,
                    think=think,
                )
        return app.state.graphs[think]

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        sqlite_parents = 0
        sqlite_children = 0
        if cfg.sqlite_db_path.exists():
            try:
                stats = ParentStore(cfg.sqlite_db_path).stats()
                sqlite_parents = stats["parents"]
                sqlite_children = stats["children"]
            except Exception:
                pass

        chroma_count = _read_chroma_count(cfg)
        ready = sqlite_children > 0 and chroma_count > 0
        return HealthResponse(
            status="ok" if ready else "needs_ingest",
            llm_provider=cfg.llm_provider,
            llm_model=cfg.llm_model,
            embedding_provider=cfg.embedding_provider,
            embedding_model=cfg.embedding_model,
            sqlite_parents=sqlite_parents,
            sqlite_children=sqlite_children,
            chroma_count=chroma_count,
        )

    @app.post("/query", response_model=QueryResponse)
    def query_docs(payload: QueryRequest) -> QueryResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty.")

        initial_state: dict[str, Any] = {
            "query": question,
            "use_reranker": payload.use_reranker,
            "use_rag_fusion": payload.use_rag_fusion,
        }
        if payload.doc_types:
            initial_state["doc_types"] = list(payload.doc_types)

        try:
            graph = get_graph(payload.think)
            result = graph.invoke(initial_state)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Corpus not indexed yet: {exc}. Call POST /ingest first.",
            ) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return QueryResponse(
            question=question,
            intent=result.get("intent", "unknown"),
            doc_types=result.get("doc_types", []),
            route_reason=result.get("route_reason", ""),
            answer=result.get("answer", ""),
            trace=result.get("trace", []),
            used_chunks=result.get("used_chunks", []),
        )

    @app.post("/ingest", response_model=IngestResponse)
    def ingest_docs() -> IngestResponse:
        try:
            corpus = run_full_ingest(cfg)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        # Reset cached retriever and compiled graphs so new data is picked up immediately.
        app.state.retriever = None
        app.state.graphs.clear()
        return IngestResponse(
            status="ok",
            parents_count=len(corpus.parents),
            children_count=len(corpus.children),
            documents=corpus.per_doc_summary,
        )

    return app


app = create_app()
