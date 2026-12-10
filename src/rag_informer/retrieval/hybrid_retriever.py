"""Metadata-filtered Hybrid Retriever (ChromaDB + SQLite BM25 + RRF) with Parent linking."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from rag_informer.config import Settings, get_settings
from rag_informer.ingestion.models import ChildChunk, ParentChunk
from rag_informer.llm_factory import build_embeddings, build_reranker
from rag_informer.storage.parent_store import ParentStore


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class ChildHit:
    chunk_id: str
    parent_id: str
    doc_type: str
    source: str
    section: str
    text: str
    rrf_score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None


@dataclass
class RetrievedParent:
    """Parent chunk returned to the generator alongside child evidence for citations."""

    parent: ParentChunk
    score: float
    matched_children: list[ChildHit] = field(default_factory=list)


class HybridParentRetriever:
    """Combines ChromaDB dense search and SQLite-backed BM25 via RRF, then resolves parents."""

    def __init__(
        self,
        settings: Settings | None = None,
        reranker: Any = None,
    ) -> None:
        self.cfg = settings or get_settings()
        self.parent_store = ParentStore(self.cfg.sqlite_db_path)
        self._vectorstore: Any = None
        self._reranker: Any = reranker

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            self._reranker = build_reranker(self.cfg)
        return self._reranker

    def _get_vectorstore(self) -> Any:
        if self._vectorstore is None:
            from langchain_chroma import Chroma

            self._vectorstore = Chroma(
                collection_name=self.cfg.chroma_collection,
                embedding_function=build_embeddings(self.cfg),
                persist_directory=str(self.cfg.chroma_dir),
            )
        return self._vectorstore

    def index(self, parents: list[ParentChunk], children: list[ChildChunk]) -> None:
        """Persist parents + children in SQLite and rebuild ChromaDB child index."""
        from langchain_core.documents import Document

        self.parent_store.save_corpus(parents, children)

        # Reset existing collection cleanly so re-ingestion doesn't duplicate chunks.
        vs = self._get_vectorstore()
        try:
            vs.delete_collection()
            self._vectorstore = None
            vs = self._get_vectorstore()
        except Exception:
            pass

        docs = [
            Document(page_content=c.text, metadata=c.full_metadata()) for c in children
        ]
        ids = [c.chunk_id for c in children]
        vs.add_documents(documents=docs, ids=ids)

    def _dense_search(
        self, query: str, doc_types: list[str] | None, k: int
    ) -> list[dict[str, Any]]:
        vs = self._get_vectorstore()
        where_filter = {"doc_type": {"$in": doc_types}} if doc_types else None
        docs = vs.similarity_search(query, k=k, filter=where_filter)
        return [
            {
                "chunk_id": d.metadata["chunk_id"],
                "parent_id": d.metadata["parent_id"],
                "doc_type": d.metadata["doc_type"],
                "source": d.metadata["source"],
                "section": d.metadata["section"],
                "text": d.page_content,
            }
            for d in docs
        ]

    def _bm25_search(
        self, query: str, doc_types: list[str] | None, k: int
    ) -> list[dict[str, Any]]:
        from rank_bm25 import BM25Okapi

        records = self.parent_store.get_children(doc_types=doc_types)
        if not records:
            return []

        tokenized_corpus = [_tokenize(r["text"]) for r in records]
        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(_tokenize(query))
        ranked_indices = sorted(
            range(len(records)), key=lambda i: scores[i], reverse=True
        )[:k]
        return [records[i] for i in ranked_indices if scores[i] > 0]

    @staticmethod
    def _accumulate_rrf(
        fused: dict[str, ChildHit],
        hits: list[dict[str, Any]],
        source_kind: str,
        rrf_k: int,
    ) -> None:
        """Add RRF rank scores from either dense or bm25 results into `fused`."""
        for rank, item in enumerate(hits, start=1):
            cid = item["chunk_id"]
            score_add = 1.0 / (rrf_k + rank)
            if cid not in fused:
                fused[cid] = ChildHit(
                    chunk_id=cid,
                    parent_id=item["parent_id"],
                    doc_type=item["doc_type"],
                    source=item["source"],
                    section=item["section"],
                    text=item["text"],
                    rrf_score=0.0,
                )
            fused[cid].rrf_score += score_add
            if source_kind == "dense":
                fused[cid].dense_rank = rank
            else:
                fused[cid].bm25_rank = rank

    def _search_children_rrf(
        self,
        query: str,
        doc_types: list[str] | None,
        k: int,
        rrf_k: int,
    ) -> list[ChildHit]:
        """Run Dense + BM25 for one query and merge child rankings via RRF."""
        dense_hits = self._dense_search(query, doc_types=doc_types, k=k)
        bm25_hits = self._bm25_search(query, doc_types=doc_types, k=k)

        fused: dict[str, ChildHit] = {}
        self._accumulate_rrf(fused, dense_hits, "dense", rrf_k)
        self._accumulate_rrf(fused, bm25_hits, "bm25", rrf_k)
        return sorted(fused.values(), key=lambda c: c.rrf_score, reverse=True)[:k]

    def _rerank_children(self, query: str, children: list[ChildHit]) -> list[ChildHit]:
        """Re-score child hits jointly with the query using a Cross-Encoder."""
        if not children:
            return []
        reranker = self._get_reranker()
        pairs = [(query, c.text) for c in children]
        scores = reranker.predict(pairs)
        for child, score in zip(children, scores):
            child.rerank_score = float(score)
        return sorted(
            children,
            key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"),
            reverse=True,
        )

    def _resolve_parents(
        self,
        ranked_children: list[ChildHit],
        top_k_parents: int,
        use_reranker: bool,
        rerank_query: str,
    ) -> list[RetrievedParent]:
        """Optionally rerank child hits, group by parent_id, and fetch ParentChunks."""
        ordered_children = (
            self._rerank_children(rerank_query, ranked_children)
            if use_reranker
            else ranked_children
        )

        parent_order: list[str] = []
        children_by_parent: dict[str, list[ChildHit]] = {}
        parent_scores: dict[str, float] = {}

        for child in ordered_children:
            pid = child.parent_id
            effective_score = (
                child.rerank_score
                if use_reranker and child.rerank_score is not None
                else child.rrf_score
            )
            if pid not in children_by_parent:
                parent_order.append(pid)
                children_by_parent[pid] = []
                parent_scores[pid] = effective_score
            else:
                parent_scores[pid] = max(parent_scores[pid], effective_score)
            children_by_parent[pid].append(child)

        resolved: list[RetrievedParent] = []
        for parent in self.parent_store.get_many(parent_order[:top_k_parents]):
            resolved.append(
                RetrievedParent(
                    parent=parent,
                    score=parent_scores[parent.parent_id],
                    matched_children=children_by_parent[parent.parent_id],
                )
            )
        return resolved

    def retrieve(
        self,
        query: str,
        doc_types: list[str] | None = None,
        top_k_children: int = 10,
        top_k_parents: int = 4,
        rrf_k: int = 60,
        use_reranker: bool = False,
    ) -> list[RetrievedParent]:
        """Run Dense + BM25 search, merge via RRF, optionally rerank, and resolve Parents."""
        pool_k = max(top_k_children, 16) if use_reranker else top_k_children
        ranked_children = self._search_children_rrf(
            query=query, doc_types=doc_types, k=pool_k, rrf_k=rrf_k
        )
        return self._resolve_parents(
            ranked_children,
            top_k_parents=top_k_parents,
            use_reranker=use_reranker,
            rerank_query=query,
        )

    def retrieve_rag_fusion(
        self,
        queries: list[str],
        doc_types: list[str] | None = None,
        top_k_children: int = 16,
        top_k_parents: int = 4,
        rrf_k: int = 60,
        use_reranker: bool = False,
    ) -> list[RetrievedParent]:
        """RAG-Fusion: run hybrid search across multiple query variants and fuse via RRF."""
        clean_queries = [q.strip() for q in queries if q.strip()]
        if not clean_queries:
            return []
        if len(clean_queries) == 1:
            return self.retrieve(
                query=clean_queries[0],
                doc_types=doc_types,
                top_k_children=top_k_children,
                top_k_parents=top_k_parents,
                rrf_k=rrf_k,
                use_reranker=use_reranker,
            )

        fused: dict[str, ChildHit] = {}
        for q in clean_queries:
            per_query_hits = self._search_children_rrf(
                query=q, doc_types=doc_types, k=top_k_children, rrf_k=rrf_k
            )
            for rank, hit in enumerate(per_query_hits, start=1):
                score_add = 1.0 / (rrf_k + rank)
                if hit.chunk_id not in fused:
                    fused[hit.chunk_id] = ChildHit(
                        chunk_id=hit.chunk_id,
                        parent_id=hit.parent_id,
                        doc_type=hit.doc_type,
                        source=hit.source,
                        section=hit.section,
                        text=hit.text,
                        rrf_score=0.0,
                        dense_rank=hit.dense_rank,
                        bm25_rank=hit.bm25_rank,
                    )
                fused[hit.chunk_id].rrf_score += score_add

        ranked_children = sorted(
            fused.values(), key=lambda c: c.rrf_score, reverse=True
        )[:top_k_children]
        return self._resolve_parents(
            ranked_children,
            top_k_parents=top_k_parents,
            use_reranker=use_reranker,
            rerank_query=clean_queries[0],
        )
