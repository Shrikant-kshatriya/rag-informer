"""Reusable PDF ingestion pipeline shared by CLI scripts and FastAPI /ingest."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag_informer.config import Settings, get_settings
from rag_informer.ingestion.chunkers import chunk_document
from rag_informer.ingestion.models import ChildChunk, ParentChunk
from rag_informer.ingestion.pdf_loader import load_and_clean_pdf


@dataclass(frozen=True)
class CorpusBuildResult:
    """In-memory corpus output and per-document chunk summary."""

    parents: list[ParentChunk]
    children: list[ChildChunk]
    per_doc_summary: list[dict[str, int | str]]


def build_corpus(docs_dir: Path) -> CorpusBuildResult:
    """Load, clean, and parent-child chunk every PDF in `docs_dir`."""
    all_parents: list[ParentChunk] = []
    all_children: list[ChildChunk] = []
    summary: list[dict[str, int | str]] = []

    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {docs_dir}")

    for pdf_path in pdf_files:
        doc_type, cleaned_text = load_and_clean_pdf(pdf_path)
        parents, children = chunk_document(
            doc_type=doc_type, text=cleaned_text, source=pdf_path.name
        )
        all_parents.extend(parents)
        all_children.extend(children)

        # Verify every child references a valid parent in this batch.
        parent_ids = {p.parent_id for p in parents}
        missing = [c.chunk_id for c in children if c.parent_id not in parent_ids]
        if missing:
            raise RuntimeError(
                f"Broken parent_id links in {pdf_path.name}: {missing[:5]}"
            )

        summary.append(
            {
                "doc_type": doc_type,
                "source": pdf_path.name,
                "parents": len(parents),
                "children": len(children),
                "max_parent_chars": max((len(p.text) for p in parents), default=0),
                "max_child_chars": max((len(c.text) for c in children), default=0),
            }
        )

    return CorpusBuildResult(
        parents=all_parents,
        children=all_children,
        per_doc_summary=summary,
    )


def run_full_ingest(settings: Settings | None = None) -> CorpusBuildResult:
    """Build chunks from docs/ and persist them into SQLite + ChromaDB."""
    from rag_informer.retrieval.hybrid_retriever import HybridParentRetriever

    cfg = settings or get_settings()
    corpus = build_corpus(cfg.docs_dir)
    retriever = HybridParentRetriever(cfg)
    retriever.index(corpus.parents, corpus.children)
    return corpus
