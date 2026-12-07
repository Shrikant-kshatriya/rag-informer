"""CLI to clean, parent-child chunk, inspect, and index all PDFs in docs/."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure `src/` is importable when running `python scripts/ingest.py` directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_informer.config import get_settings
from rag_informer.ingestion.chunkers import chunk_document
from rag_informer.ingestion.models import ChildChunk, ParentChunk
from rag_informer.ingestion.pdf_loader import load_and_clean_pdf
from rag_informer.storage.parent_store import ParentStore


def build_corpus(docs_dir: Path) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Load, clean, and parent-child chunk every PDF in `docs_dir`."""
    all_parents: list[ParentChunk] = []
    all_children: list[ChildChunk] = []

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

        max_p = max((len(p.text) for p in parents), default=0)
        max_c = max((len(c.text) for c in children), default=0)
        print(
            f"[{doc_type.upper():9}] {pdf_path.name}: "
            f"{len(parents)} parents (max {max_p} chars), "
            f"{len(children)} children (max {max_c} chars)"
        )

    return all_parents, all_children


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest government docs into RAG-Informer.")
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Run PDF cleaning, chunking, and save parents/children to SQLite without indexing ChromaDB.",
    )
    parser.add_argument(
        "--show-samples",
        action="store_true",
        help="Print one sample parent-child link per doc_type.",
    )
    args = parser.parse_args()

    cfg = get_settings()
    parents, children = build_corpus(cfg.docs_dir)
    print(f"\nTotal: {len(parents)} parents, {len(children)} children")

    if args.show_samples:
        parent_map = {p.parent_id: p for p in parents}
        for dtype in ("rule", "policy", "procedure"):
            sample_child = next((c for c in children if c.doc_type == dtype), None)
            if sample_child is None:
                continue
            linked_parent = parent_map[sample_child.parent_id]
            print(f"\n--- Sample {dtype.upper()} Parent-Child Link ---")
            print(f"Child ID  : {sample_child.chunk_id}")
            print(f"Parent ID : {linked_parent.parent_id}")
            print(f"Section   : {linked_parent.section}")
            print(f"Child Text:\n{sample_child.text[:350]}...")
            print(f"Parent Len: {len(linked_parent.text)} chars")

    if args.inspect_only:
        ParentStore(cfg.sqlite_db_path).save_corpus(parents, children)
        print(f"\nSaved parents + children to SQLite -> {cfg.sqlite_db_path}")
        return

    from rag_informer.retrieval.hybrid_retriever import HybridParentRetriever

    retriever = HybridParentRetriever(cfg)
    retriever.index(parents, children)
    print(
        f"\nIndexed {len(children)} child chunks into ChromaDB ({cfg.chroma_dir}) "
        f"and saved {len(parents)} parents + {len(children)} children -> {cfg.sqlite_db_path}"
    )


if __name__ == "__main__":
    main()
