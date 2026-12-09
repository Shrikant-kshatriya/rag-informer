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
from rag_informer.ingestion.pipeline import build_corpus
from rag_informer.storage.parent_store import ParentStore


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
    corpus = build_corpus(cfg.docs_dir)
    for item in corpus.per_doc_summary:
        print(
            f"[{str(item['doc_type']).upper():9}] {item['source']}: "
            f"{item['parents']} parents (max {item['max_parent_chars']} chars), "
            f"{item['children']} children (max {item['max_child_chars']} chars)"
        )

    parents, children = corpus.parents, corpus.children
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
