"""Smoke test for metadata-filtered HybridParentRetriever (ChromaDB + BM25 -> Parent)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_informer.config import get_settings
from rag_informer.retrieval.hybrid_retriever import HybridParentRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Test hybrid parent-child retrieval.")
    parser.add_argument("query", help="Question to search across indexed gov docs.")
    parser.add_argument(
        "--doc-types",
        nargs="*",
        choices=["rule", "policy", "procedure"],
        default=None,
        help="Optional metadata filter (omit to search across all doc types).",
    )
    parser.add_argument("--top-parents", type=int, default=3)
    args = parser.parse_args()

    retriever = HybridParentRetriever(get_settings())
    results = retriever.retrieve(
        query=args.query,
        doc_types=args.doc_types,
        top_k_parents=args.top_parents,
    )

    if not results:
        print("No matching parents found.")
        return

    for idx, hit in enumerate(results, start=1):
        p = hit.parent
        print("=" * 72)
        print(
            f"[{idx}] Parent: {p.parent_id} | Type: {p.doc_type} | "
            f"Source: {p.source} | RRF Score: {hit.score:.4f}"
        )
        print(f"Section: {p.section}")
        print(f"Parent length: {len(p.text)} chars | Matched children ({len(hit.matched_children)}):")
        for c in hit.matched_children:
            print(
                f"  - {c.chunk_id} (dense_rank={c.dense_rank}, bm25_rank={c.bm25_rank}, rrf={c.rrf_score:.4f})"
            )
        print(f"\nParent Preview:\n{p.text[:400]}...\n")


if __name__ == "__main__":
    main()
