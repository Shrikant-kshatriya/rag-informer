"""CLI to query RAG-Informer via the Phase 3 LangGraph workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_informer.agent.graph import build_rag_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question using the LangGraph RAG agent.")
    parser.add_argument("question", help="Question to ask over the government documents.")
    parser.add_argument(
        "--doc-types",
        nargs="*",
        choices=["rule", "policy", "procedure"],
        default=None,
        help="Optional manual doc_type override (skips LLM intent router).",
    )
    parser.add_argument(
        "--show-chunks",
        action="store_true",
        help="Print retrieved parent chunks and matched child evidence.",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable reasoning mode on the final answer generator (slower, higher legal accuracy).",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Re-score retrieved child chunks with the Hugging Face Cross-Encoder.",
    )
    parser.add_argument(
        "--rag-fusion",
        action="store_true",
        help="Expand the query into multiple variants and merge rankings via RRF.",
    )
    args = parser.parse_args()

    graph = build_rag_graph(think=args.think)
    initial_state = {
        "query": args.question,
        "use_reranker": args.rerank,
        "use_rag_fusion": args.rag_fusion,
    }
    if args.doc_types:
        initial_state["doc_types"] = args.doc_types

    result = graph.invoke(initial_state)

    print("=== LangGraph Trace ===")
    for step in result.get("trace", []):
        print(f"  -> {step}")

    print(
        f"\nIntent: {result.get('intent')} | Filter: {result.get('doc_types')} "
        f"| Reason: {result.get('route_reason')}"
    )
    print("\n=== Answer ===")
    print(result.get("answer", ""))

    used = result.get("used_chunks", [])
    print(f"\n=== Sources Used ({len(used)}) ===")
    for idx, chunk in enumerate(used, start=1):
        child_ids = [c["chunk_id"] for c in chunk.get("matched_children", [])]
        print(
            f"  [{idx}] {chunk['parent_id']} ({chunk['doc_type']} | {chunk['source']} | "
            f"score={chunk['score']}) <- children={child_ids}"
        )
        if args.show_chunks:
            print(f"      Section: {chunk['section']}")
            print(f"      Text   : {chunk['text'][:350]}...\n")


if __name__ == "__main__":
    main()
