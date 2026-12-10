"""Evaluate Phase 2 HybridParentRetriever against evals/golden_eval_set.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_informer.config import get_settings
from rag_informer.retrieval.hybrid_retriever import HybridParentRetriever


def evaluate_mode(
    retriever: HybridParentRetriever,
    items: list[dict],
    use_oracle_filter: bool,
    top_k_parents: int,
    use_reranker: bool = False,
) -> tuple[float, list[dict]]:
    """Return (recall_at_k, per_question_results) across in-scope eval questions."""
    hits = 0
    results: list[dict] = []

    for item in items:
        doc_types = item["expected_doc_types"] if use_oracle_filter else None
        retrieved = retriever.retrieve(
            query=item["question"],
            doc_types=doc_types,
            top_k_parents=top_k_parents,
            use_reranker=use_reranker,
        )
        retrieved_pids = [r.parent.parent_id for r in retrieved]
        expected_pids = set(item["expected_parent_ids"])
        matched = expected_pids.intersection(retrieved_pids)
        is_hit = len(matched) > 0
        if is_hit:
            hits += 1

        results.append(
            {
                "id": item["id"],
                "intent": item["expected_intent"],
                "hit": is_hit,
                "expected": item["expected_parent_ids"],
                "retrieved": retrieved_pids,
            }
        )

    recall = hits / len(items) if items else 0.0
    return recall, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 2 retrieval recall.")
    parser.add_argument(
        "--eval-file",
        default=str(PROJECT_ROOT / "evals" / "golden_eval_set.json"),
    )
    parser.add_argument("--top-parents", type=int, default=4)
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Enable Cross-Encoder reranking before resolving parents.",
    )
    args = parser.parse_args()

    dataset = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))
    in_scope = [item for item in dataset if item["expected_parent_ids"]]

    retriever = HybridParentRetriever(get_settings())

    oracle_recall, oracle_rows = evaluate_mode(
        retriever,
        in_scope,
        use_oracle_filter=True,
        top_k_parents=args.top_parents,
        use_reranker=args.rerank,
    )
    unfiltered_recall, unfiltered_rows = evaluate_mode(
        retriever,
        in_scope,
        use_oracle_filter=False,
        top_k_parents=args.top_parents,
        use_reranker=args.rerank,
    )

    print(
        f"Evaluated {len(in_scope)} in-scope questions "
        f"(+ {len(dataset) - len(in_scope)} out-of-scope) @ top_k_parents={args.top_parents} "
        f"(rerank={args.rerank})"
    )
    print(f"  Oracle doc_type filter Recall@{args.top_parents} : {oracle_recall:.1%}")
    print(f"  Unfiltered             Recall@{args.top_parents} : {unfiltered_recall:.1%}")

    for label, rows in [("Oracle-Filtered", oracle_rows), ("Unfiltered", unfiltered_rows)]:
        misses = [r for r in rows if not r["hit"]]
        if not misses:
            print(f"\n[{label}] All {len(rows)} questions hit at least one expected parent!")
            continue
        print(f"\n[{label}] Missed ({len(misses)}/{len(rows)}):")
        for m in misses:
            print(f"  - {m['id']} ({m['intent']}): expected={m['expected']}")
            print(f"    got     ={m['retrieved']}")


if __name__ == "__main__":
    main()
