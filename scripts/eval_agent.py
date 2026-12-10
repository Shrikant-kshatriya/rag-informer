"""Evaluate the Phase 3 LangGraph agent against evals/golden_eval_set.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_informer.agent.graph import build_rag_graph
from rag_informer.config import get_settings
from rag_informer.llm_factory import build_chat_llm


class JudgeVerdict(BaseModel):
    """Structured LLM-as-judge grading for faithfulness and answer accuracy."""

    faithful: bool = Field(
        description="True if every claim in the answer is supported by retrieved context (or properly refused)."
    )
    accurate: bool = Field(
        description="True if the answer matches the reference answer and includes the key facts."
    )
    reason: str = Field(description="One concise sentence explaining the grade.")


JUDGE_SYSTEM_PROMPT = """You are a strict RAG evaluation judge.
Compare the Model Answer against:
1. The Reference Answer & Key Facts (for `accurate`)
2. The Retrieved Context & Out-of-Scope rule (for `faithful`: did the model invent timelines, numbers, or rules not supported by context?)
Be strict on timelines and legal numbers (e.g., 2 hours vs 24 hours vs 3 hours vs 36 hours)."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 3 LangGraph agent.")
    parser.add_argument(
        "--eval-file",
        default=str(PROJECT_ROOT / "evals" / "golden_eval_set.json"),
    )
    parser.add_argument(
        "--out-file",
        default=str(PROJECT_ROOT / "data" / "eval_agent_results.json"),
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate first N questions.")
    parser.add_argument("--think", action="store_true", help="Enable generator reasoning mode.")
    parser.add_argument(
        "--judge-think",
        action="store_true",
        help="Also enable reasoning mode on the LLM judge (much slower on structured output).",
    )
    parser.add_argument("--rerank", action="store_true", help="Enable Cross-Encoder reranking.")
    parser.add_argument("--rag-fusion", action="store_true", help="Enable RAG-Fusion multi-query.")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM-as-judge grading.")
    args = parser.parse_args()

    dataset = json.loads(Path(args.eval_file).read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[: args.limit]

    cfg = get_settings()
    graph = build_rag_graph(settings=cfg, think=args.think)
    judge_llm = (
        None
        if args.skip_judge
        else build_chat_llm(cfg, reasoning=args.judge_think).with_structured_output(
            JudgeVerdict
        )
    )

    records = []
    router_hits = 0
    retrieval_hits = 0
    faithful_hits = 0
    accurate_hits = 0
    in_scope_count = 0

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _write_report(elapsed_sec: float) -> dict:
        done = len(records)
        summary = {
            "total_questions": done,
            "think": args.think,
            "judge_think": args.judge_think,
            "rerank": args.rerank,
            "rag_fusion": args.rag_fusion,
            "elapsed_seconds": round(elapsed_sec, 1),
            "router_accuracy": round(router_hits / done, 4) if done else 0.0,
            "retrieval_recall": round(retrieval_hits / done, 4) if done else 0.0,
            "faithfulness": round(faithful_hits / done, 4) if (judge_llm and done) else None,
            "answer_accuracy": round(accurate_hits / done, 4) if (judge_llm and done) else None,
        }
        out_path.write_text(
            json.dumps({"summary": summary, "results": records}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return summary

    t0 = time.time()
    for item in dataset:
        q0 = time.time()
        res = graph.invoke(
            {
                "query": item["question"],
                "use_reranker": args.rerank,
                "use_rag_fusion": args.rag_fusion,
            }
        )
        pred_intent = res.get("intent")
        pred_types = set(res.get("doc_types", []))
        used_pids = [c["parent_id"] for c in res.get("used_chunks", [])]
        answer = res.get("answer", "")

        intent_ok = pred_intent == item["expected_intent"]
        if intent_ok:
            router_hits += 1

        if item["expected_parent_ids"]:
            in_scope_count += 1
            ret_ok = bool(set(item["expected_parent_ids"]).intersection(used_pids))
        else:
            # Out-of-scope should refuse without citing sources.
            ret_ok = pred_intent == "out_of_scope" or len(used_pids) == 0
        if ret_ok:
            retrieval_hits += 1

        verdict = None
        if judge_llm is not None:
            context_preview = "\n\n".join(
                f"[source_id={c['parent_id']}] (section={c['section']})\n{c['text']}"
                for c in res.get("used_chunks", [])
            )
            verdict = judge_llm.invoke(
                [
                    SystemMessage(content=JUDGE_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"Question: {item['question']}\n\n"
                            f"Reference Answer: {item['reference_answer']}\n"
                            f"Key Facts: {item['key_facts']}\n\n"
                            f"Retrieved Context:\n{context_preview or '(none)'}\n\n"
                            f"Model Answer:\n{answer}"
                        )
                    ),
                ]
            )
            if verdict.faithful:
                faithful_hits += 1
            if verdict.accurate:
                accurate_hits += 1

        q_elapsed = time.time() - q0
        status = "OK" if (intent_ok and ret_ok and (verdict is None or (verdict.faithful and verdict.accurate))) else "CHECK"
        print(
            f"[{item['id']}] {status:5} | intent={pred_intent} (exp={item['expected_intent']}) "
            f"| ret={'PASS' if ret_ok else 'MISS'}"
            + (
                f" | faithful={verdict.faithful} accurate={verdict.accurate}"
                if verdict is not None
                else ""
            )
            + f" ({q_elapsed:.1f}s)",
            flush=True,
        )

        records.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_intent": item["expected_intent"],
                "predicted_intent": pred_intent,
                "predicted_doc_types": sorted(pred_types),
                "intent_ok": intent_ok,
                "expected_parent_ids": item["expected_parent_ids"],
                "retrieved_parent_ids": used_pids,
                "retrieval_ok": ret_ok,
                "elapsed_seconds": round(q_elapsed, 1),
                "answer": answer,
                "trace": res.get("trace", []),
                "judge": verdict.model_dump() if verdict is not None else None,
            }
        )
        _write_report(time.time() - t0)

    elapsed = time.time() - t0
    n = len(records)
    summary = _write_report(elapsed)

    print("\n=== Evaluation Summary ===")
    print(f"Questions      : {n} ({elapsed:.1f}s)")
    print(f"Router Accuracy: {router_hits}/{n} ({summary['router_accuracy']:.1%})")
    print(f"Retrieval Hit  : {retrieval_hits}/{n} ({summary['retrieval_recall']:.1%})")
    if judge_llm is not None:
        print(f"Faithfulness   : {faithful_hits}/{n} ({summary['faithfulness']:.1%})")
        print(f"Answer Accuracy: {accurate_hits}/{n} ({summary['answer_accuracy']:.1%})")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
