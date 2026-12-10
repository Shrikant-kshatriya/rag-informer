# RAG-Informer

A modular, local-first RAG system for querying three types of Indian government documents (**rule**, **policy**, **procedure**) using **LangChain**, **LangGraph**, **ChromaDB**, **SQLite**, **BM25**, **Hugging Face**, **Ollama**, **FastAPI**, and **Streamlit**.

---

## Highlights

- **Doc-Type-Specific Parent–Child Chunking:** Splits each PDF according to its structure (`IT-rules.pdf`, `National_cyber_security_policy-2013_0.pdf`, `procedures.pdf`)—small child chunks for sharp retrieval, linked via `parent_id` foreign key in SQLite to full parent sections for complete LLM context.
- **Metadata-Filtered Hybrid Search:** Combines ChromaDB dense vectors (`BAAI/bge-small-en-v1.5`) and SQLite-backed `rank_bm25` sparse search via Reciprocal Rank Fusion (RRF), filtered by `doc_type`.
- **LangGraph Agent with Self-Correction:** Routes queries (`rule` | `policy` | `procedure` | `multi` | `out_of_scope`), balances multi-doc retrieval across document types, grades relevance with an unfiltered retry fallback, and generates grounded answers with inline `[source_id=...]` citations.
- **Toggleable Phase 5 Upgrades:** Cross-Encoder reranking (`BAAI/bge-reranker-base`) and LLM-driven **RAG-Fusion** multi-query expansion.
- **Full Stack & Observability:** FastAPI backend (`/health`, `/query`, `/ingest`), Streamlit chat + chunk-inspector UI, custom 25-question eval suite with LLM-as-judge, and optional **LangSmith** tracing.

---

## Quick Start

### 1. Environment & Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
```

Make sure local **Ollama** has `qwen3:8b` pulled (or switch `LLM_PROVIDER=groq` in `.env`):
```bash
ollama pull qwen3:8b
```

### 2. Ingest & Index Documents
```bash
# Optional: clean, chunk, and inspect parent-child links in SQLite only (no ChromaDB)
python scripts/ingest.py --inspect-only --show-samples

# Full ingestion: populate SQLite (data/rag_store.db) + ChromaDB (data/chroma_db)
python scripts/ingest.py
```

> **Note:** Changing `EMBEDDING_MODEL` in `.env` requires re-running `python scripts/ingest.py` so ChromaDB vectors match the new model.

### 3. Run via CLI or Web UI

**Option A — CLI:**
```bash
# Standard query
python scripts/ask.py "Within how many hours must an intermediary remove NCII content under Rule 3(2)(b)?"

# Inspect retrieved parent & child chunks
python scripts/ask.py "How can a victim report NCII through One Stop Centres?" --show-chunks

# Multi-doc comparison with RAG-Fusion + Cross-Encoder Reranker + Generator Thinking
python scripts/ask.py "Compare the NCII takedown timeline in the Oct 2025 SOP vs Feb 2026 IT Rules." --rag-fusion --rerank --think

# Out-of-scope refusal check
python scripts/ask.py "What is the penalty for late GST return filing?"
```

**Option B — FastAPI + Streamlit UI (2 terminals):**
```bash
# Terminal 1 — FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn rag_informer.api.main:app --app-dir src --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit UI (http://localhost:8501)
streamlit run src/rag_informer/ui/app.py
```

---

## Architecture

### 1. Chunking Strategy by Document Type

| `doc_type` | Source File | Parent Chunk Boundary | Child Chunk Boundary | Special Cleanup |
| :--- | :--- | :--- | :--- | :--- |
| **`rule`** | `IT-rules.pdf` | `PART` / Rule / Sub-rule `(1)`, `(2)` / grouped clauses (~4.5k char cap) | Clause markers `(a)`, `(b)` + recursive fallback (~1.1k chars) | Strips bottom-of-page Gazette amendment footnotes (`Subs. by G.S.R. ...`, repealed text) & `Page X of Y` |
| **`policy`** | `National_cyber_security_policy-2013_0.pdf` | Top-level sections (`Preamble`, `I–II`, `III. Objectives`, `IV.A`–`IV.N`, `V.`) | Paragraph & sentence-aware splits (~900 chars) | Strips `Page X of Y` and short footnote markers |
| **`procedure`** | `procedures.pdf` | Full workflow channel (`OSCs`, `Approach Intermediaries`, `NCRP`, `LEAs`, `General Coordination`) | Stages (`Reporting:` vs `Action to be taken:`) & lettered steps (~1k chars) | Strips recurring `SOP NCII vers.1`, ministry footer, `Page X of Y` |

Every child chunk is prefixed with a breadcrumb header before embedding/indexing:
```text
[IT-rules.pdf | RULE | 3. (1) Due diligence... ((d))]
<actual clause text>
```

### 2. ChromaDB + SQLite Parent–Child Linking

```text
                       ┌───────────────────────────────┐
                       │     SQLite (data/rag_store.db) │
                       │                                │
                       │  parents (PK: parent_id)       │◄────┐
                       │   - parent_id, doc_type,       │     │ FK: parent_id
                       │     source, section, text      │     │ (ON DELETE CASCADE)
                       │                                │     │
                       │  children (PK: chunk_id)       │─────┘
                       │   - chunk_id, parent_id,       │◄── BM25 reads filtered
                       │     doc_type, section, text    │    rows by doc_type
                       └───────────────▲───────────────┘
                                       │
                        Resolves parent_id -> full ParentChunk
                                       │
                       ┌───────────────┴───────────────┐
                       │   ChromaDB (data/chroma_db)    │
                       │                                │
                       │  Collection: gov_docs          │
                       │   - id: chunk_id               │
                       │   - vector: HF embedding       │
                       │   - metadata: {chunk_id,       │
                       │       parent_id, doc_type,     │
                       │       source, section}         │
                       └───────────────────────────────┘
```

**Query-Time Retrieval (`HybridParentRetriever`):**
1. **Dense Search (ChromaDB):** Vector search over child embeddings filtered by `{"doc_type": {"$in": doc_types}}`.
2. **Sparse Search (BM25 via SQLite):** Fetches child rows from SQLite `children` matching the same `doc_types` and scores exact keyword/clause matches (`BM25Okapi`).
3. **Fusion (RRF):** Merges Dense + BM25 child ranks using Reciprocal Rank Fusion (`1 / (60 + rank)`).
4. **Optional Reranking:** When `--rerank` / `use_reranker=True` is set, expands the candidate pool (`k=16`) and re-scores `(query, child.text)` pairs using `BAAI/bge-reranker-base`.
5. **Parent Resolution (SQLite):** Deduplicates `parent_id`s in ranked order, fetches full `ParentChunk`s from SQLite `parents`, and keeps `matched_children` metadata for citations.

### 3. LangGraph Agent Flow (`src/rag_informer/agent/graph.py`)

```text
START -> intent_router
           ├── (out_of_scope) ──> refuse_out_of_scope -> END
           └── (rule | policy | procedure | multi)
                   │
                   ▼
                retrieve (balanced per doc_type; optional RAG-Fusion + Reranker)
                   │
                   ▼
                grade_relevance
                   ├── (relevant) ────────────────────> generate -> END
                   ├── (irrelevant & retry_count == 0) -> fallback_unfiltered_retrieve ─┐
                   │                                       └──────────────────────────┘
                   └── (still irrelevant after retry) -> refuse_out_of_scope -> END
```

---

## FastAPI Endpoints

- `GET /health` — active LLM/embedding config plus SQLite and ChromaDB counts.
- `POST /query` — `{ "question": "...", "doc_types": null, "think": false, "use_reranker": false, "use_rag_fusion": false }` → returns answer, detected intent, LangGraph trace, and Parent/Child citation chunks.
- `POST /ingest` — re-chunks `docs/` and rebuilds SQLite + ChromaDB, then refreshes the cached retriever.

---

## Observability with LangSmith (Optional)

Because the agent uses standard LangChain and LangGraph, you can stream full execution traces to **[smith.langchain.com](https://smith.langchain.com)** without any code changes—just set these in `.env`:

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_pt_your_key_here
LANGSMITH_PROJECT=rag-informer
```

---

## Evaluations (`evals/golden_eval_set.json`)

The 25-question golden set covers `rule` (8), `policy` (6), `procedure` (6), `multi` cross-document comparisons (4), and `out_of_scope` refusal (1).

```bash
# Retrieval recall only (fast, no LLM calls)
python scripts/eval_retrieval.py --top-parents 4
python scripts/eval_retrieval.py --top-parents 2 --rerank

# Full LangGraph + local Ollama LLM-as-judge eval
python scripts/eval_agent.py --think
python scripts/eval_agent.py --rag-fusion --rerank --think
```

### Observed Results

**Retrieval Recall (`24` in-scope questions, `BAAI/bge-small-en-v1.5` + BM25):**

| Setting | Recall@4 | Recall@2 | Recall@2 (`--rerank`) |
| :--- | :--- | :--- | :--- |
| Oracle `doc_type` filter | **100.0%** | **95.8%** | **95.8%** *(resolved `q22`)* |
| Unfiltered (all docs) | **100.0%** | 91.7% | 91.7% |

**Full Agent (`Ollama qwen3:8b`, `--think`, `25` questions):**

| Run Configuration | Router Accuracy | Retrieval Recall | Judge Faithfulness | Judge Accuracy |
| :--- | :--- | :--- | :--- | :--- |
| Phase 3 Baseline (`--think`, initial truncated-judge run) | **92.0%** (23/25) | **100.0%** (25/25) | 72.0% *(pre-fix)* | 80.0% *(pre-fix)* |
| Phase 5 (`--rag-fusion --rerank --think`, judge `reasoning=False`, `487.3s`) | **92.0%** (23/25) | **96.0%** (24/25) | **96.0%** (24/25) | **96.0%** (24/25) |

---

## Project Layout

No editable package install is needed—scripts add `src/` to `sys.path` directly.

```text
rag-informer/
├── docs/                                # Input PDFs (rule / policy / procedure in filename)
│   ├── IT-rules.pdf
│   ├── National_cyber_security_policy-2013_0.pdf
│   └── procedures.pdf
├── evals/
│   └── golden_eval_set.json             # 25 ground-truth Q&A pairs across all 3 doc types
├── scripts/
│   ├── ingest.py                        # Clean -> Parent/Child chunk -> SQLite + ChromaDB
│   ├── test_retrieve.py                 # CLI smoke test for Hybrid Parent-Child retrieval
│   ├── ask.py                           # CLI for LangGraph agent (--think, --rerank, --rag-fusion)
│   ├── eval_retrieval.py                # Retrieval Recall@k evaluator
│   └── eval_agent.py                    # End-to-end LangGraph + LLM-as-judge evaluator
├── src/rag_informer/
│   ├── config.py                        # Loads .env into typed Settings
│   ├── llm_factory.py                   # Ollama/Groq LLM + HuggingFace embeddings & reranker
│   ├── ingestion/
│   │   ├── models.py                    # ParentChunk & ChildChunk dataclasses
│   │   ├── pdf_loader.py                # PDF extraction + doc-type-specific cleanup
│   │   ├── chunkers.py                  # Rules, Policy, and Procedure chunkers
│   │   └── pipeline.py                  # Shared ingestion & indexing pipeline
│   ├── storage/
│   │   └── parent_store.py              # SQLite store (parents + children tables)
│   ├── retrieval/
│   │   └── hybrid_retriever.py          # ChromaDB + BM25 + RRF + Reranker + RAG-Fusion
│   ├── agent/
│   │   ├── state.py                     # LangGraph state & structured output schemas
│   │   ├── prompts.py                   # Router, Expansion, Grader, and Generator prompts
│   │   └── graph.py                     # Compiled LangGraph workflow
│   ├── api/
│   │   ├── schemas.py                   # FastAPI Pydantic request/response models
│   │   └── main.py                      # FastAPI backend (/health, /query, /ingest)
│   └── ui/
│       └── app.py                       # Streamlit chat + chunk inspector UI
├── data/                                # Generated locally (gitignored)
│   ├── chroma_db/                       # ChromaDB vector index (child chunk embeddings)
│   └── rag_store.db                     # SQLite database (parents + children + FK links)
├── .env.example
├── requirements.txt
└── README.md
