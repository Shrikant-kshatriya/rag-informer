# RAG-Informer

A learning-focused, modular RAG system over three types of Indian government documents (**rule**, **policy**, **procedure**) using **LangChain**, **LangGraph**, **ChromaDB**, **SQLite**, **BM25**, **Hugging Face** local embeddings, and **Ollama** (or optional Groq).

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
│   ├── ask.py                           # CLI for Phase 3 LangGraph agent
│   ├── eval_retrieval.py                # Phase 2 retrieval recall evaluator
│   └── eval_agent.py                    # Phase 3 LangGraph + LLM-as-judge evaluator
├── src/rag_informer/
│   ├── config.py                        # Loads .env into typed Settings
│   ├── llm_factory.py                   # Ollama / Groq LLM + HuggingFace / Ollama embeddings
│   ├── ingestion/
│   │   ├── models.py                    # ParentChunk & ChildChunk dataclasses
│   │   ├── pdf_loader.py                # PDF extraction + doc-type-specific cleanup
│   │   ├── chunkers.py                  # Rules, Policy, and Procedure chunkers
│   │   └── pipeline.py                  # Shared ingestion & indexing pipeline
│   ├── storage/
│   │   └── parent_store.py              # SQLite store (parents + children tables)
│   ├── retrieval/
│   │   └── hybrid_retriever.py          # ChromaDB dense + SQLite BM25 + RRF -> Parents
│   ├── agent/
│   │   ├── state.py                     # LangGraph state & structured output schemas
│   │   ├── prompts.py                   # Router, Grader, and Generator prompts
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
```

---

## Chunking Structure by Document Type

Each PDF uses a tailored **Parent–Child chunking** strategy so retrieval stays sharp (small child chunks) while the LLM still receives full context (larger parent chunks):

| `doc_type` | Source File | Parent Chunk Boundary | Child Chunk Boundary | Special Cleanup |
| :--- | :--- | :--- | :--- | :--- |
| **`rule`** | `IT-rules.pdf` | `PART` / Rule / Sub-rule `(1)`, `(2)` / grouped clauses (capped around ~4.5k chars) | Clause markers `(a)`, `(b)` + recursive fallback (~1.1k chars) | Strips bottom-of-page Gazette amendment footnotes (`Subs. by G.S.R. ...`, repealed text) & `Page X of Y` |
| **`policy`** | `National_cyber_security_policy-2013_0.pdf` | Top-level sections (`Preamble`, `I–II`, `III. Objectives`, `IV.A`–`IV.N`, `V.`) | Paragraph & sentence-aware splits (~900 chars) | Strips `Page X of Y` and short footnote markers |
| **`procedure`** | `procedures.pdf` | Full workflow channel (`OSCs`, `Approach Intermediaries`, `NCRP`, `LEAs`, `General Coordination`) | Stages (`Reporting:` vs `Action to be taken:`) & lettered steps (~1k chars) | Strips recurring `SOP NCII vers.1`, ministry footer, `Page X of Y` |

Every child chunk text is prefixed with a breadcrumb header before embedding/indexing:
```text
[IT-rules.pdf | RULE | 3. (1) Due diligence... ((d))]
<actual clause text>
```

---

## How Vector DB (ChromaDB) & SQLite Connect

We use **two complementary local stores** linked by **`chunk_id`** and **`parent_id`**:

```text
                       ┌───────────────────────────────┐
                       │     SQLite (data/rag_store.db) │
                       │                                │
                       │  parents (PK: parent_id)       │◄────┐
                       │   - parent_id, doc_type,       │     │ FK: parent_id
                       │     source, section, text      │     │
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

### Database Schema (`data/rag_store.db`)
- **`parents`**
  - `parent_id TEXT PRIMARY KEY` (e.g. `rule_06_01_3_1_due_diligence...`)
  - `doc_type TEXT NOT NULL` (`rule` | `policy` | `procedure`)
  - `source TEXT NOT NULL`, `section TEXT NOT NULL`, `text TEXT NOT NULL`, `metadata_json TEXT NOT NULL`
- **`children`**
  - `chunk_id TEXT PRIMARY KEY` (e.g. `rule_06_01_3_1_due_diligence...__c004`)
  - `parent_id TEXT NOT NULL REFERENCES parents(parent_id) ON DELETE CASCADE`
  - `doc_type TEXT NOT NULL`, `source TEXT NOT NULL`, `section TEXT NOT NULL`, `text TEXT NOT NULL`, `metadata_json TEXT NOT NULL`
  - Indexed on `parent_id` and `doc_type`

### Retrieval Flow at Query Time (`HybridParentRetriever`)
1. **Dense Search (ChromaDB):** Embeds the query with local Hugging Face (`BAAI/bge-small-en-v1.5`) and searches child vectors filtered by `{"doc_type": {"$in": doc_types}}`.
2. **Sparse Search (BM25 via SQLite):** Fetches child rows from SQLite `children` matching the same `doc_types` and scores exact keyword/rule-number matches (`BM25Okapi`).
3. **Fusion (RRF):** Combines Dense + BM25 child rankings using Reciprocal Rank Fusion (`1 / (60 + rank)`).
4. **Parent Resolution (SQLite):** Collects the top `parent_id`s in ranked order, queries `parents` in SQLite, deduplicates them, and returns each `ParentChunk` together with the exact `matched_children` (for citations and debugging).

---

## Quick Start (Phases 1 & 2)

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env

# 3. Inspect chunking + populate SQLite only (no ChromaDB indexing)
python scripts/ingest.py --inspect-only --show-samples

# 4. Full ingestion: populate SQLite + embed & index into ChromaDB
python scripts/ingest.py

# 5. Smoke-test Hybrid Parent-Child retrieval
python scripts/test_retrieve.py "Within how many hours must an intermediary remove NCII content?" --doc-types rule procedure
python scripts/test_retrieve.py "What is the national strategy for critical information infrastructure?" --doc-types policy
```

> **Note:** Changing `EMBEDDING_MODEL` in `.env` requires re-running `python scripts/ingest.py` so ChromaDB vectors match the new model.

---

## Phase 3: LangGraph Agent (`src/rag_informer/agent/`)

The LangGraph workflow in `src/rag_informer/agent/graph.py` connects the LLM (`Ollama qwen3:8b`) and `HybridParentRetriever`:

```text
START -> intent_router
           ├── (out_of_scope) ──> refuse_out_of_scope -> END
           └── (rule | policy | procedure | multi)
                   │
                   ▼
                retrieve -> grade_relevance
                              ├── (relevant) ────────────────────> generate -> END
                              ├── (irrelevant & retry_count == 0) -> fallback_unfiltered_retrieve ─┐
                              │                                       └──────────────────────────┘
                              └── (still irrelevant after retry) -> refuse_out_of_scope -> END
```

### Ask Questions from the CLI
Make sure Ollama is running (`ollama list` shows `qwen3:8b`) and `.env` has `LLM_PROVIDER=ollama` and `LLM_MODEL=qwen3:8b`:

```bash
python scripts/ask.py "Within how many hours must an intermediary remove NCII content under Rule 3(2)(b)?"
python scripts/ask.py "How can a victim report NCII through One Stop Centres?" --show-chunks
python scripts/ask.py "Compare the NCII takedown timeline in the Oct 2025 SOP vs Feb 2026 IT Rules." --think
python scripts/ask.py "What is the penalty for late GST return filing?"
```

### Evaluations (Golden 25-Question Set)
```bash
# Phase 2 retrieval recall baseline (fast, no LLM calls)
python scripts/eval_retrieval.py --top-parents 4

# Phase 3 full LangGraph agent + LLM-as-judge eval (use --limit 5 for a quick test)
python scripts/eval_agent.py --limit 5
python scripts/eval_agent.py --think
```

#### Baseline Results (`evals/golden_eval_set.json`)

**Phase 2 — Hybrid Retrieval (`BAAI/bge-small-en-v1.5` + BM25 + SQLite Parents, 24 in-scope questions):**

| Setting | Recall@4 | Recall@2 |
| :--- | :--- | :--- |
| Oracle `doc_type` filter | **100.0%** | **95.8%** |
| Unfiltered (all docs) | **100.0%** | 91.7% |

**Phase 3 — Full LangGraph Agent (`Ollama qwen3:8b`, `--think`, 25 questions incl. 1 out-of-scope):**

| Metric | Score | Notes |
| :--- | :--- | :--- |
| Router Accuracy | **92.0%** (23/25) | `q15` & `q19` routed to `multi` instead of `procedure` (both answered accurately) |
| Retrieval Recall | **100.0%** (25/25) | All 24 in-scope hit expected parents; `q25` refused out-of-scope |
| LLM-as-Judge Faithfulness | 72.0% *(initial run)* | Measured before removing the judge's `[:1200]` context truncation; re-run `eval_agent.py --think` to refresh |
| LLM-as-Judge Accuracy | 80.0% *(initial run)* | Same as above |

---

## Phase 4: FastAPI Backend + Streamlit UI

Run the backend and UI in two terminals (with `.venv` activated and Ollama running):

```bash
# Terminal 1 — Start FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn rag_informer.api.main:app --app-dir src --host 127.0.0.1 --port 8000

# Terminal 2 — Start Streamlit UI (opens at http://localhost:8501)
streamlit run src/rag_informer/ui/app.py
```

### API Endpoints
- `GET /health` — active LLM/embedding config plus SQLite and ChromaDB counts.
- `POST /query` — `{ "question": "...", "doc_types": null, "think": false, "use_reranker": false, "use_rag_fusion": false }` → returns answer, detected intent, LangGraph trace, and full Parent/Child citation chunks.
- `POST /ingest` — re-chunks `docs/` and rebuilds SQLite + ChromaDB, then refreshes the cached retriever.

---

## Phase 5: Cross-Encoder Reranker & RAG-Fusion

Both features can be toggled per request in Streamlit, FastAPI, `ask.py`, or the eval scripts:

1. **Cross-Encoder Reranker (`BAAI/bge-reranker-base` via `sentence-transformers`):**
   Retrieves a wider child pool (`top_k_children=16`) from ChromaDB + BM25 + RRF, scores `(query, child.text)` pairs jointly, and resolves the top reranked parents.
2. **RAG-Fusion (Multi-Query RRF):**
   Uses the LLM (`QueryVariants`) to generate 3 complementary phrasings (e.g., expanding acronyms like `NCII` to statutory language), runs Hybrid Search for each variant, fuses child rankings with RRF, and optionally reranks before parent lookup.

```bash
# CLI with both Phase 5 upgrades enabled
python scripts/ask.py "Compare the NCII takedown timeline in the Oct 2025 SOP vs Feb 2026 IT Rules." --rag-fusion --rerank --think

# Compare Phase 2 vs Phase 5 retrieval recall@2
python scripts/eval_retrieval.py --top-parents 2 --rerank

# Compare Phase 3 vs Phase 5 end-to-end eval
python scripts/eval_agent.py --rag-fusion --rerank --think
```

#### Phase 5 Results (`evals/golden_eval_set.json`)

**Retrieval Recall@2 with Cross-Encoder Reranking (`BAAI/bge-reranker-base`, 24 in-scope questions):**
- Oracle `doc_type` filter **Recall@2: `95.8%`** (resolved `q22`, missed `q09` due to short Vision/Mission sections)
- Unfiltered **Recall@2: `91.7%`**

**Full Agent (`Ollama qwen3:8b`, `--rag-fusion --rerank --think`, judge `reasoning=False`, 25 questions, `487.3s`):**

| Metric | Score | Notes |
| :--- | :--- | :--- |
| Router Accuracy | **92.0%** (23/25) | `q15` & `q19` routed to `multi` instead of `procedure` (both answered accurately) |
| Retrieval Recall | **96.0%** (24/25) | `q09` missed under Cross-Encoder reranking on short Vision/Mission headers (still refused faithfully) |
| LLM-as-Judge Faithfulness | **96.0%** (24/25) | Only `q22` flagged on a phrasing nuance |
| LLM-as-Judge Accuracy | **96.0%** (24/25) | Only `q09` missed due to retrieval |
