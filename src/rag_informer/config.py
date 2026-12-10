"""Application configuration loaded from environment variables and .env."""

from dataclasses import dataclass
from pathlib import Path
import os

try:
    from dotenv import load_dotenv
except ImportError:  # Allow running pure-stdlib ingestion inspection without dotenv
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Central settings for ingestion, retrieval, embeddings, and LLM routing."""

    llm_provider: str
    llm_model: str
    llm_temperature: float
    groq_api_key: str
    ollama_base_url: str
    ollama_num_ctx: int
    embedding_provider: str
    embedding_model: str
    embedding_device: str
    reranker_model: str
    reranker_device: str
    docs_dir: Path
    chroma_dir: Path
    sqlite_db_path: Path
    chroma_collection: str


def _resolve_path(raw: str, default_rel: str) -> Path:
    path = Path(raw or default_rel)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def get_settings() -> Settings:
    """Load settings from `.env` (if present) and environment variables."""
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env")

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "qwen3:8b").strip(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "16384")),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "huggingface").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "cuda").strip(),
        reranker_model=os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base").strip(),
        reranker_device=os.getenv("RERANKER_DEVICE", os.getenv("EMBEDDING_DEVICE", "cpu")).strip(),
        docs_dir=_resolve_path(os.getenv("DOCS_DIR", ""), "docs"),
        chroma_dir=_resolve_path(os.getenv("CHROMA_DIR", ""), "data/chroma_db"),
        sqlite_db_path=_resolve_path(
            os.getenv("SQLITE_DB_PATH", ""), "data/rag_store.db"
        ),
        chroma_collection=os.getenv("CHROMA_COLLECTION", "gov_docs").strip(),
    )
