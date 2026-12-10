"""Factory helpers to instantiate chat LLMs and local embedding models."""

from __future__ import annotations

from typing import Any

from rag_informer.config import Settings, get_settings


def build_chat_llm(
    settings: Settings | None = None,
    *,
    reasoning: bool | None = False,
) -> Any:
    """Create a LangChain chat model from local Ollama or Groq."""
    cfg = settings or get_settings()

    if cfg.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=cfg.llm_model,
            base_url=cfg.ollama_base_url,
            temperature=cfg.llm_temperature,
            num_ctx=cfg.ollama_num_ctx,
            reasoning=reasoning,
        )

    if cfg.llm_provider == "groq":
        from langchain_groq import ChatGroq

        if not cfg.groq_api_key:
            raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq")
        return ChatGroq(
            model=cfg.llm_model,
            groq_api_key=cfg.groq_api_key,
            temperature=cfg.llm_temperature,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER={cfg.llm_provider!r}. Expected 'ollama' or 'groq'."
    )


def build_embeddings(settings: Settings | None = None) -> Any:
    """Create the local embedding model (Hugging Face or Ollama)."""
    cfg = settings or get_settings()

    if cfg.embedding_provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name=cfg.embedding_model,
            model_kwargs={"device": cfg.embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )

    if cfg.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=cfg.embedding_model,
            base_url=cfg.ollama_base_url,
        )

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER={cfg.embedding_provider!r}. Expected 'huggingface' or 'ollama'."
    )


def build_reranker(settings: Settings | None = None) -> Any:
    """Create a local Hugging Face Cross-Encoder reranker via sentence-transformers."""
    from sentence_transformers import CrossEncoder

    cfg = settings or get_settings()
    return CrossEncoder(cfg.reranker_model, device=cfg.reranker_device)
