"""Data models for Parent and Child chunks used in Parent-Child RAG."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ParentChunk:
    """Coarse structural section returned to the LLM for complete context."""

    parent_id: str
    doc_type: str  # "rule" | "policy" | "procedure"
    source: str
    section: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ChildChunk:
    """Fine-grained chunk indexed in ChromaDB and BM25 with a parent_id link."""

    chunk_id: str
    parent_id: str
    doc_type: str  # "rule" | "policy" | "procedure"
    source: str
    section: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def full_metadata(self) -> dict[str, Any]:
        """Return flat Chroma-compatible metadata including parent_id linkage."""
        meta: dict[str, Any] = {
            "chunk_id": self.chunk_id,
            "parent_id": self.parent_id,
            "doc_type": self.doc_type,
            "source": self.source,
            "section": self.section,
        }
        for key, value in self.metadata.items():
            if isinstance(value, (str, int, float, bool)):
                meta[key] = value
            elif value is not None:
                meta[key] = str(value)
        return meta
