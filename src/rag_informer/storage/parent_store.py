"""SQLite-backed relational store for Parent and Child chunks."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Iterator

from rag_informer.ingestion.models import ChildChunk, ParentChunk


class ParentStore:
    """SQLite store holding `parents` and `children` linked via `parent_id` FK."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS parents (
                parent_id     TEXT PRIMARY KEY,
                doc_type      TEXT NOT NULL,
                source        TEXT NOT NULL,
                section       TEXT NOT NULL,
                text          TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS children (
                chunk_id      TEXT PRIMARY KEY,
                parent_id     TEXT NOT NULL REFERENCES parents(parent_id) ON DELETE CASCADE,
                doc_type      TEXT NOT NULL,
                source        TEXT NOT NULL,
                section       TEXT NOT NULL,
                text          TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_children_parent_id ON children(parent_id);
            CREATE INDEX IF NOT EXISTS idx_children_doc_type ON children(doc_type);
            """
        )

    def save_corpus(
        self, parents: Iterable[ParentChunk], children: Iterable[ChildChunk]
    ) -> None:
        """Replace stored parents and children atomically inside one transaction."""
        parent_rows = [
            (
                p.parent_id,
                p.doc_type,
                p.source,
                p.section,
                p.text,
                json.dumps(p.metadata, ensure_ascii=False),
            )
            for p in parents
        ]
        child_rows = [
            (
                c.chunk_id,
                c.parent_id,
                c.doc_type,
                c.source,
                c.section,
                c.text,
                json.dumps(c.metadata, ensure_ascii=False),
            )
            for c in children
        ]

        with self._connect() as conn:
            self._init_schema(conn)
            conn.execute("DELETE FROM children;")
            conn.execute("DELETE FROM parents;")
            conn.executemany(
                """
                INSERT INTO parents (parent_id, doc_type, source, section, text, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                parent_rows,
            )
            conn.executemany(
                """
                INSERT INTO children (chunk_id, parent_id, doc_type, source, section, text, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                child_rows,
            )

    def _require_db(self) -> None:
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"SQLite store not found at {self.db_path}. Run scripts/ingest.py first."
            )

    def get(self, parent_id: str) -> ParentChunk | None:
        self._require_db()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM parents WHERE parent_id = ?", (parent_id,)
            ).fetchone()
        return self._row_to_parent(row) if row else None

    def get_many(self, parent_ids: list[str]) -> list[ParentChunk]:
        """Resolve unique parent_ids while preserving input rank order."""
        if not parent_ids:
            return []
        self._require_db()
        unique_ids = list(dict.fromkeys(parent_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM parents WHERE parent_id IN ({placeholders})",
                unique_ids,
            ).fetchall()
        by_id = {row["parent_id"]: self._row_to_parent(row) for row in rows}
        return [by_id[pid] for pid in unique_ids if pid in by_id]

    def get_children(self, doc_types: list[str] | None = None) -> list[dict[str, Any]]:
        """Fetch child records (optionally filtered by doc_type) for BM25 search."""
        self._require_db()
        with self._connect() as conn:
            if doc_types:
                placeholders = ",".join("?" for _ in doc_types)
                rows = conn.execute(
                    f"SELECT chunk_id, parent_id, doc_type, source, section, text "
                    f"FROM children WHERE doc_type IN ({placeholders})",
                    doc_types,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT chunk_id, parent_id, doc_type, source, section, text FROM children"
                ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, int]:
        """Return counts of stored parent and child rows."""
        self._require_db()
        with self._connect() as conn:
            p_count = conn.execute("SELECT COUNT(*) FROM parents").fetchone()[0]
            c_count = conn.execute("SELECT COUNT(*) FROM children").fetchone()[0]
        return {"parents": p_count, "children": c_count}

    @staticmethod
    def _row_to_parent(row: sqlite3.Row) -> ParentChunk:
        return ParentChunk(
            parent_id=row["parent_id"],
            doc_type=row["doc_type"],
            source=row["source"],
            section=row["section"],
            text=row["text"],
            metadata=json.loads(row["metadata_json"]),
        )
