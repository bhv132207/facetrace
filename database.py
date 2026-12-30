"""SQLite persistence layer for FaceTrace people, embeddings, and case history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    """Thin SQLite wrapper storing people, AdaFace embeddings, and case history."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS people (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    gender TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    embedding BLOB,
                    embedding_dim INTEGER DEFAULT 0,
                    embedding_model TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    original_image_path TEXT NOT NULL,
                    mask_image_path TEXT,
                    reconstructed_image_path TEXT,
                    guesses_json TEXT,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    progress_step TEXT,
                    mode TEXT NOT NULL DEFAULT 'DEMO_MODE',
                    top_candidate TEXT,
                    top_score REAL,
                    top_score_reconstructed REAL,
                    top_score_original REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    # ==================== PEOPLE ====================
    def add_person(
        self,
        *,
        person_id: str,
        name: str,
        age: int,
        gender: str,
        image_path: str,
        embedding: np.ndarray | None = None,
        embedding_model: str | None = None,
    ) -> Dict[str, Any]:
        emb_blob: bytes | None = None
        emb_dim = 0
        if embedding is not None:
            arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
            emb_blob = arr.tobytes()
            emb_dim = int(arr.size)

        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO people (
                    id, name, age, gender, image_path,
                    embedding, embedding_dim, embedding_model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (person_id, name, age, gender, image_path, emb_blob, emb_dim, embedding_model, now),
            )
        return self.get_person(person_id)  # type: ignore[return-value]

    def get_person(self, person_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM people WHERE id = ?", (person_id,)).fetchone()
        return self._row_to_person(row, include_embedding=False) if row else None

    def list_people(self, query: str = "", include_embedding: bool = False) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        with self._connect() as conn:
            if q:
                like = f"%{q}%"
                rows = conn.execute(
                    """
                    SELECT * FROM people
                    WHERE LOWER(name) LIKE ? OR LOWER(id) LIKE ?
                    ORDER BY created_at DESC
                    """,
                    (like, like),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM people ORDER BY created_at DESC").fetchall()
        return [self._row_to_person(r, include_embedding=include_embedding) for r in rows]

    def delete_person(self, person_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM people WHERE id = ?", (person_id,)).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM people WHERE id = ?", (person_id,))
        return self._row_to_person(row, include_embedding=False)

    def _row_to_person(self, row: sqlite3.Row, include_embedding: bool = False) -> Dict[str, Any]:
        item: Dict[str, Any] = {
            "id": row["id"],
            "name": row["name"],
            "age": row["age"],
            "gender": row["gender"],
            "image_path": row["image_path"],
            "has_embedding": row["embedding"] is not None,
            "embedding_model": row["embedding_model"],
            "created_at": row["created_at"],
        }
        if include_embedding:
            if row["embedding"] is not None:
                item["embedding"] = np.frombuffer(row["embedding"], dtype=np.float32)
            else:
                item["embedding"] = None
        return item

    # ==================== CASES / HISTORY ====================
    def create_case(
        self,
        *,
        case_id: str,
        original_image_path: str,
        mask_image_path: str | None = None,
        mode: str = "DEMO_MODE",
    ) -> Dict[str, Any]:
        now = _utc_now()
        today = now[:10]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cases (
                    case_id, date, original_image_path, mask_image_path,
                    status, progress, progress_step, mode, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (case_id, today, original_image_path, mask_image_path, "Processing", 0, "Queued", mode, now, now),
            )
        return self.get_case(case_id)  # type: ignore[return-value]

    def update_case(self, case_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
        if not fields:
            return self.get_case(case_id)

        allowed = {
            "reconstructed_image_path",
            "guesses_json",
            "status",
            "progress",
            "progress_step",
            "mode",
            "top_candidate",
            "top_score",
            "top_score_reconstructed",
            "top_score_original",
        }
        updates = {k: v for k, v in fields.items() if k in allowed}
        if "guesses_json" in updates and not isinstance(updates["guesses_json"], str):
            updates["guesses_json"] = json.dumps(updates["guesses_json"])
        updates["updated_at"] = _utc_now()

        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        values = list(updates.values()) + [case_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE cases SET {set_clause} WHERE case_id = ?", values)
        return self.get_case(case_id)

    def get_case(self, case_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        return self._row_to_case(row) if row else None

    def list_history(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM cases ORDER BY created_at DESC").fetchall()
        return [self._row_to_case(r) for r in rows]

    def next_case_id(self) -> str:
        year = datetime.now(timezone.utc).year
        prefix = f"FT-{year}-"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM cases WHERE case_id LIKE ?", (f"{prefix}%",)
            ).fetchone()
        seq = int(row["cnt"]) + 1 if row else 1
        return f"{prefix}{seq:03d}"

    def _row_to_case(self, row: sqlite3.Row) -> Dict[str, Any]:
        guesses: List[str] = []
        if row["guesses_json"]:
            try:
                guesses = json.loads(row["guesses_json"])
            except json.JSONDecodeError:
                guesses = []
        return {
            "case_id": row["case_id"],
            "date": row["date"],
            "original_image_path": row["original_image_path"],
            "mask_image_path": row["mask_image_path"],
            "reconstructed_image_path": row["reconstructed_image_path"],
            "guesses": guesses,
            "status": row["status"],
            "progress": row["progress"],
            "progress_step": row["progress_step"],
            "mode": row["mode"],
            "top_candidate": row["top_candidate"] or "—",
            "top_score": row["top_score"] if row["top_score"] is not None else 0,
            "top_score_reconstructed": row["top_score_reconstructed"],
            "top_score_original": row["top_score_original"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
