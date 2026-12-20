"""Persistent vector store.

* SQLite  (chunks.db)   -> source of truth: documents, chunk text, metadata AND raw embeddings
* FAISS   (faiss.index) -> fast ANN/exact search structure, saved to disk after every change

Because embeddings are also kept in SQLite, the FAISS index can always be rebuilt
automatically if the index file is missing, corrupted, or out of sync.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional, Sequence

import faiss
import numpy as np

_SQLITE_BIND_LIMIT = 900


@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    chunk_idx: int
    page: Optional[int]
    text: str
    chunk_strategy: str = "semantic"


class VectorStore:
    def __init__(self, index_dir: Path, dim: int):
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.index_path = self.dir / "faiss.index"
        self.lock = threading.RLock()
        self._batch_depth = 0
        self._dirty = False
        self.conn = sqlite3.connect(self.dir / "chunks.db", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()
        self.index = self._load_or_rebuild()

    # ------------------------------------------------------------------ setup
    def _init_db(self) -> None:
        with self.lock:
            self.conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS documents(
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    sha256 TEXT NOT NULL,
                    n_chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    chunk_strategy TEXT NOT NULL DEFAULT 'semantic',
                    chunk_params TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS chunks(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_idx INTEGER NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                """
            )
            cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(documents)").fetchall()}
            migrated = False
            if "chunk_strategy" not in cols:
                self.conn.execute(
                    "ALTER TABLE documents ADD COLUMN chunk_strategy TEXT NOT NULL DEFAULT 'semantic'"
                )
                migrated = True
            if "chunk_params" not in cols:
                self.conn.execute(
                    "ALTER TABLE documents ADD COLUMN chunk_params TEXT NOT NULL DEFAULT '{}'"
                )
                migrated = True
            if migrated:
                self.conn.commit()
            row = self.conn.execute("SELECT value FROM meta WHERE key='dim'").fetchone()
            if row is None:
                self.conn.execute("INSERT INTO meta VALUES('dim', ?)", (str(self.dim),))
                self.conn.commit()
            elif int(row["value"]) != self.dim:
                raise ValueError(
                    f"Existing index was built with EMBED_DIM={row['value']} but the current setting is "
                    f"{self.dim}. Set EMBED_DIM={row['value']} or delete the '{self.dir}' folder and re-ingest."
                )

    def _new_index(self) -> faiss.Index:
        # Inner product on L2-normalised vectors == cosine similarity.
        # IDMap2 lets us use SQLite chunk ids as FAISS ids and remove vectors by id.
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

    def _count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def _load_or_rebuild(self) -> faiss.Index:
        if self.index_path.exists():
            try:
                raw = np.frombuffer(self.index_path.read_bytes(), dtype=np.uint8)
                idx = faiss.deserialize_index(raw)
                if idx.d == self.dim and idx.ntotal == self._count():
                    return idx
            except Exception:
                pass
        return self.rebuild_index()

    def rebuild_index(self) -> faiss.Index:
        with self.lock:
            idx = self._new_index()
            rows = self.conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
            if rows:
                ids = np.asarray([r["id"] for r in rows], dtype=np.int64)
                vecs = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
                idx.add_with_ids(np.ascontiguousarray(vecs), ids)
            self.index = idx
            self._save()
            return idx

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        # Serialize in memory via memoryview so Python handles Unicode paths with zero copy.
        buf = faiss.serialize_index(self.index)
        with open(tmp, "wb") as f:
            f.write(memoryview(buf))
        os.replace(tmp, self.index_path)  # atomic swap -> never a half-written index
        self._dirty = False

    def _save_if_needed(self) -> None:
        if self._batch_depth > 0:
            self._dirty = True
        else:
            self._save()

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Defer FAISS disk serialization until the outermost batch completes."""
        with self.lock:
            self._batch_depth += 1
        try:
            yield
        finally:
            with self.lock:
                self._batch_depth -= 1
                if self._batch_depth == 0 and self._dirty:
                    self._save()

    def reload(self) -> None:
        """Re-sync from disk (e.g. after ingesting via CLI in another process)."""
        with self.lock:
            self.index = self._load_or_rebuild()

    # ------------------------------------------------------------------ writes
    def _delete_document_records(self, name: str) -> bool:
        row = self.conn.execute("SELECT doc_id FROM documents WHERE name=?", (name,)).fetchone()
        if row is None:
            return False
        ids = [r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE doc_id=?", (row["doc_id"],))]
        if ids:
            self.index.remove_ids(np.asarray(ids, dtype=np.int64))
        self.conn.execute("DELETE FROM documents WHERE doc_id=?", (row["doc_id"],))
        return True

    def add_document(
        self,
        name: str,
        sha256: str,
        pieces: list[dict],
        embeddings: np.ndarray,
        *,
        chunk_strategy: str = "semantic",
        chunk_params: Optional[dict] = None,
    ) -> int:
        """pieces: [{'text','page','chunk_idx'}]. Replaces any existing doc with the same name."""
        assert len(pieces) == len(embeddings)
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        params_json = json.dumps(chunk_params or {}, sort_keys=True)
        with self.lock:
            self._delete_document_records(name)
            cur = self.conn.cursor()
            cur.execute(
                "INSERT INTO documents(name, sha256, n_chunks, created_at, chunk_strategy, chunk_params) "
                "VALUES(?,?,?,?,?,?)",
                (
                    name,
                    sha256,
                    len(pieces),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    chunk_strategy,
                    params_json,
                ),
            )
            doc_id = cur.lastrowid
            rows_to_insert = [
                (doc_id, p["chunk_idx"], p.get("page"), p["text"], emb.tobytes())
                for p, emb in zip(pieces, embeddings)
            ]
            cur.executemany(
                "INSERT INTO chunks(doc_id, chunk_idx, page, text, embedding) VALUES(?,?,?,?,?)",
                rows_to_insert,
            )
            ids = [
                r[0]
                for r in cur.execute("SELECT id FROM chunks WHERE doc_id=? ORDER BY id", (doc_id,)).fetchall()
            ]
            self.conn.commit()
            if ids:
                self.index.add_with_ids(embeddings, np.asarray(ids, dtype=np.int64))
            self._save_if_needed()
            return doc_id

    def delete_document(self, name: str) -> bool:
        with self.lock:
            deleted = self._delete_document_records(name)
            if not deleted:
                return False
            self.conn.commit()
            self._save_if_needed()
            return True

    # ------------------------------------------------------------------ reads
    def vector_count(self) -> int:
        with self.lock:
            return int(self.index.ntotal)

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        with self.lock:
            if self.index.ntotal == 0 or k <= 0:
                return []
            q = np.ascontiguousarray(qvec.reshape(1, -1), dtype=np.float32)
            scores, ids = self.index.search(q, min(k, self.index.ntotal))
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def get_chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        clean_ids = [int(i) for i in ids]
        out: dict[int, Chunk] = {}
        with self.lock:
            for start in range(0, len(clean_ids), _SQLITE_BIND_LIMIT):
                batch_ids = clean_ids[start : start + _SQLITE_BIND_LIMIT]
                q = ",".join("?" * len(batch_ids))
                rows = self.conn.execute(
                    f"""SELECT c.id, c.doc_id, d.name, c.chunk_idx, c.page, c.text, d.chunk_strategy
                        FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE c.id IN ({q})""",
                    batch_ids,
                ).fetchall()
                for r in rows:
                    out[r["id"]] = Chunk(
                        r["id"],
                        r["doc_id"],
                        r["name"],
                        r["chunk_idx"],
                        r["page"],
                        r["text"],
                        r["chunk_strategy"],
                    )
        return out

    def get_embeddings(self, ids: list[int]) -> dict[int, np.ndarray]:
        """Fetch stored float32 embeddings from SQLite for chunk IDs (used by MMR)."""
        if not ids:
            return {}
        clean_ids = [int(i) for i in ids]
        out: dict[int, np.ndarray] = {}
        with self.lock:
            for start in range(0, len(clean_ids), _SQLITE_BIND_LIMIT):
                batch_ids = clean_ids[start : start + _SQLITE_BIND_LIMIT]
                q = ",".join("?" * len(batch_ids))
                rows = self.conn.execute(
                    f"SELECT id, embedding FROM chunks WHERE id IN ({q})",
                    batch_ids,
                ).fetchall()
                for r in rows:
                    out[r["id"]] = np.frombuffer(r["embedding"], dtype=np.float32).copy()
        return out

    def filter_chunk_ids(
        self,
        *,
        doc_names: Optional[Sequence[str]] = None,
        strategies: Optional[Sequence[str]] = None,
    ) -> Optional[set[int]]:
        """Return matching chunk IDs for metadata filters, or None when no filter is active."""
        clauses: list[str] = []
        params: list[str] = []
        if doc_names:
            clean_docs = [d for d in doc_names if d]
            if not clean_docs:
                return set()
            clauses.append(f"d.name IN ({','.join('?' * len(clean_docs))})")
            params.extend(clean_docs)
        if strategies:
            clean_strats = [s.strip().lower() for s in strategies if s and s.strip()]
            if not clean_strats:
                return set()
            clauses.append(f"d.chunk_strategy IN ({','.join('?' * len(clean_strats))})")
            params.extend(clean_strats)
        if not clauses:
            return None
        where_sql = " AND ".join(clauses)
        with self.lock:
            rows = self.conn.execute(
                f"SELECT c.id FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE {where_sql}",
                params,
            ).fetchall()
        return {int(r[0]) for r in rows}

    def all_texts(self) -> list[tuple[int, str]]:
        with self.lock:
            return [(r["id"], r["text"]) for r in self.conn.execute("SELECT id, text FROM chunks ORDER BY id")]

    def signature(self) -> tuple[int, int]:
        """Cheap fingerprint of corpus state; used to invalidate the BM25 index."""
        with self.lock:
            r = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
            return int(r[0]), int(r[1])

    def get_document(self, name: str) -> Optional[dict]:
        with self.lock:
            r = self.conn.execute("SELECT * FROM documents WHERE name=?", (name,)).fetchone()
            return dict(r) if r else None

    def list_documents(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM documents ORDER BY created_at DESC")]

    def stats(self) -> dict:
        with self.lock:
            n_docs = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            return {"documents": n_docs, "chunks": self._count(), "vectors": int(self.index.ntotal), "dim": self.dim}

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
