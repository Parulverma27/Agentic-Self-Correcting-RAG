"""
Phase 2 & 4: Persistent SQLite Workspace, Document, Query History & Feedback Store.
Ensures uploaded documents survive container/server restarts and automatically
hydrates the in-memory FAISS vector_store on startup.
"""
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.schemas import DocumentChunk
from app.utils import logger

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "data", "raglab_workspaces.db"
)


class WorkspaceStore:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    workspace TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    page_count INTEGER NOT NULL DEFAULT 1,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    workspace TEXT NOT NULL,
                    page INTEGER NOT NULL DEFAULT 1,
                    section TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS query_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace TEXT NOT NULL,
                    query TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    nli_faithfulness REAL,
                    latency_ms REAL NOT NULL,
                    llm_calls INTEGER NOT NULL DEFAULT 0,
                    abstained INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    history_id INTEGER,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    rating TEXT NOT NULL,
                    reason TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_document(
        self,
        workspace: str,
        filename: str,
        chunks: List[DocumentChunk],
        page_count: int = 1,
        size_bytes: int = 0,
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        ext = (filename.rsplit(".", 1)[-1] if "." in filename else "txt").lower()
        doc_id = hashlib.sha1(f"{workspace}||{filename}".encode("utf-8")).hexdigest()[:12]

        with self._conn() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute(
                """
                INSERT INTO documents (doc_id, workspace, filename, file_type, page_count, chunk_count, size_bytes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, workspace, filename, ext, page_count, len(chunks), size_bytes, now),
            )
            for c in chunks:
                meta = dict(c.metadata or {})
                meta["doc_id"] = doc_id
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks (chunk_id, doc_id, workspace, page, section, text, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c.chunk_id,
                        doc_id,
                        workspace,
                        int(meta.get("page", 1)),
                        str(meta.get("section", "")),
                        c.text,
                        json.dumps(meta),
                    ),
                )
        return {
            "doc_id": doc_id,
            "workspace": workspace,
            "filename": filename,
            "file_type": ext,
            "page_count": page_count,
            "chunk_count": len(chunks),
            "size_bytes": size_bytes,
            "created_at": now,
        }

    def list_documents(self, workspace: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if workspace:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE workspace = ? ORDER BY created_at DESC",
                    (workspace,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> Optional[str]:
        with self._conn() as conn:
            row = conn.execute("SELECT workspace FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            if not row:
                return None
            ws = row["workspace"]
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return ws

    def load_workspace_chunks(self, workspace: str) -> List[DocumentChunk]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT chunk_id, workspace, text, metadata_json FROM chunks WHERE workspace = ? ORDER BY rowid ASC",
                (workspace,),
            ).fetchall()
            out: List[DocumentChunk] = []
            for r in rows:
                meta = json.loads(r["metadata_json"]) if r["metadata_json"] else {}
                out.append(DocumentChunk(chunk_id=r["chunk_id"], domain=r["workspace"], text=r["text"], metadata=meta))
            return out

    def hydrate_vector_store(self) -> int:
        """Reloads all persisted workspace documents into vector_store on backend startup."""
        from app.vector_store import vector_store
        with self._conn() as conn:
            workspaces = [r["workspace"] for r in conn.execute("SELECT DISTINCT workspace FROM documents").fetchall()]
        total_chunks = 0
        for ws in workspaces:
            chunks = self.load_workspace_chunks(ws)
            if chunks:
                vector_store.set_chunks(ws, chunks)
                total_chunks += len(chunks)
        if total_chunks:
            logger.info("Hydrated %d persisted chunks across %d workspaces from SQLite.", total_chunks, len(workspaces))
        return total_chunks

    def log_query(
        self,
        workspace: str,
        query: str,
        strategy: str,
        answer: str,
        latency_ms: float,
        llm_calls: int = 0,
        abstained: bool = False,
        nli_faithfulness: Optional[float] = None,
    ) -> int:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_history (workspace, query, strategy, answer, nli_faithfulness, latency_ms, llm_calls, abstained, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (workspace, query, strategy, answer, nli_faithfulness, round(latency_ms, 2), llm_calls, int(abstained), now),
            )
            return int(cur.lastrowid)

    def get_history(self, limit: int = 50, workspace: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            if workspace:
                rows = conn.execute(
                    "SELECT * FROM query_history WHERE workspace = ? ORDER BY id DESC LIMIT ?",
                    (workspace, limit),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM query_history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def save_feedback(
        self,
        query: str,
        answer: str,
        strategy: str,
        rating: str,
        reason: str = "",
        history_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._conn() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (history_id, query, answer, strategy, rating, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (history_id, query, answer, strategy, rating, reason, now),
            )
            return {"id": int(cur.lastrowid), "rating": rating, "created_at": now}

    def list_feedback(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]


workspace_store = WorkspaceStore()
