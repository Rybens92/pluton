"""FTS5-based search index for the organic dream wiki.

Indexes the contents of ~/.hermes/memories/dream/01_knowledge/ into a
SQLite database with FTS5 full-text search. Rebuilds on each dream cycle.
Supports keyword pre-filtering for the prefetch pipeline.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("pluton")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS summary_chunks (
    chunk_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name   TEXT NOT NULL,
    section     TEXT DEFAULT '',
    content     TEXT NOT NULL,
    char_offset INTEGER DEFAULT 0
);

CREATE VIRTUAL TABLE IF NOT EXISTS summary_fts
    USING fts5(content, section, content=summary_chunks, content_rowid=chunk_id);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON summary_chunks BEGIN
    INSERT INTO summary_fts(rowid, content, section)
        VALUES (new.chunk_id, new.content, new.section);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON summary_chunks BEGIN
    INSERT INTO summary_fts(summary_fts, rowid, content, section)
        VALUES ('delete', old.chunk_id, old.content, old.section);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON summary_chunks BEGIN
    INSERT INTO summary_fts(summary_fts, rowid, content, section)
        VALUES ('delete', old.chunk_id, old.content, old.section);
    INSERT INTO summary_fts(rowid, content, section)
        VALUES (new.chunk_id, new.content, new.section);
END;
"""


class DreamSearchIndex:
    """FTS5 search index over the dream summary files."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.RLock()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
                timeout=10.0,
            )
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
        return self._conn

    def rebuild(self, summary_dir: Path) -> int:
        """Rebuild the index from all files in summary_dir.

        Uses a single transaction (DELETE + INSERTs + commit) so the index
        is never left empty if the process crashes mid-rebuild.
        Returns number of chunks indexed.
        """
        conn = self._get_conn()
        chunk_count = 0
        if not summary_dir.is_dir():
            return 0

        with self._lock:
            conn.execute("DELETE FROM summary_chunks")

            for fpath in sorted(summary_dir.iterdir()):
                if not fpath.is_file() or fpath.name.startswith("."):
                    continue
                try:
                    text = fpath.read_text(encoding="utf-8")
                    fm = self._parse_frontmatter(text)
                    tag_prefix = ""
                    if fm.get("tags"):
                        tag_prefix = "Tags: " + " ".join(fm["tags"]) + "\n\n"
                except Exception:
                    continue

                chunks = self._split_into_chunks(text, max_chars=2000)
                if not chunks:
                    continue
                for i, chunk in enumerate(chunks):
                    effective_chunk = (tag_prefix + chunk) if i == 0 else chunk
                    section = self._extract_header(effective_chunk)
                    conn.execute(
                        "INSERT INTO summary_chunks (file_name, section, content, char_offset) "
                        "VALUES (?, ?, ?, ?)",
                        (fpath.name, section, effective_chunk, i * 2000),
                    )
                chunk_count += len(chunks)

            conn.commit()

        logger.info("Dream search index rebuilt: %d chunks from %s", chunk_count, summary_dir)
        return chunk_count

    def search(
        self,
        query: str,
        limit: int = 10,
        min_results: int = 3,
    ) -> List[str]:
        """Full-text search. Returns list of matching content strings.

        If FTS5 returns fewer than min_results, falls back to
        keyword substring matching.
        """
        if not query or not query.strip():
            return []

        conn = self._get_conn()

        # FTS5 search
        with self._lock:
            try:
                # Escape special FTS5 characters
                safe_query = self._escape_fts(query)
                rows = conn.execute(
                    """
                    SELECT sc.content
                    FROM summary_chunks sc
                    JOIN summary_fts fts ON fts.rowid = sc.chunk_id
                    WHERE summary_fts MATCH ?
                    ORDER BY fts.rank
                    LIMIT ?
                    """,
                    (safe_query, limit),
                ).fetchall()
                results = [row[0] for row in rows]
            except Exception as e:
                logger.debug("FTS5 search failed: %s", e)
                results = []

        # Fallback: keyword substring search
        if len(results) < min_results:
            results.extend(self._keyword_fallback(conn, query, limit - len(results)))

        return results

    def get_all_chunks(self, limit: int = 50) -> List[str]:
        """Get all indexed chunks (for LLM reasoning when FTS5 is empty)."""
        conn = self._get_conn()
        with self._lock:
            rows = conn.execute(
                "SELECT content FROM summary_chunks ORDER BY chunk_id LIMIT ?",
                (limit,),
            ).fetchall()
        return [row[0] for row in rows]

    def chunk_count(self) -> int:
        conn = self._get_conn()
        with self._lock:
            row = conn.execute("SELECT COUNT(*) FROM summary_chunks").fetchone()
            return row[0] if row else 0

    def close(self) -> None:
        if self._conn:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    # -- Helpers --

    @staticmethod
    def _split_into_chunks(text: str, max_chars: int = 2000) -> List[str]:
        """Split text into paragraph-level chunks, each up to max_chars."""
        paragraphs = text.split("\n\n")
        chunks: List[str] = []
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) + 2 > max_chars:
                if current:
                    chunks.append(current.strip())
                # Handle oversized paragraphs
                if len(para) > max_chars:
                    for i in range(0, len(para), max_chars):
                        chunk = para[i : i + max_chars].strip()
                        if chunk:
                            chunks.append(chunk)
                    current = ""
                else:
                    current = para
            else:
                current = current + "\n\n" + para if current else para
        if current.strip():
            chunks.append(current.strip())
        return chunks

    @staticmethod
    def _parse_frontmatter(text: str) -> Dict[str, Any]:
        """Extract YAML frontmatter from article text.

        Returns dict with keys: title, created, updated, tags (list).
        Returns empty dict if no valid frontmatter found.
        """
        if not text.startswith("---"):
            return {}
        parts = text.split("---", 2)
        if len(parts) < 3:
            return {}
        yaml_block = parts[1].strip()
        meta = {}
        for line in yaml_block.splitlines():
            line = line.strip()
            if ":" not in line:
                continue
            key, _, val = line.partition(":")
            key = key.strip().lower()
            val = val.strip().strip("\"'")
            if key == "tags":
                # Parse [tag1, tag2, tag3]
                val = val.strip("[]")
                meta[key] = [t.strip().strip("\"'") for t in val.split(",") if t.strip()]
            elif key in ("title", "created", "updated"):
                meta[key] = val
        return meta

    @staticmethod
    def _extract_header(chunk: str) -> str:
        """Try to extract a markdown header from the beginning of a chunk."""
        for line in chunk.split("\n")[:3]:
            line = line.strip()
            if line.startswith("#"):
                return line.lstrip("#").strip()
        return ""

    @staticmethod
    def _escape_fts(query: str) -> str:
        """Make query safe for FTS5 MATCH.

        Preserves technical tokens (C++, node.js, API/v2) by replacing
        common separators with spaces, then extracting word-like tokens.
        """
        # Replace common technical chars with spaces instead of stripping
        cleaned = re.sub(r'[+\-./@#]', ' ', query)
        words = [w for w in cleaned.split() if len(w) > 0][:10]
        if not words:
            return ""
        return " AND ".join(f'"{w}"' for w in words)

    def _keyword_fallback(self, conn: sqlite3.Connection, query: str, limit: int) -> List[str]:
        """Simple keyword substring matching when FTS5 returns too few results."""
        words = [w.lower() for w in query.split() if len(w) > 2][:5]
        if not words:
            return []
        max_scan = max(limit * 10, 100)
        with self._lock:
            rows = conn.execute(
                "SELECT content FROM summary_chunks ORDER BY chunk_id LIMIT ?",
                (max_scan,),
            ).fetchall()
        results = []
        for row in rows:
            text_lower = row[0].lower()
            if any(w in text_lower for w in words):
                results.append(row[0])
                if len(results) >= limit:
                    break
        return results
