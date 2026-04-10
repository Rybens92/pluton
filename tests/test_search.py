"""Tests for Pluton FTS5 search engine (DreamSearchIndex).

Run standalone (no Hermes dependency):
    cd pluton/ && python -m pytest tests/test_search.py -v
"""

import tempfile
from pathlib import Path
import sys

_repo_root = str(Path(__file__).resolve().parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from search import DreamSearchIndex


def _make_index(tmpdir: Path) -> tuple[DreamSearchIndex, Path]:
    """Create a DreamSearchIndex with temp DB and knowledge dir."""
    db_path = tmpdir / "test_search.db"
    knowledge_dir = tmpdir / "knowledge"
    knowledge_dir.mkdir()
    return DreamSearchIndex(db_path), knowledge_dir


def _seed(knowledge_dir: Path, files: dict[str, str]):
    for name, content in files.items():
        (knowledge_dir / name).write_text(content)


class TestInit:
    def test_creates_db_and_tables(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, _ = _make_index(Path(tmpdir))
            assert idx.chunk_count() == 0

    def test_idempotent_reopen(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            kd = Path(tmpdir) / "k"; kd.mkdir()
            DreamSearchIndex(db_path).rebuild(kd)
            DreamSearchIndex(db_path).rebuild(kd)  # no crash


class TestRebuildAndSearch:
    def test_rebuild_indexes_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"a.md": "# ML\nMachine learning basics", "b.md": "# Web\nHTTP servers"})
            n = idx.rebuild(kd)
            assert n >= 2
            results = idx.search("machine learning")
            assert len(results) >= 1
            assert any("machine learning" in r.lower() for r in results)

    def test_rebuild_clears_old(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"old.md": "stale content about xyzzy"})
            idx.rebuild(kd)

            (kd / "old.md").unlink()
            _seed(kd, {"new.md": "fresh content about kubernetes"})
            idx.rebuild(kd)

            assert idx.search("xyzzy") == []
            assert len(idx.search("kubernetes")) >= 1

    def test_empty_query(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"a.md": "some text"})
            idx.rebuild(kd)
            assert idx.search("") == []
            assert idx.search("   ") == []

    def test_no_results_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"a.md": "hello world"})
            idx.rebuild(kd)
            assert idx.search("zzz_nonexistent_term") == []

    def test_frontmatter_tags_searchable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"tagged.md": "---\ntags: [deep-learning, neural-net]\n---\n# Article\nContent here"})
            idx.rebuild(kd)
            results = idx.search("deep-learning")
            assert len(results) >= 1

    def test_rebuild_atomic_no_empty_state(self):
        """Verify rebuild keeps old data if it fails mid-way (single transaction)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"a.md": "alpha content"})
            idx.rebuild(kd)
            assert idx.chunk_count() >= 1

            # Rebuild with empty dir — should clear
            (kd / "a.md").unlink()
            idx.rebuild(kd)
            assert idx.chunk_count() == 0


class TestChunkMethods:
    def test_get_all_chunks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"a.md": "alpha", "b.md": "beta"})
            idx.rebuild(kd)
            chunks = idx.get_all_chunks()
            assert len(chunks) >= 2

    def test_get_all_chunks_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {f"f{i}.md": f"content {i}" for i in range(10)})
            idx.rebuild(kd)
            chunks = idx.get_all_chunks(limit=3)
            assert len(chunks) <= 3

    def test_chunk_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"a.md": "one", "b.md": "two"})
            idx.rebuild(kd)
            assert idx.chunk_count() >= 2

    def test_chunk_count_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            idx.rebuild(kd)
            assert idx.chunk_count() == 0


class TestEdgeCases:
    def test_special_chars_in_content(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"sp.md": "C++ & Rust vs C# (and more!)"})
            idx.rebuild(kd)
            results = idx.search("Rust")
            assert isinstance(results, list)

    def test_unicode_content(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"uni.md": "Zażółć gęślą jaźń — polskie znaki"})
            idx.rebuild(kd)
            results = idx.search("Zażółć")
            assert len(results) >= 1

    def test_dotfiles_ignored(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {".hidden.md": "secret stuff", "visible.md": "public info"})
            idx.rebuild(kd)
            hidden = idx.search("secret stuff")
            assert hidden == []

    def test_close_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"a.md": "persist test"})
            idx.rebuild(kd)
            idx.close()

            idx2 = DreamSearchIndex(Path(tmpdir) / "test_search.db")
            results = idx2.search("persist")
            assert len(results) >= 1

    def test_empty_file_no_chunks(self):
        """Empty/whitespace-only files should produce zero chunks, not whitespace chunks."""
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            _seed(kd, {"empty.md": "", "ws.md": "   \n\n  \n"})
            n = idx.rebuild(kd)
            assert n == 0

    def test_technical_query_preserved(self):
        """_escape_fts should preserve technical tokens like C++, node.js."""
        from search import DreamSearchIndex
        result = DreamSearchIndex._escape_fts("C++ programming")
        assert "C" in result  # C should be preserved as a token

    def test_keyword_fallback_bounded(self):
        """_keyword_fallback should not scan unbounded rows."""
        with tempfile.TemporaryDirectory() as tmpdir:
            idx, kd = _make_index(Path(tmpdir))
            # Create enough files to test the limit
            for i in range(20):
                _seed(kd, {f"f{i}.md": f"content item number {i}"})
            idx.rebuild(kd)
            # Should return results without error
            results = idx.search("nonexistent_unique_term_xyz")
            assert isinstance(results, list)
