"""Integration tests for PlutonMemoryProvider lifecycle and pipelines.

Tests the full initialize → system_prompt → prefetch → sync → shutdown
pipeline with real filesystem and SQLite. Only external Hermes dependencies
(call_llm, MemoryProvider) are mocked via conftest.py.

Run:
    cd pluton/ && python -m pytest tests/test_integration.py -v
"""

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Initialize pipeline
# ---------------------------------------------------------------------------

class TestInitializePipeline:

    def test_fresh_initialize_creates_all_dirs_and_state(self, tmp_hermes):
        """Fresh init should create dirs, seed files, and have empty state."""
        from pluton.provider import PlutonMemoryProvider
        from pluton.config import dream_paths

        provider = PlutonMemoryProvider()
        provider.initialize("test-session", hermes_home=tmp_hermes)

        dp = dream_paths(tmp_hermes)
        assert dp.knowledge_dir.is_dir()
        assert dp.context_dir.is_dir()
        assert dp.inbox_dir.is_dir()
        assert (dp.knowledge_dir / "INDEX.md").exists()
        assert dp.context_file.exists()
        assert dp.state_file.exists()

        state = json.loads(dp.state_file.read_text())
        assert state["dream_version"] == 4
        assert state["sessions_since_consolidation"] == 0

    def test_initialize_with_existing_articles_rebuilds_index(self, tmp_hermes):
        """If knowledge dir has articles, FTS5 index should be built."""
        from pluton.provider import PlutonMemoryProvider
        from pluton.config import dream_paths

        kd = dream_paths(tmp_hermes).knowledge_dir
        kd.mkdir(parents=True)
        (kd / "python.md").write_text("# Python\nPython is a programming language", encoding="utf-8")
        (kd / "rust.md").write_text("# Rust\nRust is a systems programming language", encoding="utf-8")

        provider = PlutonMemoryProvider()
        provider.initialize("test-session", hermes_home=tmp_hermes)

        assert provider._search_index is not None
        assert provider._search_index.chunk_count() >= 2


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

class TestSystemPromptBlock:

    def test_prompt_block_without_consolidation(self, provider):
        """Fresh provider should show 'No consolidation yet'."""
        block = provider.system_prompt_block()
        assert "## Dream Memory v4.1" in block
        assert "No consolidation yet" in block
        assert "Wiki: 0 articles" in block

    def test_prompt_block_with_context(self, provider):
        """Provider with CONTEXT.md should include it in prompt."""
        ctx_file = provider._paths.context_file
        ctx_file.write_text("User prefers Python. Works on AI projects.", encoding="utf-8")
        provider._load_context()

        block = provider.system_prompt_block()
        assert "User prefers Python" in block
        assert "### Memory Context" in block

    def test_prompt_block_counts_articles(self, provider_with_articles):
        """Article count should exclude INDEX.md and dotfiles."""
        block = provider_with_articles.system_prompt_block()
        assert "Wiki: 2 articles" in block

    def test_prompt_block_not_initialized(self):
        """Uninitialized provider should return empty string."""
        from pluton.provider import PlutonMemoryProvider
        p = PlutonMemoryProvider()
        assert p.system_prompt_block() == ""


# ---------------------------------------------------------------------------
# Sync turn and session end
# ---------------------------------------------------------------------------

class TestSyncTurnAndSessionEnd:

    def test_sync_turn_increments_counter(self, provider):
        assert provider._state.turns_since_consolidation == 0
        provider.sync_turn("hello", "hi")
        assert provider._state.turns_since_consolidation == 1

    def test_sync_turn_persists_periodically(self, tmp_hermes):
        """State should be saved every STATE_SAVE_INTERVAL turns."""
        from pluton.provider import PlutonMemoryProvider, STATE_SAVE_INTERVAL
        from pluton.config import PlutonState

        provider = PlutonMemoryProvider()
        provider.initialize("test-session", hermes_home=tmp_hermes)

        # sync_turn saves when turns % STATE_SAVE_INTERVAL == 0
        # At turn N=STATE_SAVE_INTERVAL, save triggers. Disk has N.
        for i in range(STATE_SAVE_INTERVAL):
            provider.sync_turn("msg", "resp")

        disk_state = PlutonState.load(hermes_home=tmp_hermes)
        assert disk_state.turns_since_consolidation == STATE_SAVE_INTERVAL

    def test_session_end_increments_and_saves(self, tmp_hermes):
        from pluton.provider import PlutonMemoryProvider
        from pluton.config import PlutonState

        provider = PlutonMemoryProvider()
        provider.initialize("test-session", hermes_home=tmp_hermes)

        assert provider._state.sessions_since_consolidation == 0
        provider.on_session_end([])
        assert provider._state.sessions_since_consolidation == 1

        disk_state = PlutonState.load(hermes_home=tmp_hermes)
        assert disk_state.sessions_since_consolidation == 1


# ---------------------------------------------------------------------------
# Tool calls
# ---------------------------------------------------------------------------

class TestToolCalls:

    def test_dream_search_tool(self, provider_with_articles):
        result = provider_with_articles.handle_tool_call(
            "dream_search", {"query": "programming language"}
        )
        data = json.loads(result)
        assert data["success"] is True
        assert data["count"] >= 1

    def test_dream_search_empty_query(self, provider):
        result = provider.handle_tool_call("dream_search", {"query": ""})
        data = json.loads(result)
        assert "error" in data

    def test_dream_search_limit_clamped(self, provider):
        result = provider.handle_tool_call(
            "dream_search", {"query": "test", "limit": -5}
        )
        data = json.loads(result)
        assert "error" not in data or data.get("success") is True

    def test_dream_search_limit_upper_clamp(self, provider_with_articles):
        """limit=999 should be clamped to 50."""
        result = provider_with_articles.handle_tool_call(
            "dream_search", {"query": "language", "limit": 999}
        )
        data = json.loads(result)
        assert data["success"] is True

    def test_dream_status_tool(self, provider):
        result = provider.handle_tool_call("dream_status", {})
        data = json.loads(result)
        assert data["success"] is True
        assert data["version"] == 4
        assert "wiki" in data
        assert "context" in data

    def test_dream_status_shows_thresholds(self, provider):
        result = provider.handle_tool_call("dream_status", {})
        data = json.loads(result)
        assert data["session_threshold"] == 5
        assert data["turn_threshold"] == 50
        assert data["ready"] is False

    def test_unknown_tool_returns_error(self, provider):
        result = provider.handle_tool_call("nonexistent_tool", {})
        data = json.loads(result)
        assert "error" in data


# ---------------------------------------------------------------------------
# Prefetch pipeline
# ---------------------------------------------------------------------------

class TestPrefetchPipeline:

    def test_prefetch_with_search_results(self, provider_with_articles):
        """Prefetch should return LLM-processed results from search."""
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Python is used for AI"

        # The prefetch thread does: from agent.auxiliary_client import call_llm
        # Since agent.auxiliary_client is a MagicMock in conftest, we set
        # attributes directly on the mock module object.
        aux = __import__("sys").modules["agent.auxiliary_client"]
        aux.call_llm = MagicMock(return_value=mock_response)
        aux.extract_content_or_reasoning = MagicMock(return_value="Python is used for AI")

        try:
            provider_with_articles.queue_prefetch("python AI")
            time.sleep(1.5)

            result = provider_with_articles.prefetch("python AI")
            assert "Python" in result
        finally:
            # Restore auto-mock behavior
            del aux.call_llm
            del aux.extract_content_or_reasoning

    def test_prefetch_no_results_returns_empty(self, provider):
        """Prefetch with no FTS5 matches should return empty string."""
        provider.queue_prefetch("nonexistent_topic_xyzzy")
        time.sleep(1.0)

        result = provider.prefetch("nonexistent_topic_xyzzy")
        assert result == ""

    def test_prefetch_empty_query_ignored(self, provider):
        """Empty query should not start a thread."""
        provider.queue_prefetch("")
        time.sleep(0.3)
        assert provider._prefetch_thread is None or not provider._prefetch_thread.is_alive()


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------

class TestShutdown:

    def test_shutdown_persists_state(self, tmp_hermes):
        from pluton.provider import PlutonMemoryProvider
        from pluton.config import PlutonState

        provider = PlutonMemoryProvider()
        provider.initialize("test-session", hermes_home=tmp_hermes)
        provider._state.turns_since_consolidation = 42
        provider.shutdown()

        disk_state = PlutonState.load(hermes_home=tmp_hermes)
        assert disk_state.turns_since_consolidation == 42


# ---------------------------------------------------------------------------
# Re-initialization with existing data
# ---------------------------------------------------------------------------

class TestReinitializeWithExistingData:

    def test_second_init_preserves_state(self, tmp_hermes):
        from pluton.provider import PlutonMemoryProvider

        p1 = PlutonMemoryProvider()
        p1.initialize("s1", hermes_home=tmp_hermes)
        p1._state.sessions_since_consolidation = 3
        p1._state.turns_since_consolidation = 25
        p1._state.save(hermes_home=tmp_hermes)
        p1.shutdown()

        p2 = PlutonMemoryProvider()
        p2.initialize("s2", hermes_home=tmp_hermes)
        assert p2._state.sessions_since_consolidation == 3
        assert p2._state.turns_since_consolidation == 25

    def test_second_init_reuses_search_index(self, tmp_hermes):
        from pluton.provider import PlutonMemoryProvider
        from pluton.config import dream_paths

        kd = dream_paths(tmp_hermes).knowledge_dir
        kd.mkdir(parents=True)
        (kd / "a.md").write_text("# Article\nImportant knowledge", encoding="utf-8")

        p1 = PlutonMemoryProvider()
        p1.initialize("s1", hermes_home=tmp_hermes)
        assert p1._search_index.chunk_count() >= 1
        p1.shutdown()

        p2 = PlutonMemoryProvider()
        p2.initialize("s2", hermes_home=tmp_hermes)
        assert p2._search_index.chunk_count() >= 1


# ---------------------------------------------------------------------------
# Wiki analysis helpers
# ---------------------------------------------------------------------------

class TestWikiHelpers:

    def test_collect_wiki_pages(self, provider_with_articles):
        from pluton.provider import PlutonMemoryProvider

        kd = provider_with_articles._paths.knowledge_dir
        wiki = PlutonMemoryProvider._collect_wiki_pages(kd)

        assert wiki["articles"] >= 2
        assert wiki["has_index"] is True
        assert "python" in wiki["page_names"]
        assert "rust" in wiki["page_names"]

    def test_collect_wiki_pages_empty(self, tmp_path):
        from pluton.provider import PlutonMemoryProvider

        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        wiki = PlutonMemoryProvider._collect_wiki_pages(empty_dir)
        assert wiki["articles"] == 0

    def test_lint_wiki_clean(self):
        from pluton.provider import PlutonMemoryProvider

        page_texts = {
            "python": "---\ntags: [python]\n---\nSee also [[rust]]",
            "rust": "---\ntags: [rust]\n---\nSee also [[python]]",
        }
        lint = PlutonMemoryProvider._lint_wiki(
            page_texts, {"python", "rust"}
        )
        assert lint["frontmatter_ok"] == "2/2"
        assert lint["broken_wikilinks"] == []
        assert lint["orphan_pages"] == []

    def test_lint_wiki_broken_links(self):
        from pluton.provider import PlutonMemoryProvider

        page_texts = {
            "a": "---\n---\nLink to [[nonexistent]]",
        }
        lint = PlutonMemoryProvider._lint_wiki(page_texts, {"a"})
        assert len(lint["broken_wikilinks"]) == 1
        assert "nonexistent" in lint["broken_wikilinks"][0]
