"""Tests for Pluton configuration and state management.

Run standalone (no Hermes dependency):
    cd pluton/ && python -m pytest tests/test_config.py -v
"""

import json
import importlib
import os
import tempfile
from pathlib import Path

# Import config module directly — no Hermes dependency
import sys
_repo_root = str(Path(__file__).resolve().parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import config as cfg


class TestPlutonState:
    """Unit tests for PlutonState serialization and consolidation logic."""

    def test_default_values(self):
        state = cfg.PlutonState()
        assert state.dream_version == 4
        assert state.last_consolidation == ""
        assert state.consolidations_run == 0
        assert state.sessions_since_consolidation == 0
        assert state.turns_since_consolidation == 0
        assert state.last_changes is None
        assert state.history == []
        assert state.session_threshold == 5
        assert state.turn_threshold == 50

    def test_should_consolidate_sessions(self):
        state = cfg.PlutonState()
        assert not state.should_consolidate()
        state.sessions_since_consolidation = 5
        assert state.should_consolidate()

    def test_should_consolidate_turns(self):
        state = cfg.PlutonState()
        assert not state.should_consolidate()
        state.turns_since_consolidation = 50
        assert state.should_consolidate()

    def test_should_consolidate_below_threshold(self):
        state = cfg.PlutonState()
        state.sessions_since_consolidation = 4
        state.turns_since_consolidation = 49
        assert not state.should_consolidate()

    def test_to_dict_roundtrip(self):
        state = cfg.PlutonState()
        state.sessions_since_consolidation = 3
        state.turns_since_consolidation = 12
        state.consolidations_run = 7
        state.last_consolidation = "2026-04-10T12:00:00"

        data = state.to_dict()
        assert data["sessions_since_consolidation"] == 3
        assert data["turns_since_consolidation"] == 12
        assert data["consolidations_run"] == 7
        assert data["dream_version"] == 4

        restored = cfg.PlutonState.from_dict(data)
        assert restored.sessions_since_consolidation == 3
        assert restored.turns_since_consolidation == 12
        assert restored.consolidations_run == 7

    def test_to_dict_history_truncated(self):
        state = cfg.PlutonState()
        state.history = [{"n": i} for i in range(30)]
        data = state.to_dict()
        assert len(data["history"]) == 20

    def test_from_dict_missing_keys(self):
        state = cfg.PlutonState.from_dict({})
        assert state.dream_version == 4
        assert state.consolidations_run == 0
        assert state.session_threshold == 5

    def test_from_dict_custom_thresholds(self):
        state = cfg.PlutonState.from_dict({
            "session_threshold": 10,
            "turn_threshold": 100,
        })
        assert state.session_threshold == 10
        assert state.turn_threshold == 100

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            state = cfg.PlutonState()
            state.consolidations_run = 42
            state.save(path)

            assert path.exists()
            loaded = cfg.PlutonState.load(path)
            assert loaded.consolidations_run == 42

    def test_load_missing_file(self):
        state = cfg.PlutonState.load(Path("/nonexistent/state.json"))
        assert state.consolidations_run == 0

    def test_load_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            path.write_text("NOT VALID JSON{{{{")
            state = cfg.PlutonState.load(path)
            assert state.consolidations_run == 0

    def test_save_with_hermes_home(self):
        """save(hermes_home=...) should resolve paths from that root."""
        with tempfile.TemporaryDirectory() as tmpdir:
            state = cfg.PlutonState()
            state.consolidations_run = 99
            state.save(hermes_home=tmpdir)

            expected = Path(tmpdir) / "memories" / "dream" / "state.json"
            assert expected.exists()
            loaded = cfg.PlutonState.load(hermes_home=tmpdir)
            assert loaded.consolidations_run == 99

    def test_atomic_write_no_partial(self):
        """Verify no .tmp file left after successful save."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            cfg.PlutonState().save(path)
            assert not path.with_suffix(".tmp").exists()
            assert path.exists()


class TestDreamPaths:
    """Tests for dream_paths() path resolution."""

    def test_default_paths(self):
        dp = cfg.dream_paths()
        assert dp.knowledge_dir.name == "01_knowledge"
        assert dp.context_file.name == "CONTEXT.md"
        assert dp.state_file.name == "state.json"

    def test_custom_hermes_home(self):
        dp = cfg.dream_paths("/tmp/test-hermes")
        assert str(dp.hermes_home) == "/tmp/test-hermes"
        assert str(dp.dream_dir) == "/tmp/test-hermes/memories/dream"
        assert str(dp.knowledge_dir) == "/tmp/test-hermes/memories/dream/01_knowledge"

    def test_dream_paths_class_slots(self):
        dp = cfg.dream_paths("/tmp/x")
        assert hasattr(dp, "hermes_home")
        assert hasattr(dp, "knowledge_dir")
        assert hasattr(dp, "context_file")


class TestEnsureDreamDirs:
    """Tests for ensure_dream_dirs bootstrap."""

    def test_creates_directories_and_seeds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old = os.environ.get("HERMES_HOME")
            try:
                os.environ["HERMES_HOME"] = tmpdir
                importlib.reload(cfg)

                cfg.ensure_dream_dirs(hermes_home=tmpdir)

                dream_dir = Path(tmpdir) / "memories" / "dream"
                assert (dream_dir / "01_knowledge").is_dir()
                assert (dream_dir / "02_context").is_dir()
                assert (dream_dir / "inbox").is_dir()
                assert (dream_dir / "01_knowledge" / "INDEX.md").exists()
                assert (dream_dir / "02_context" / "CONTEXT.md").exists()
                assert (dream_dir / "state.json").exists()

                data = json.loads((dream_dir / "state.json").read_text())
                assert data["dream_version"] == 4
            finally:
                _restore_env("HERMES_HOME", old)

    def test_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old = os.environ.get("HERMES_HOME")
            try:
                os.environ["HERMES_HOME"] = tmpdir
                importlib.reload(cfg)

                cfg.ensure_dream_dirs(hermes_home=tmpdir)
                index_path = Path(tmpdir) / "memories" / "dream" / "01_knowledge" / "INDEX.md"
                first_content = index_path.read_text()

                cfg.ensure_dream_dirs(hermes_home=tmpdir)
                assert index_path.read_text() == first_content
            finally:
                _restore_env("HERMES_HOME", old)


def _restore_env(key: str, old_value: str | None) -> None:
    if old_value is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = old_value
