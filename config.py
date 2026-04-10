"""Pluton v4 configuration and state management."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("pluton")

def default_hermes_home() -> Path:
    """Resolve Hermes home directory from env or default."""
    return Path(os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes")))


def dream_paths(hermes_home: str | Path | None = None) -> DreamPaths:
    """Resolve all Pluton filesystem paths from a hermes_home root.

    This is the single source of truth for path computation.
    Call with explicit hermes_home (from provider.initialize) or
    leave None to use HERMES_HOME env / ~/.hermes default.
    """
    home = Path(hermes_home) if hermes_home else default_hermes_home()
    dream = home / "memories" / "dream"
    return DreamPaths(
        hermes_home=home,
        dream_dir=dream,
        knowledge_dir=dream / "01_knowledge",
        context_dir=dream / "02_context",
        context_file=dream / "02_context" / "CONTEXT.md",
        inbox_dir=dream / "inbox",
        state_file=dream / "state.json",
    )


class DreamPaths:
    """Container for all Pluton filesystem paths."""

    __slots__ = (
        "hermes_home", "dream_dir", "knowledge_dir",
        "context_dir", "context_file", "inbox_dir", "state_file",
    )

    def __init__(
        self,
        hermes_home: Path,
        dream_dir: Path,
        knowledge_dir: Path,
        context_dir: Path,
        context_file: Path,
        inbox_dir: Path,
        state_file: Path,
    ) -> None:
        self.hermes_home = hermes_home
        self.dream_dir = dream_dir
        self.knowledge_dir = knowledge_dir
        self.context_dir = context_dir
        self.context_file = context_file
        self.inbox_dir = inbox_dir
        self.state_file = state_file


# Module-level defaults for backwards compatibility (tests, standalone usage)
_DREAM_PATHS = dream_paths()
_DREAM_DIR = _DREAM_PATHS.dream_dir
_STATE_FILE = _DREAM_PATHS.state_file
KNOWLEDGE_DIR = _DREAM_PATHS.knowledge_dir
CONTEXT_DIR = _DREAM_PATHS.context_dir
CONTEXT_FILE = _DREAM_PATHS.context_file
INBOX_DIR = _DREAM_PATHS.inbox_dir

CRON_JOB_NAME = "pluton-consolidation"

# Model presets for cron job and prefetch routing.
# Selected via memory.pluton.cron_model and memory.pluton.prefetch_model in config.yaml.
# Only two options:
#   "default"         = inherit from Hermes routing (no model/provider override)
#   "openrouter/free"  = use OpenRouter free routing
MODEL_PRESETS = {
    "default": {},
    "openrouter/free": {
        "model": "openrouter/free",
        "provider": "openrouter",
    },
}


class PlutonState:
    """Tracks dream cycle state - turns, sessions, consolidation history."""

    def __init__(self) -> None:
        self.dream_version: int = 4
        self.last_consolidation: str = ""
        self.consolidations_run: int = 0
        self.sessions_since_consolidation: int = 0
        self.turns_since_consolidation: int = 0
        self.last_changes: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        # Thresholds for triggering dream
        self.session_threshold: int = 5
        self.turn_threshold: int = 50

    def should_consolidate(self) -> bool:
        """Check if enough activity has accumulated for a dream cycle."""
        return (
            self.sessions_since_consolidation >= self.session_threshold
            or self.turns_since_consolidation >= self.turn_threshold
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize state to a JSON-compatible dict."""
        return {
            "dream_version": self.dream_version,
            "last_consolidation": self.last_consolidation,
            "consolidations_run": self.consolidations_run,
            "sessions_since_consolidation": self.sessions_since_consolidation,
            "turns_since_consolidation": self.turns_since_consolidation,
            "last_changes": self.last_changes,
            "history": self.history[-20:],
            "session_threshold": self.session_threshold,
            "turn_threshold": self.turn_threshold,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlutonState":
        """Deserialize state from a dict."""
        state = cls()
        state.dream_version = data.get("dream_version", 4)
        state.last_consolidation = data.get("last_consolidation", "")
        state.consolidations_run = data.get("consolidations_run", 0)
        state.sessions_since_consolidation = data.get("sessions_since_consolidation", 0)
        state.turns_since_consolidation = data.get("turns_since_consolidation", 0)
        state.last_changes = data.get("last_changes")
        state.history = data.get("history", [])
        state.session_threshold = data.get("session_threshold", 5)
        state.turn_threshold = data.get("turn_threshold", 50)
        return state

    def save(self, path: Optional[Path] = None, hermes_home: Optional[str] = None) -> None:
        """Persist state to disk as JSON with atomic write."""
        if path is None:
            path = dream_paths(hermes_home).state_file
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))
            tmp.replace(path)
        except Exception as e:
            logger.warning("Failed to save state: %s", e)
            # Clean up temp file on failure
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass

    @classmethod
    def load(cls, path: Optional[Path] = None, hermes_home: Optional[str] = None) -> "PlutonState":
        """Load state from disk, returning default on failure."""
        if path is None:
            path = dream_paths(hermes_home).state_file
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return cls.from_dict(data)
            except Exception as e:
                logger.warning("Failed to load state: %s", e)
        return cls()


def ensure_dream_dirs(hermes_home: Optional[str] = None) -> None:
    """Create all dream directories and seed required files.

    Safe to call on every initialize() — only creates files that don't
    exist yet.  Designed so a completely fresh Hermes install needs zero
    manual setup beyond enabling the plugin in config.yaml.
    """
    dp = dream_paths(hermes_home)
    dp.dream_dir.mkdir(parents=True, exist_ok=True)
    dp.knowledge_dir.mkdir(parents=True, exist_ok=True)
    dp.context_dir.mkdir(parents=True, exist_ok=True)
    dp.inbox_dir.mkdir(parents=True, exist_ok=True)

    # Seed INDEX.md — the wiki table of contents
    _INDEX = dp.knowledge_dir / "INDEX.md"
    if not _INDEX.exists():
        _INDEX.write_text(
            "# Dream Memory Wiki — INDEX\n"
            "\n"
            "This file is auto-maintained by the Dream consolidation cycle.\n"
            "Every article in 01_knowledge/ must be listed here.\n"
            "\n"
            "| Article | Description | Last Updated |\n"
            "|---------|-------------|-------------|\n"
            "\n",
            encoding="utf-8",
        )
        logger.info("Seeded %s", _INDEX)

    # Seed CONTEXT.md — the system-prompt injection (~20 sentences)
    if not dp.context_file.exists():
        dp.context_file.write_text(
            "Dream Memory v4 initialized. No consolidation cycles run yet.\n"
            "Knowledge base is empty — awaiting first dream cycle after "
            "sufficient session data accumulates.\n",
            encoding="utf-8",
        )
        logger.info("Seeded %s", dp.context_file)

    # Seed state.json if missing
    if not dp.state_file.exists():
        default_state = PlutonState()
        default_state.save(path=dp.state_file)
        logger.info("Seeded %s", dp.state_file)
