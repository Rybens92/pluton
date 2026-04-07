"""Pluton v4 configuration and state management."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("pluton")

_HERMES_HOME = Path(os.environ.get("HERMES_HOME", os.path.expanduser("~/.hermes")))
_DREAM_DIR = _HERMES_HOME / "memories" / "dream"
_STATE_FILE = _DREAM_DIR / "state.json"

# Single wiki folder - one organic wiki with 6 analytical perspectives
KNOWLEDGE_DIR = _DREAM_DIR / "01_knowledge"

CONTEXT_DIR = _DREAM_DIR / "02_context"
CONTEXT_FILE = CONTEXT_DIR / "CONTEXT.md"

INBOX_DIR = _DREAM_DIR / "inbox"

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

    def save(self, path: Optional[Path] = None) -> None:
        """Persist state to disk as JSON."""
        path = path or _STATE_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "PlutonState":
        """Load state from disk, returning default on failure."""
        path = path or _STATE_FILE
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return cls.from_dict(data)
            except Exception as e:
                logger.warning("Failed to load state: %s", e)
        return cls()


def ensure_dream_dirs() -> None:
    """Create all dream directories and seed required files.

    Safe to call on every initialize() — only creates files that don't
    exist yet.  Designed so a completely fresh Hermes install needs zero
    manual setup beyond enabling the plugin in config.yaml.
    """
    _DREAM_DIR.mkdir(parents=True, exist_ok=True)
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    CONTEXT_DIR.mkdir(parents=True, exist_ok=True)
    INBOX_DIR.mkdir(parents=True, exist_ok=True)

    # Seed INDEX.md — the wiki table of contents
    _INDEX = KNOWLEDGE_DIR / "INDEX.md"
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
    if not CONTEXT_FILE.exists():
        CONTEXT_FILE.write_text(
            "Dream Memory v4 initialized. No consolidation cycles run yet.\n"
            "Knowledge base is empty — awaiting first dream cycle after "
            "sufficient session data accumulates.\n",
            encoding="utf-8",
        )
        logger.info("Seeded %s", CONTEXT_FILE)

    # Seed state.json if missing
    if not _STATE_FILE.exists():
        default_state = PlutonState()
        default_state.save()
        logger.info("Seeded %s", _STATE_FILE)
