"""Shared fixtures for Pluton integration tests.

Mocks Hermes dependencies (agent.memory_provider) before any pluton
module is imported, then exposes pluton.provider for test use.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Ensure parent of pluton/ is on sys.path so `import pluton.X` works
_repo_root = str(Path(__file__).resolve().parent.parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# Mock Hermes dependencies BEFORE any pluton module is imported.
# These mocks live for the entire test session.
_MOCK_AGENT = MagicMock(name="agent")
_MOCK_MEMORY_PROVIDER = MagicMock(name="agent.memory_provider")

# Create a lightweight base class so isinstance checks work
class _FakeMemoryProvider:
    """Minimal stand-in for MemoryProvider with the expected interface."""
    def name(self) -> str: return "fake"
    def is_available(self) -> bool: return True

_MOCK_MEMORY_PROVIDER.MemoryProvider = _FakeMemoryProvider

sys.modules.setdefault("agent", _MOCK_AGENT)
sys.modules.setdefault("agent.memory_provider", _MOCK_MEMORY_PROVIDER)
sys.modules.setdefault("agent.auxiliary_client", MagicMock(name="agent.auxiliary_client"))


@pytest.fixture()
def tmp_hermes(tmp_path):
    """Provide a temporary hermes_home directory with pre-seeded structure."""
    return str(tmp_path)


@pytest.fixture()
def provider(tmp_hermes):
    """Return a freshly initialized PlutonMemoryProvider."""
    from pluton.provider import PlutonMemoryProvider
    p = PlutonMemoryProvider()
    p.initialize("test-session", hermes_home=tmp_hermes)
    return p


@pytest.fixture()
def provider_with_articles(tmp_hermes):
    """Return a provider with seed articles in the knowledge base."""
    from pluton.provider import PlutonMemoryProvider
    from pluton.config import dream_paths

    kd = dream_paths(tmp_hermes).knowledge_dir
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "python.md").write_text("# Python\nPython is great for AI and ML\n", encoding="utf-8")
    (kd / "rust.md").write_text("# Rust\nRust is a systems programming language\n", encoding="utf-8")

    p = PlutonMemoryProvider()
    p.initialize("test-session", hermes_home=tmp_hermes)
    return p
