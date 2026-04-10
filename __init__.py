"""Pluton v4.1 — Dream Memory Provider for Hermes Agent.

Organic wiki knowledge base with 6 analytical perspectives.
FTS5 search, LLM-powered prefetch, cron-driven consolidation.
Native MemoryProvider integration.

Architecture:
  system_prompt_block() -> CONTEXT.md (~20 sentences, cache-friendly)
  prefetch()            -> LLM-reasoned facts from wiki via FTS5 + call_llm
  queue_prefetch()      -> Background daemon thread for prefetch
  sync_turn()           -> Turn counter for dream scheduling
  on_session_end()      -> Session counter + auto-trigger cron
  Cron dream cycle      -> MINE -> CURATE (inline) -> COMPRESS (1 subagent) -> WRITE

Bootstrap:
  ensure_dream_dirs() seeds INDEX.md, CONTEXT.md, state.json
  on fresh install — zero manual setup required.
"""

__all__ = ["PlutonMemoryProvider"]


def __getattr__(name: str):
    """Lazy import — PlutonMemoryProvider loads only when accessed.

    This allows ``import pluton`` to succeed without the Hermes
    ``agent`` package (needed for standalone testing, linting, etc.).
    """
    if name == "PlutonMemoryProvider":
        from .provider import PlutonMemoryProvider
        return PlutonMemoryProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register(ctx) -> None:
    """Plugin entry point — register the memory provider."""
    from .provider import PlutonMemoryProvider
    provider = PlutonMemoryProvider()
    ctx.register_memory_provider(provider)
