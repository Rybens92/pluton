# Pluton — Dream Memory for AI Agents

A memory system that gives AI agents long-term knowledge persistence through organic wiki curation, inspired by how humans consolidate memories during sleep.

## Why

Pluton is a memory extension for [Hermes Agent](https://github.com/NousResearch/hermes-agent). It gives AI agents persistent, long-term knowledge that accumulates across sessions.

The approach is based on [Andrej Karpathy's concept of LLM-driven knowledge bases](https://x.com/karpathy/status/2039805659525644595) — the LLM acts as the sole author and curator of a wiki stored as markdown files in a folder. Pluton applies this to agent memory: conversations are mined for knowledge, organized into articles (create, update, split, merge, retire), compressed into a compact context injected into every session, and FTS5-indexed for per-turn retrieval.

The result is an agent that learns about the user over time, with zero manual configuration.

## How It Works

Pluton runs a periodic **dream cycle** — a consolidation pipeline that mirrors how human memory works:

```
Conversations → MINE → CURATE → COMPRESS → CONTEXT
```

1. **MINE** — Extract knowledge from recent chat sessions
2. **CURATE** — Organize knowledge into an organic wiki (create, update, split, merge, retire articles)
3. **COMPRESS** — Distill the wiki into a dense ~20-sentence context summary
4. **INJECT** — The compressed context is injected into every future conversation's system prompt

### Two-Layer Memory

| Layer | What | How |
|-------|------|-----|
| **CONTEXT.md** | ~3000 chars of dense summary | Injected into system prompt every session |
| **01_knowledge/** | Full wiki articles (no size limit) | FTS5-indexed, LLM-reasoned prefetch per turn |

Every user message triggers a background FTS5 search across the wiki, then an LLM reasons about which facts are relevant to the current conversation. This gives the agent access to its full knowledge base without bloating the prompt.

### 6 Analytical Perspectives

Knowledge is extracted through six lenses, not just facts:

1. **Practical** — What the user does, needs, prefers
2. **Epistemic** — What the user knows, decides, learns
3. **Psychological** — How the user reacts and makes decisions
4. **Social** — Who the user interacts with and how
5. **Temporal** — How the user changes over time
6. **Metacognitive** — How the user thinks about their own thinking

This produces a richer, more nuanced memory than simple key-value stores or vector databases.

### Organic Wiki

The knowledge base grows like a real wiki:

- **CREATE** new articles for distinct topics
- **UPDATE** existing articles with new facts
- **SPLIT** articles that grow too large
- **MERGE** overlapping articles
- **RETIRE** outdated knowledge (never delete)

Articles have YAML frontmatter, `[[wikilinks]]` forming a knowledge graph, and tags for FTS5 search. An auto-maintained `INDEX.md` serves as the hub.

## Architecture

```
~/.hermes/memories/dream/
  01_knowledge/          Organic wiki
    INDEX.md             Auto-maintained table of contents
    log.md               Append-only changelog
    *.md                 Wiki articles with frontmatter + wikilinks
  02_context/
    CONTEXT.md           Compressed summary (~3000 chars)
  dream_search.db        FTS5 SQLite index
  state.json             Dream cycle state and counters
```

The plugin is a **native Hermes Agent MemoryProvider** — it hooks into the agent lifecycle automatically:

- `system_prompt_block()` — injects CONTEXT.md into every session
- `queue_prefetch()` — background FTS5 + LLM search per user message
- `sync_turn()` / `on_session_end()` — activity counters for auto-triggering
- Cron-driven consolidation (configurable schedule)

## Installation

### Prerequisites

- [Hermes Agent](https://github.com/NousResearch/hermes-agent) (v0.8+)

### Setup

1. Clone this repo into the Hermes memory plugins directory:

```bash
git clone https://github.com/Rybens92/pluton.git ~/.hermes/hermes-agent/plugins/memory/pluton
```

This is the default location. If Hermes was installed elsewhere, adjust the path to `<hermes-install>/plugins/memory/pluton`.

2. Run the setup wizard:

```bash
hermes memory setup
```

Select **pluton** from the list. The wizard walks you through configuration and saves everything to `config.yaml`.

3. Start Hermes. Pluton auto-bootstraps on first run (creates directories, seeds defaults).

The first dream cycle triggers automatically after 5 sessions or 50 turns (configurable).

## Configuration

See `config.example.yaml` for all options with documentation.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `session_threshold` | 5 | Sessions before auto-triggering dream cycle |
| `turn_threshold` | 50 | Turns before auto-triggering dream cycle |
| `cron_model` | `default` | Model for cron consolidation job |
| `prefetch_model` | `compression` | Model for per-turn knowledge retrieval |

## Development

### Running Tests

Tests run standalone — no Hermes Agent dependency required.

```bash
# Create venv and install dev dependencies
python -m venv .venv && source .venv/bin/activate
pip install pytest

# Run the test suite
python -m pytest tests/ -v
```

63 tests cover:
- `config.py` — PlutonState serialization, atomic saves, consolidation thresholds, DreamPaths resolution, directory bootstrap
- `search.py` — DreamSearchIndex rebuild, FTS5 search, chunk management, edge cases, bounded fallback
- `provider.py` — Full lifecycle integration: initialize, system prompt, sync/state, tool calls, prefetch pipeline, shutdown, wiki analysis

### Project Structure

```
pluton/
  __init__.py        Plugin registration (lazy Hermes imports)
  config.py          PlutonState, DreamPaths, ensure_dream_dirs bootstrap
  search.py          DreamSearchIndex (FTS5)
  provider.py        PlutonMemoryProvider (requires Hermes)
  plugin.yaml        Plugin metadata for Hermes Agent
  config.example.yaml Example configuration
  tests/
    conftest.py        Hermes mock setup (standalone test isolation)
    test_config.py   18 tests for config + state + paths
    test_search.py   19 tests for search index
    test_integration.py 26 tests for provider lifecycle
```

## Design Principles

- **LLM as curator, not code** — Knowledge extraction and wiki curation are LLM-driven judgments, not deterministic rules. Code handles mechanics (FTS5, scheduling, file I/O).
- **Organic growth** — The wiki evolves naturally. No rigid schemas, no fixed article count. Articles split, merge, and retire as knowledge accumulates.
- **Cache-friendly** — CONTEXT.md is loaded once per session and cached. FTS5 search runs in a background thread. No blocking on the main conversation loop.
- **Fresh-install ready** — Zero manual setup beyond enabling the plugin. `ensure_dream_dirs()` seeds everything needed.

## Inspiration

- **Karpathy's LLM-driven wiki** — The organic wiki structure with frontmatter, wikilinks, and auto-maintained INDEX.md
- **Human memory consolidation** — The sleep-like dream cycle that mines experiences into structured knowledge
- **Obsidian** — Wikilinks, knowledge graphs, and organic note-taking paradigms

## License

MIT — see [LICENSE](LICENSE).
