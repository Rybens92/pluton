"""PlutonMemoryProvider - Dream Memory v4 as a native Hermes MemoryProvider.

Single wiki knowledge base with 6 analytical perspectives.
Provides:
  - system_prompt_block(): Injects CONTEXT.md (~20 sentences) into system prompt
  - prefetch(): LLM-reasoned context from 01_knowledge via FTS5 + call_llm
  - queue_prefetch(): Background agentic search daemon thread
  - sync_turn(): Turn counter for dream cycle scheduling
  - on_session_end(): Session counter + auto-trigger cron when threshold met
  - Tools: dream_search, dream_status, dream_cycle
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider

from .config import (
    CRON_JOB_NAME,
    MODEL_PRESETS,
    PlutonState,
    dream_paths,
    ensure_dream_dirs,
)
from .search import DreamSearchIndex

logger = logging.getLogger("pluton")

# -- Prefetch defaults --
PREFETCH_SEARCH_LIMIT = 8          # FTS5 results to fetch
PREFETCH_MIN_RESULTS = 3           # fallback threshold
PREFETCH_MAX_CHARS = 12000         # chunk text truncation
PREFETCH_MAX_TOKENS = 1024           # LLM response limit
PREFETCH_TEMPERATURE = 0.2         # LLM temperature
PREFETCH_TIMEOUT = 30.0            # LLM call timeout (seconds)
PREFETCH_JOIN_TIMEOUT = 10.0       # thread join timeout (seconds)

# -- State persistence --
STATE_SAVE_INTERVAL = 10          # persist state.json every N turns

# -- Context compression --
CONTEXT_MAX_CHARS = 10000          # CONTEXT.md max size

# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

DREAM_SEARCH_SCHEMA = {
    "name": "dream_search",
    "description": (
        "Search the Dream Memory knowledge base. This is a deep, structured memory "
        "extracted from all your past conversations via 6 analytical perspectives. "
        "Use to recall user preferences, decisions, project context, habits, "
        "corrections, or any long-term knowledge. Searches the wiki "
        "with FTS5 + LLM reasoning."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search for in the knowledge base.",
            },
            "limit": {
                "type": "integer",
                "description": "Max results (default: 10).",
            },
        },
        "required": ["query"],
    },
}

DREAM_STATUS_SCHEMA = {
    "name": "dream_status",
    "description": (
        "Show Dream Memory status: consolidation history, knowledge base stats, "
        "session/turn counters, and whether a dream cycle is due."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}

DREAM_CYCLE_SCHEMA = {
    "name": "dream_cycle",
    "description": (
        "Trigger a Dream Memory consolidation cycle manually. This runs the "
        "wiki curation pipeline: MINE -> CURATE (1 wiki curator) -> "
        "COMPRESS (context) -> WRITE. Returns the orchestration "
        "prompt for the agent to execute."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


# ---------------------------------------------------------------------------
# CRON_PROMPT
# ---------------------------------------------------------------------------

_CRON_PROMPT_TEMPLATE = (
    "You are Pluton v4.1, the Dream memory consolidation system for Hermes Agent.\n"
    "You maintain an ORGANIC WIKI of .md articles in a single folder that\n"
    "accumulates knowledge about the user extracted from chat sessions.\n"
    "\n"
    "This wiki is the AI agent's long-term memory. It feeds two layers:\n"
    "  1. CONTEXT.md (~3000 chars) -> injected into system prompt every session\n"
    "  2. 01_knowledge/ wiki -> FTS5-indexed -> LLM-reasoned prefetch per turn\n"
    "\n"
    "The LLM is the SOLE author and curator. Wiki articles grow, split, merge,\n"
    "and retire organically as knowledge accumulates.\n"
    "\n"
    "pipeline:  MINE -> CURATE (inline) -> COMPRESS (1 subagent) -> WRITE\n"
    "\n"
    "PHASE 1: CHECK\n"
    "Call dream_status(). If ready=false, stop. If ready=true, continue.\n"
    "\n"
    "PHASE 2: MINE\n"
    "Step 1: session_search() with NO args -> recent sessions list.\n"
    "Step 2: Pick 30 most recent sessions since last consolidation.\n"
    "Step 3: For each, session_search(query='key topic') for LLM summaries.\n"
    "Step 4: Compile all summaries into one text block.\n"
    "If no new sessions: skip to Phase 5 with 'No new sessions.'\n"
    "\n"
    "PHASE 3: WIKI CURATION (DO THIS INLINE — do NOT delegate)\n"
    "You are the WIKI CURATOR. Do all file operations yourself.\n"
    "Curate .md articles in {knowledge_dir}\n"
    "Every article gets FTS5-indexed and injected into future conversations.\n"
    "\n"
    "Analyze session data through 6 ANALYTICAL PERSPECTIVES:\n"
    "\n"
    "  1. PRACTICAL: What user DOES, NEEDS, PREFERS - technical stack,\n"
    "     communication preferences, work environment, active projects, habits,\n"
    "     frustrations, conventions (code style, naming, formats).\n"
    "\n"
    "  2. EPISTEMIC: What user KNOWS, LEARNS, DECIDES - facts, procedures,\n"
    "     conceptual maps, decisions with rationale, constraints, lessons learned,\n"
    "     knowledge gaps, exceptions/edge cases.\n"
    "\n"
    "  3. PSYCHOLOGICAL: How user REACTS emotionally and MAKES DECISIONS -\n"
    "     decision-making patterns, stress markers, motivation type,\n"
    "     self-regulation, emotional sensitivity.\n"
    "\n"
    "  4. SOCIAL: WHO user interacts with and HOW - professional roles,\n"
    "     relationships, power dynamics, relational style with AI.\n"
    "\n"
    "  5. TEMPORAL: How user CHANGES OVER TIME - learning trajectory,\n"
    "     project evolution, recurring themes, timelines.\n"
    "\n"
    "  6. METACOGNITIVE: How user THINKS ABOUT THEIR OWN THINKING - cognitive\n"
    "     strategies, meta-preferences, agent corrections, self-assessment.\n"
    "\n"
    "WIKI CURATION PROCESS:\n"
    "\n"
    "1. READ log.md - append-only log in 01_knowledge/log.md.\n"
    "   Check last 20 entries to understand recent activity.\n"
    "\n"
    "2. READ INDEX.md - auto-maintained hub. Lists every article filename,\n"
    "   1-line description, last-updated date. Create if missing.\n"
    "\n"
    "3. READ ALL EXISTING ARTICLES from INDEX.md.\n"
    "\n"
    "4. ANALYZE NEW SESSION DATA through ALL 6 perspectives.\n"
    "\n"
    "5. CURATE - for EACH piece of knowledge:\n"
    "   UPDATE: new facts belong to existing topic, or existing changed.\n"
    "     If article >200 lines, consider SPLIT.\n"
    "   CREATE: distinct new topic -> kebab-case filename, one article per topic.\n"
    "   SPLIT: multiple subtopics -> focused articles.\n"
    "   MERGE: overlapping articles -> keep descriptive filename.\n"
    "   RETIRE: outdated -> mark [RETIRED] at top, do NOT delete.\n"
    "\n"
    "6. UPDATE INDEX.md with all changes.\n"
    "\n"
    "7. APPEND to log.md with every action taken this cycle.\n"
    "   Format: ## [YYYY-MM-DD HH:MM] action | subject\n"
    "   Actions: create, update, split, merge, retire, compress\n"
    "\n"
    "ARTICLE FORMAT:\n"
    "Every article MUST have YAML frontmatter at the very top:\n"
    "```\n"
    "---\n"
    "title: Human-Readable Title\n"
    "created: YYYY-MM-DD\n"
    "updated: YYYY-MM-DD\n"
    "tags: [tag1, tag2, tag3]\n"
    "---\n"
    "```\n"
    "Then brief description, detailed body with markdown headers/lists/tables.\n"
    "\n"
    "WIKILINKS: Every article MUST have at least 2 [[page-name]] links to other\n"
    "wiki articles (use filename without .md). This creates the knowledge graph.\n"
    "When creating a new article, link it FROM at least 1 existing article too.\n"
    "When retiring an article, remove wikilinks pointing to it from other articles.\n"
    "\n"
    "TAGS: Use descriptive lowercase tags. Keep total unique tags under 30.\n"
    "Prefer existing tags over creating new ones.\n"
    "\n"
    "RULES: Part of AI agent MEMORY SYSTEM. Never invent facts.\n"
    "Flag conflicts with [CONFLICT], prefer recent data. No char limits.\n"
    "INDEX.md is mandatory. log.md is mandatory. Frontmatter is mandatory.\n"
    "\n"
    "PHASE 4: COMPRESS TO CONTEXT (~20 sentences)\n"
    "Use delegate_task with toolsets=['file']:\n"
    "You are the CONTEXT COMPRESSOR for the Dream Memory system.\n"
    "Read INDEX.md + all articles in {knowledge_dir}\n"
    "and {context_file} (current).\n"
    "Compress wiki into CONTEXT.md. Target: ~20 sentences, max 10000 chars.\n"
    "Priority: corrections > hard constraints > active projects > preferences > relationships > trajectory.\n"
    "No markdown headers. Dense, factual, no filler. Most important first.\n"
    "Do NOT invent information.\n"
    "Write to {context_file}\n"
    "\n"
    "PHASE 5: WRITE STATE\n"
    "Write dream state to {state_file}:\n"
    "last_consolidation=ISO timestamp, consolidations_run=incremented,\n"
    "sessions_since_consolidation=0, turns_since_consolidation=0.\n"
    "\n"
    "PHASE 6: REPORT\n"
    "Call dream_status(). Report: sessions analyzed, wiki changes,\n"
    "total stats, context compression result. Keep it brief.\n"
    "\n"
    "NOTE: FTS5 search index auto-rebuilds on next session start when stale.\n"
    "No manual rebuild needed."
)

# ---------------------------------------------------------------------------
# PlutonMemoryProvider
# ---------------------------------------------------------------------------

class PlutonMemoryProvider(MemoryProvider):
    """Dream Memory v4 - native Hermes MemoryProvider.

    Single wiki folder (01_knowledge/) with 6 analytical perspectives.
    """

    def __init__(self) -> None:
        """Initialize internal state: caches, locks, and thread references."""
        self._state: Optional[PlutonState] = None
        self._paths = dream_paths()
        self._context_cache: str = ""
        self._article_count: int = 0
        self._search_index: Optional[DreamSearchIndex] = None
        self._hermes_home: str = ""
        self._prefetch_result: str = ""
        self._prefetch_lock = threading.Lock()
        self._prefetch_thread: Optional[threading.Thread] = None
        self._prefetch_seq: int = 0
        self._state_lock = threading.Lock()
        self._prefetch_task: str = "compression"
        self._cron_model_override: Dict[str, str] = {}

    @property
    def name(self) -> str:
        return "pluton"

    def is_available(self) -> bool:
        return True

    # -- Config schema --

    def get_config_schema(self) -> List[Dict[str, Any]]:
        """Return config keys exposed for session/turn thresholds and model presets."""
        return [
            {
                "key": "session_threshold",
                "description": "Sessions before auto-triggering dream cycle",
                "default": "5",
            },
            {
                "key": "turn_threshold",
                "description": "Turns before auto-triggering dream cycle",
                "default": "50",
            },
            {
                "key": "cron_model",
                "description": "Model for cron job: 'default' (inherit Hermes) or 'openrouter/free'",
                "default": "default",
            },
            {
                "key": "prefetch_model",
                "description": "Prefetch model: 'default' (inherit Hermes), 'openrouter/free', or 'compression' (auxiliary task)",
                "default": "compression",
            },
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        """Persist pluton config values to the Hermes config.yaml under memory.pluton."""
        try:
            import yaml
            config_path = Path(hermes_home) / "config.yaml"
            existing = {}
            if config_path.exists():
                with open(config_path) as f:
                    existing = yaml.safe_load(f) or {}
            existing.setdefault("memory", {})
            existing["memory"]["pluton"] = values
            with open(config_path, "w") as f:
                yaml.dump(existing, f, default_flow_style=False)
        except Exception as e:
            logger.warning("Failed to save pluton config: %s", e)

    # -- Lifecycle --

    def initialize(self, session_id: str, **kwargs) -> None:
        """Full initialization: load state, apply config, ensure dirs, build FTS5 index, sync cron job."""
        self._hermes_home = kwargs.get("hermes_home", "")
        if not self._hermes_home:
            try:
                from hermes_constants import get_hermes_home
                self._hermes_home = str(get_hermes_home())
            except ImportError:
                self._hermes_home = str(Path.home() / ".hermes")

        self._paths = dream_paths(self._hermes_home)

        self._state = PlutonState.load(hermes_home=self._hermes_home)
        self._apply_config()
        ensure_dream_dirs(hermes_home=self._hermes_home)
        self._load_context()

        db_path = self._paths.dream_dir / "dream_search.db"
        self._search_index = DreamSearchIndex(db_path)

        knowledge_dir = self._paths.knowledge_dir
        if knowledge_dir.exists() and self._is_index_stale(db_path):
            logger.info("FTS5 index stale, rebuilding from %s", knowledge_dir)
            self._search_index.rebuild(knowledge_dir)
            db_path.touch()
        elif self._search_index.chunk_count() == 0 and knowledge_dir.exists():
            logger.info("FTS5 index empty, building from %s", knowledge_dir)
            self._search_index.rebuild(knowledge_dir)
            db_path.touch()

        self._ensure_cron_job()

        logger.info(
            "Pluton v4.1 initialized. Sessions: %d, Turns: %d, Consolidations: %d",
            self._state.sessions_since_consolidation,
            self._state.turns_since_consolidation,
            self._state.consolidations_run,
        )

    def _apply_config(self) -> None:
        """Resolve runtime config from Hermes config.yaml with model preset fallbacks."""
        try:
            from hermes_cli.config import load_config
            config = load_config()
            pluton_cfg = config.get("memory", {}).get("pluton", {})
            if "session_threshold" in pluton_cfg:
                self._state.session_threshold = int(pluton_cfg["session_threshold"])
            if "turn_threshold" in pluton_cfg:
                self._state.turn_threshold = int(pluton_cfg["turn_threshold"])

            # Resolve model presets for cron and prefetch
            # prefetch: "default" | "openrouter/free" | "compression" (auxiliary task)
            # cron: "default" | "openrouter/free"
            self._prefetch_task = pluton_cfg.get("prefetch_model", "compression")
            valid_prefetch = ("default", "openrouter/free", "compression")
            if self._prefetch_task not in valid_prefetch:
                logger.warning("Invalid prefetch_model '%s', falling back to 'compression'", self._prefetch_task)
                self._prefetch_task = "compression"

            cron_preset = pluton_cfg.get("cron_model", "default")
            self._cron_model_override = MODEL_PRESETS.get(cron_preset, {})
        except Exception:
            self._prefetch_task = "compression"
            self._cron_model_override = {}

    def _is_index_stale(self, db_path: Path) -> bool:
        """Check if FTS5 index is older than any wiki article or INDEX.md.

        Compares mtime of search.db against mtime of all .md files in
        01_knowledge/. If any article is newer than the DB, index is stale.
        Also stale if DB doesn't exist or has zero chunks.
        """
        try:
            if not db_path.exists():
                return True
            db_mtime = db_path.stat().st_mtime
            knowledge_dir = self._paths.knowledge_dir
            if not knowledge_dir.exists():
                return False
            for f in knowledge_dir.iterdir():
                if f.is_file() and f.suffix == ".md":
                    if f.stat().st_mtime > db_mtime:
                        return True
            return False
        except Exception:
            return True

    def _load_context(self) -> None:
        """Load and cache CONTEXT.md contents into _context_cache."""
        context_path = self._paths.context_file
        if context_path.exists():
            try:
                self._context_cache = context_path.read_text(encoding="utf-8").strip()
            except Exception:
                self._context_cache = ""
        else:
            self._context_cache = ""
        # Cache article count
        knowledge_dir = self._paths.knowledge_dir
        if knowledge_dir.exists():
            self._article_count = sum(
                1 for f in knowledge_dir.iterdir()
                if f.is_file() and not f.name.startswith(".") and f.name != "INDEX.md"
            )

    # -- System prompt --

    def system_prompt_block(self) -> str:
        """Assemble Dream Memory section for the system prompt: status header + cached context."""
        if not self._state:
            return ""

        parts = ["## Dream Memory v4.1"]

        if self._state.last_consolidation:
            parts.append(f"Last consolidation: {self._state.last_consolidation[:19]}")
            parts.append(
                f"Sessions since: {self._state.sessions_since_consolidation} | "
                f"Turns since: {self._state.turns_since_consolidation}"
            )
        else:
            parts.append("No consolidation yet - waiting for sufficient session data.")

        parts.append(f"Wiki: {self._article_count} articles")

        if self._context_cache:
            parts.append("")
            parts.append("### Memory Context")
            parts.append(self._context_cache)
        else:
            parts.append("Knowledge base empty. First dream cycle pending.")

        return "\n".join(parts)

    # -- Prefetch --

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Return the latest prefetch result, waiting for any in-flight search to finish."""
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=PREFETCH_JOIN_TIMEOUT)
        with self._prefetch_lock:
            result = self._prefetch_result
            self._prefetch_result = ""
            return result

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Launch background FTS5 search + LLM reasoning pipeline as a daemon thread."""
        if not query or not query.strip():
            return

        # Join any previous thread before starting a new one
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=2.0)

        self._prefetch_seq += 1
        seq = self._prefetch_seq

        def _background_search() -> None:
            try:
                chunks = []
                if self._search_index:
                    chunks = self._search_index.search(query, limit=PREFETCH_SEARCH_LIMIT, min_results=PREFETCH_MIN_RESULTS)

                if not chunks:
                    with self._prefetch_lock:
                        if seq == self._prefetch_seq:
                            self._prefetch_result = ""
                    return

                from agent.auxiliary_client import call_llm, extract_content_or_reasoning

                chunks_text = "\n\n---\n\n".join(chunks)
                if len(chunks_text) > PREFETCH_MAX_CHARS:
                    chunks_text = chunks_text[:PREFETCH_MAX_CHARS] + "\n\n[truncated]"

                # Resolve prefetch model config:
                #   "compression"  -> auxiliary task (default, configured via auxiliary.compression.*)
                #   "default"      -> inherit Hermes routing (no task, no overrides)
                #   "openrouter/free" -> explicit model + provider
                prefetch_task = self._prefetch_task
                call_kwargs = dict(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You search a user knowledge base for context relevant "
                                "to the current conversation. Read the provided text fragments. "
                                "Return ONLY facts directly relevant to the user's current topic. "
                                "Be concise - max 500 chars. No preamble, just the relevant facts."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Conversation topic: {query}\n\n"
                                f"Knowledge base fragments:\n{chunks_text}"
                            ),
                        },
                    ],
                    max_tokens=PREFETCH_MAX_TOKENS,
                    temperature=PREFETCH_TEMPERATURE,
                    timeout=PREFETCH_TIMEOUT,
                )

                if prefetch_task == "compression":
                    call_kwargs["task"] = "compression"
                elif prefetch_task == "openrouter/free":
                    call_kwargs["task"] = None
                    call_kwargs["model"] = "openrouter/free"
                    call_kwargs["provider"] = "openrouter"
                else:  # "default" or unknown -> inherit Hermes routing
                    call_kwargs["task"] = None

                response = call_llm(**call_kwargs)
                result = extract_content_or_reasoning(response) or ""

                with self._prefetch_lock:
                    if seq == self._prefetch_seq:
                        self._prefetch_result = result.strip()

            except Exception as e:
                logger.debug("Pluton prefetch failed: %s", e)
                with self._prefetch_lock:
                    if seq == self._prefetch_seq:
                        self._prefetch_result = ""

        self._prefetch_thread = threading.Thread(
            target=_background_search,
            daemon=True,
            name="pluton-prefetch",
        )
        self._prefetch_thread.start()

    # -- Sync --

    def sync_turn(self, user_content: str, assistant_content: str, *, session_id: str = "") -> None:
        """Increment turn counter and persist state periodically."""
        if not self._state:
            return
        with self._state_lock:
            self._state.turns_since_consolidation += 1
            should_save = self._state.turns_since_consolidation % STATE_SAVE_INTERVAL == 0
        if should_save:
            self._state.save(hermes_home=self._hermes_home)

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        """Increment session counter and auto-trigger dream cycle when threshold is met."""
        if not self._state:
            return
        with self._state_lock:
            self._state.sessions_since_consolidation += 1
            should_trigger = self._state.should_consolidate()
        self._state.save(hermes_home=self._hermes_home)

        if should_trigger:
            logger.info(
                "Dream threshold reached (%d sessions, %d turns). Triggering cron.",
                self._state.sessions_since_consolidation,
                self._state.turns_since_consolidation,
            )
            self._trigger_dream_cycle()

    # -- Tools --

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Register dream_search, dream_status, and dream_cycle tool schemas."""
        return [DREAM_SEARCH_SCHEMA, DREAM_STATUS_SCHEMA, DREAM_CYCLE_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        """Dispatch tool calls to the appropriate _handle_dream_* handler."""
        if tool_name == "dream_search":
            return self._handle_dream_search(args)
        elif tool_name == "dream_status":
            return self._handle_dream_status()
        elif tool_name == "dream_cycle":
            return self._handle_dream_cycle()
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    def _handle_dream_search(self, args: Dict[str, Any]) -> str:
        """Execute FTS5 search against the knowledge base and return matching chunks."""
        query = args.get("query", "")
        limit = max(1, min(int(args.get("limit", 10)), 50))
        if not query:
            return json.dumps({"error": "query is required"})
        if not self._search_index:
            return json.dumps({"error": "Search index not initialized"})
        results = self._search_index.search(query, limit=limit)
        return json.dumps({
            "success": True,
            "query": query,
            "results": results,
            "count": len(results),
        }, ensure_ascii=False)

    # -- Wiki analysis helpers --

    @staticmethod
    def _collect_wiki_pages(knowledge_dir: Path) -> Dict[str, Any]:
        """Scan knowledge dir and return page metadata.

        Returns dict with keys: articles, chars, has_index, has_log,
        page_names (set), page_texts (dict), retired (int).
        """
        result: Dict[str, Any] = {
            "articles": 0,
            "chars": 0,
            "retired": 0,
            "has_index": False,
            "has_log": False,
            "page_names": set(),
            "page_texts": {},
        }
        if not knowledge_dir.exists():
            return result

        for f in knowledge_dir.iterdir():
            if not f.is_file() or f.name.startswith("."):
                continue
            result["articles"] += 1
            try:
                text = f.read_text(encoding="utf-8")
                result["chars"] += len(text)
                if f.name == "INDEX.md":
                    result["has_index"] = True
                    continue
                if f.name == "log.md":
                    result["has_log"] = True
                    continue
                if text.lstrip().startswith("[RETIRED]"):
                    result["retired"] += 1
                page_name = f.stem
                result["page_names"].add(page_name)
                result["page_texts"][page_name] = text
            except Exception:
                pass
        return result

    @staticmethod
    def _lint_wiki(
        page_texts: Dict[str, str],
        all_page_names: set,
    ) -> Dict[str, Any]:
        """Validate frontmatter and wikilinks across wiki pages.

        Returns dict with keys: frontmatter_ok (str "N/M"),
        broken_wikilinks (list), orphan_pages (list).
        """
        fm_ok = 0
        fm_total = 0
        broken_wikilinks: List[str] = []
        orphan_pages: List[str] = []

        outbound: Dict[str, set] = {name: set() for name in all_page_names}
        inbound: Dict[str, set] = {name: set() for name in all_page_names}

        for page_name, text in page_texts.items():
            fm_total += 1
            if text.startswith("---"):
                fm_ok += 1
            for match in re.finditer(r'\[\[([^\]]+)\]\]', text):
                target = match.group(1).strip()
                outbound[page_name].add(target)
                if target in inbound:
                    inbound[target].add(page_name)

        for page_name, targets in outbound.items():
            for target in targets:
                if target not in all_page_names:
                    broken_wikilinks.append(f"{page_name} -> {target}")

        for page_name in all_page_names:
            if not inbound.get(page_name) and not outbound.get(page_name):
                orphan_pages.append(page_name)

        return {
            "frontmatter_ok": f"{fm_ok}/{fm_total}",
            "broken_wikilinks": broken_wikilinks[:10],
            "orphan_pages": orphan_pages[:10],
        }

    def _handle_dream_status(self) -> str:
        """Return consolidation status, wiki stats, frontmatter lint, and wikilink validation."""
        if not self._state:
            return json.dumps({"error": "Provider not initialized"})

        state = self._state
        knowledge_dir = self._paths.knowledge_dir

        wiki = self._collect_wiki_pages(knowledge_dir)
        lint = self._lint_wiki(wiki["page_texts"], wiki["page_names"])

        real_articles = wiki["articles"]
        if wiki["has_index"]:
            real_articles -= 1
        if wiki["has_log"]:
            real_articles -= 1

        context_chars = len(self._context_cache)
        index_chunks = self._search_index.chunk_count() if self._search_index else 0

        return json.dumps({
            "success": True,
            "version": 4,
            "last_consolidation": state.last_consolidation,
            "consolidations_run": state.consolidations_run,
            "sessions_since": state.sessions_since_consolidation,
            "turns_since": state.turns_since_consolidation,
            "session_threshold": state.session_threshold,
            "turn_threshold": state.turn_threshold,
            "ready": state.should_consolidate(),
            "wiki": {
                "articles": real_articles,
                "chars": wiki["chars"],
                "retired": wiki["retired"],
                "has_index": wiki["has_index"],
                "has_log": wiki["has_log"],
                "frontmatter_ok": lint["frontmatter_ok"],
                "lint": {
                    "broken_wikilinks": lint["broken_wikilinks"],
                    "orphan_pages": lint["orphan_pages"],
                },
            },
            "context": {"chars": context_chars, "max": CONTEXT_MAX_CHARS},
            "search_index": {"chunks": index_chunks},
            "last_changes": state.last_changes,
        }, ensure_ascii=False, indent=2)

    def _handle_dream_cycle(self) -> str:
        """Return the full cron prompt for manual dream cycle orchestration."""
        return self._resolve_cron_prompt(self._hermes_home)

    # -- Cron --

    def _trigger_dream_cycle(self) -> None:
        """Find and trigger the dream consolidation cron job, creating it if missing."""
        try:
            from cron.jobs import list_jobs, trigger_job
            for job in list_jobs(include_disabled=True):
                if job.get("name") == CRON_JOB_NAME:
                    trigger_job(job["id"])
                    logger.info("Triggered dream cycle cron job: %s", job["id"])
                    return
            logger.warning("Cron job '%s' not found - creating", CRON_JOB_NAME)
            self._ensure_cron_job()
        except Exception as e:
            logger.warning("Failed to trigger dream cycle: %s", e)

    @staticmethod
    def _resolve_cron_prompt(hermes_home: str) -> str:
        """Format the cron prompt template with resolved filesystem paths."""
        dream_dir = Path(hermes_home or Path.home() / ".hermes") / "memories" / "dream"
        return _CRON_PROMPT_TEMPLATE.format(
            knowledge_dir=dream_dir / "01_knowledge",
            context_file=dream_dir / "02_context" / "CONTEXT.md",
            state_file=dream_dir / "state.json",
        )

    def _ensure_cron_job(self) -> None:
        """Create or update the dream consolidation cron job, syncing prompt and model config."""
        try:
            from cron.jobs import create_job, list_jobs, update_job, parse_schedule
        except ImportError:
            logger.debug("cron module not available - skipping cron setup")
            return

        resolved_prompt = self._resolve_cron_prompt(self._hermes_home)

        # Build model override kwargs from preset (empty dict = inherit Hermes routing)
        model_kwargs = dict(self._cron_model_override)

        for job in list_jobs(include_disabled=True):
            if job.get("name") == CRON_JOB_NAME:
                updates = {}
                existing_prompt = job.get("prompt", "")
                if existing_prompt != resolved_prompt:
                    updates["prompt"] = resolved_prompt
                # Sync model/provider if preset changed
                for key in ("model", "provider", "base_url"):
                    if key in model_kwargs and job.get(key) != model_kwargs[key]:
                        updates[key] = model_kwargs[key]
                    elif key not in model_kwargs and job.get(key) is not None:
                        updates[key] = None  # clear override, back to default routing
                if updates:
                    try:
                        update_job(job["id"], updates)
                        logger.info("Updated cron job '%s': %s", CRON_JOB_NAME, list(updates.keys()))
                    except Exception as e:
                        logger.debug("Failed to update cron job: %s", e)
                return

        try:
            create_job(
                prompt=resolved_prompt,
                schedule="every 6h",
                name=CRON_JOB_NAME,
                repeat=0,
                skill="pluton-consolidation",
                **model_kwargs,
            )
            logger.info("Created cron job '%s' with model=%s", CRON_JOB_NAME, model_kwargs.get("model", "default"))
        except Exception as e:
            logger.warning("Failed to create cron job: %s", e)

    # -- Memory write mirror --

    def on_memory_write(self, action: str, target: str, content: str) -> None:
        """Hook for mirroring memory writes. Currently a no-op placeholder."""
        pass

    # -- Shutdown --

    def shutdown(self) -> None:
        """Persist state, close search index, and wait for in-flight prefetch thread."""
        if self._state:
            self._state.save(hermes_home=self._hermes_home)
        if self._search_index:
            self._search_index.close()
        if self._prefetch_thread and self._prefetch_thread.is_alive():
            self._prefetch_thread.join(timeout=PREFETCH_TIMEOUT)
