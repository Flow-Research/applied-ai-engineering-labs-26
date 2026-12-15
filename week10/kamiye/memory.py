"""
MemGPT-inspired Context & Memory Management layer (Packer et al., 2023).

Provides two comparable context managers enforcing the EXACT SAME active token
ceiling (`max_context_tokens`) so Week 10 isolates memory management fairly:

1. `SlidingWindowContextManager` (Baseline):
   Keeps system prompt + initial question pinned and silently drops oldest
   turn pairs (FIFO) once active context exceeds `max_context_tokens`.

2. `MemGPTMemoryManager` (Managed Memory):
   - Tier 1 — Core Working Memory: compact key-value block pinned inside the
     system prompt (`core_memory_set` / `core_memory_delete`), immune to eviction.
   - Tier 2 — Archival Memory: external searchable store outside the prompt
     (`archival_memory_insert` / `archival_memory_search`).
   - Automatic Eviction-to-Archival: when oldest turns are evicted to stay under
     `max_context_tokens`, full observations are automatically archived and
     replaced by a 1-line stub in a compact Evicted History Ledger.
   - Memory-Pressure Alert: notifies the agent when active context crosses
     `pressure_ratio` (default 72%) so it pins key facts before eviction.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple


TOKEN_RE = re.compile(r"[a-z0-9_@.\-]+")


def _tokenise(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def count_text_tokens(text: str, tokenizer: Any = None) -> int:
    """Count tokens using an HF tokenizer if provided, else a stable ~4-char heuristic."""
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return max(1, (len(text) + 3) // 4)


def count_messages_tokens(messages: List[Dict[str, str]], tokenizer: Any = None) -> int:
    """Estimate active prompt token count across a chat message list."""
    total = 0
    for msg in messages:
        # +4 per-message chat-template overhead
        total += 4 + count_text_tokens(str(msg.get("content", "")), tokenizer=tokenizer)
    return total


class SlidingWindowContextManager:
    """
    Naive FIFO sliding-window context manager (Week 10 baseline).

    Pins the system message and initial user question, and drops the oldest
    `(assistant, user_observation)` turn pairs whenever active tokens exceed
    `max_context_tokens`.
    """

    def __init__(
        self,
        max_context_tokens: int = 2400,
        tokenizer: Any = None,
    ):
        self.max_context_tokens = max_context_tokens
        self.tokenizer = tokenizer
        self.evicted_turns = 0
        self.evicted_tokens = 0
        self.peak_context_tokens = 0

    def build_messages(
        self,
        base_system_prompt: str,
        question: str,
        turns: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        """
        Assemble active chat messages under `max_context_tokens`.

        Mutates `turns` in place only by popping oldest evicted turn entries so
        subsequent steps reflect permanent FIFO loss.
        """
        evicted_this_step = 0
        while turns:
            candidate = self._assemble(base_system_prompt, question, turns)
            tok = count_messages_tokens(candidate, tokenizer=self.tokenizer)
            if tok <= self.max_context_tokens or len(turns) == 1:
                break
            dropped = turns.pop(0)
            dropped_tok = count_text_tokens(
                dropped["assistant"] + "\n" + dropped["observation"],
                tokenizer=self.tokenizer,
            )
            self.evicted_turns += 1
            self.evicted_tokens += dropped_tok
            evicted_this_step += 1

        messages = self._assemble(base_system_prompt, question, turns)
        active_tokens = count_messages_tokens(messages, tokenizer=self.tokenizer)
        # If even a single giant observation exceeds budget, hard-truncate that observation
        if active_tokens > self.max_context_tokens and turns:
            excess_chars = (active_tokens - self.max_context_tokens) * 4 + 80
            obs = turns[-1]["observation"]
            keep = max(200, len(obs) - excess_chars)
            turns[-1]["observation"] = obs[:keep] + "\n...[TRUNCATED BY CONTEXT CAP]"
            messages = self._assemble(base_system_prompt, question, turns)
            active_tokens = count_messages_tokens(messages, tokenizer=self.tokenizer)

        self.peak_context_tokens = max(self.peak_context_tokens, active_tokens)
        return messages, {
            "active_tokens": active_tokens,
            "evicted_this_step": evicted_this_step,
            "total_evicted_turns": self.evicted_turns,
            "pressure_warning": False,
        }

    @staticmethod
    def _assemble(
        system_prompt: str,
        question: str,
        turns: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        for turn in turns:
            msgs.append({"role": "assistant", "content": turn["assistant"]})
            msgs.append({"role": "user", "content": turn["observation"]})
        return msgs


class MemGPTMemoryManager:
    """
    Two-tier MemGPT-style memory & context manager (Packer et al., 2023).

    - Tier 1: Pinned Core Working Memory (key -> short fact string, rendered in system prompt).
    - Tier 2: External Archival Memory (searchable store outside the prompt).
    - Automatic Eviction-to-Archival + Compact History Ledger + Pressure Alerts.
    """

    def __init__(
        self,
        max_context_tokens: int = 2400,
        core_memory_max_chars: int = 1200,
        pressure_ratio: float = 0.72,
        tokenizer: Any = None,
    ):
        self.max_context_tokens = max_context_tokens
        self.core_memory_max_chars = core_memory_max_chars
        self.pressure_ratio = pressure_ratio
        self.tokenizer = tokenizer

        self.core_memory: Dict[str, str] = {}
        self.archival_store: List[Dict[str, Any]] = []
        self.evicted_ledger: List[str] = []

        self.evicted_turns = 0
        self.evicted_tokens = 0
        self.peak_context_tokens = 0
        self.pressure_alerts_fired = 0
        self.core_writes = 0
        self.archival_inserts = 0
        self.archival_searches = 0

    # --------------------------------------------------------
    # Tier 1: Core Working Memory operations
    # --------------------------------------------------------

    def core_set(self, key: str, value: str) -> str:
        if not isinstance(key, str) or not key.strip():
            return "ERROR: 'key' must be a non-empty string."
        if value is None or not str(value).strip():
            return "ERROR: 'value' must be a non-empty string."

        clean_key = key.strip()[:64]
        clean_val = str(value).strip()
        if len(clean_val) > 260:
            clean_val = clean_val[:257] + "..."

        projected = dict(self.core_memory)
        projected[clean_key] = clean_val
        total_chars = sum(len(k) + len(v) + 4 for k, v in projected.items())
        if total_chars > self.core_memory_max_chars:
            return (
                f"ERROR: Core Working Memory budget exceeded ({total_chars}/{self.core_memory_max_chars} chars). "
                "Delete an obsolete key with core_memory_delete or store verbose details in archival_memory_insert."
            )

        self.core_memory[clean_key] = clean_val
        self.core_writes += 1
        return f"OK: pinned core_memory[{clean_key!r}] = {clean_val!r} ({total_chars}/{self.core_memory_max_chars} chars used)."

    def core_delete(self, key: str) -> str:
        if not isinstance(key, str) or not key.strip():
            return "ERROR: 'key' must be a non-empty string."
        clean_key = key.strip()
        if clean_key not in self.core_memory:
            return f"ERROR: key {clean_key!r} not found in core memory."
        del self.core_memory[clean_key]
        return f"OK: removed core_memory[{clean_key!r}]."

    # --------------------------------------------------------
    # Tier 2: Archival Memory operations
    # --------------------------------------------------------

    def archival_insert(self, tag: str, content: str, source: str = "agent") -> str:
        if not isinstance(tag, str) or not tag.strip():
            return "ERROR: 'tag' must be a non-empty string."
        if not isinstance(content, str) or not content.strip():
            return "ERROR: 'content' must be a non-empty string."

        entry = {
            "id": len(self.archival_store) + 1,
            "tag": tag.strip()[:80],
            "source": source,
            "content": content.strip(),
            "tokens": _tokenise(f"{tag} {content}"),
        }
        self.archival_store.append(entry)
        if source == "agent":
            self.archival_inserts += 1
        return f"OK: stored archival record #{entry['id']} under tag {entry['tag']!r}."

    def archival_search(self, query: str, top_k: int = 3) -> str:
        self.archival_searches += 1
        if not isinstance(query, str) or not query.strip():
            return "ERROR: 'query' must be a non-empty string."
        if not self.archival_store:
            return "Archival memory is currently empty."
        if not isinstance(top_k, int) or top_k < 1 or top_k > 8:
            top_k = 3

        q_terms = _tokenise(query)
        if not q_terms:
            return "ERROR: query contained no searchable terms."

        n = len(self.archival_store)
        df = {
            t: sum(1 for rec in self.archival_store if t in rec["tokens"])
            for t in set(q_terms)
        }

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for rec in self.archival_store:
            score = 0.0
            tag_tokens = set(_tokenise(rec["tag"]))
            for term in q_terms:
                tf = rec["tokens"].count(term)
                if tf > 0:
                    idf = math.log((n + 1) / (df[term] + 1)) + 1.0
                    boost = 2.0 if term in tag_tokens else 1.0
                    score += (1.0 + math.log(tf)) * idf * boost
            if score > 0:
                scored.append((score, rec))

        if not scored:
            tags = ", ".join(r["tag"] for r in self.archival_store[-8:])
            return f"No archival entries matched {query!r}. Available tags: {tags}."

        scored.sort(key=lambda item: (-item[0], -item[1]["id"]))
        lines = [f"Top archival memory matches for {query!r}:"]
        for rank, (score, rec) in enumerate(scored[:top_k], start=1):
            snippet = self._extract_best_window(rec["content"], q_terms, max_chars=420)
            lines.append(
                f"{rank}. [#{rec['id']} tag={rec['tag']} score={score:.2f}]\n   {snippet}"
            )
        return "\n".join(lines)

    @staticmethod
    def _extract_best_window(text: str, query_terms: List[str], max_chars: int = 420) -> str:
        if len(text) <= max_chars:
            return text
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        term_set = set(query_terms)
        best_idx = 0
        best_hits = -1
        for i, line in enumerate(lines):
            hits = sum(1 for tok in _tokenise(line) if tok in term_set)
            if hits > best_hits:
                best_hits = hits
                best_idx = i
        window = " | ".join(lines[max(0, best_idx - 1) : best_idx + 4])
        if len(window) > max_chars:
            return window[: max_chars - 3] + "..."
        return window

    # --------------------------------------------------------
    # Rendering & Context Window Management
    # --------------------------------------------------------

    def render_memory_block(self) -> str:
        lines = ["=== CORE WORKING MEMORY (PINNED — SURVIVES EVICTION) ==="]
        if self.core_memory:
            for k, v in self.core_memory.items():
                lines.append(f"- {k}: {v}")
        else:
            lines.append("(empty — use core_memory_set to pin critical figures, doc IDs, or verdicts)")

        if self.evicted_ledger:
            lines.append("\n=== EVICTED TURN LEDGER (ARCHIVED — USE archival_memory_search TO RECALL) ===")
            # Keep ledger compact (last 10 entries)
            for item in self.evicted_ledger[-10:]:
                lines.append(f"- {item}")

        return "\n".join(lines)

    def build_messages(
        self,
        base_system_prompt: str,
        question: str,
        turns: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        """
        Enforce `max_context_tokens` by archiving evicted oldest turns into
        Archival Memory and injecting a pressure alert when nearing the cap.
        """
        evicted_this_step = 0

        while turns:
            candidate = self._assemble(base_system_prompt, question, turns)
            tok = count_messages_tokens(candidate, tokenizer=self.tokenizer)
            if tok <= self.max_context_tokens or len(turns) == 1:
                break
            dropped = turns.pop(0)
            self._archive_evicted_turn(dropped)
            evicted_this_step += 1

        messages = self._assemble(base_system_prompt, question, turns)
        active_tokens = count_messages_tokens(messages, tokenizer=self.tokenizer)

        # If a single giant observation still exceeds the cap, archive its full text
        # and keep a compact preview in the active turn so nothing is lost.
        if active_tokens > self.max_context_tokens and turns:
            last_turn = turns[-1]
            tag = f"step_{last_turn.get('step', '?')}_{last_turn.get('tool', 'obs')}"
            self.archival_insert(tag=tag, content=last_turn["observation"], source="auto_evict")
            excess_chars = (active_tokens - self.max_context_tokens) * 4 + 140
            obs = last_turn["observation"]
            keep = max(240, len(obs) - excess_chars)
            last_turn["observation"] = (
                obs[:keep]
                + f"\n...[COMPACTED; full text archived under tag '{tag}' — use archival_memory_search]"
            )
            messages = self._assemble(base_system_prompt, question, turns)
            active_tokens = count_messages_tokens(messages, tokenizer=self.tokenizer)

        # Inject MemGPT-style memory-pressure warning when approaching budget ceiling
        pressure_warning = active_tokens >= int(self.max_context_tokens * self.pressure_ratio)
        if pressure_warning and turns:
            self.pressure_alerts_fired += 1
            alert = (
                f"\n\n[MEMORY PRESSURE ALERT: {active_tokens}/{self.max_context_tokens} active tokens. "
                "Older observations will be evicted soon. Pin any needed figures/facts now with "
                "`core_memory_set` before reading more documents.]"
            )
            if "[MEMORY PRESSURE ALERT:" not in messages[-1]["content"]:
                messages[-1]["content"] = messages[-1]["content"] + alert
                active_tokens = count_messages_tokens(messages, tokenizer=self.tokenizer)

        self.peak_context_tokens = max(self.peak_context_tokens, active_tokens)
        return messages, {
            "active_tokens": active_tokens,
            "evicted_this_step": evicted_this_step,
            "total_evicted_turns": self.evicted_turns,
            "pressure_warning": pressure_warning,
            "core_memory_keys": list(self.core_memory.keys()),
            "archival_records": len(self.archival_store),
        }

    def _archive_evicted_turn(self, turn: Dict[str, Any]) -> None:
        step_num = turn.get("step", "?")
        tool_name = turn.get("tool", "turn")
        tool_args = turn.get("args", {})
        obs = turn.get("observation", "")
        dropped_tok = count_text_tokens(
            turn.get("assistant", "") + "\n" + obs,
            tokenizer=self.tokenizer,
        )
        self.evicted_turns += 1
        self.evicted_tokens += dropped_tok

        tag = f"evicted_s{step_num}_{tool_name}"
        if isinstance(tool_args, dict) and "doc_id" in tool_args:
            tag = f"evicted_s{step_num}_{tool_args['doc_id']}"

        self.archival_insert(tag=tag, content=obs, source="auto_evict")
        summary_arg = ""
        if isinstance(tool_args, dict) and tool_args:
            first_k, first_v = next(iter(tool_args.items()))
            summary_arg = f"{first_k}={str(first_v)[:40]}"
        self.evicted_ledger.append(f"S{step_num} {tool_name}({summary_arg}) -> archived [{tag}]")

    def _assemble(
        self,
        base_system_prompt: str,
        question: str,
        turns: List[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        full_system = f"{base_system_prompt}\n\n{self.render_memory_block()}"
        msgs = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": question},
        ]
        for turn in turns:
            msgs.append({"role": "assistant", "content": turn["assistant"]})
            msgs.append({"role": "user", "content": turn["observation"]})
        return msgs

    def stats(self) -> Dict[str, Any]:
        return {
            "evicted_turns": self.evicted_turns,
            "evicted_tokens": self.evicted_tokens,
            "peak_context_tokens": self.peak_context_tokens,
            "pressure_alerts_fired": self.pressure_alerts_fired,
            "core_writes": self.core_writes,
            "core_memory_final": dict(self.core_memory),
            "archival_inserts": self.archival_inserts,
            "archival_searches": self.archival_searches,
            "archival_total_records": len(self.archival_store),
        }
