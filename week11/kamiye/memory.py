"""
Week 11 Context & Memory Managers:
1. `SlidingWindowContextManager` — Naive FIFO truncation baseline (unchanged from Week 10).
2. `MemGPTv2MemoryManager` — Hardened MemGPT layer fixing all four Week 10 trace findings:
   - Batch `core_update(updates: dict)` pins multiple facts in 1 step (no 1-key-per-step tax).
   - One-shot alert cooldown (fires at most once every `alert_cooldown_steps` and never right
     after a memory write) to prevent sticky-alert thrashing.
   - Leaner system footprint (2 streamlined memory tools instead of 4) to preserve working context.
   - Automatic archival of evicted observations + compact Evicted Turn Ledger.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple


TOKEN_RE = re.compile(r"[a-z0-9_@.\-]+")


def _tokenise(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def count_text_tokens(text: str, tokenizer: Any = None) -> int:
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return max(1, (len(text) + 3) // 4)


def count_messages_tokens(messages: List[Dict[str, str]], tokenizer: Any = None) -> int:
    return sum(
        4 + count_text_tokens(str(m.get("content", "")), tokenizer=tokenizer)
        for m in messages
    )


class SlidingWindowContextManager:
    """Naive FIFO sliding-window truncation under `max_context_tokens`."""

    def __init__(self, max_context_tokens: int = 2400, tokenizer: Any = None):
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
        step: int = 1,
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
        evicted_this_step = 0
        while turns:
            candidate = self._assemble(base_system_prompt, question, turns)
            tok = count_messages_tokens(candidate, tokenizer=self.tokenizer)
            if tok <= self.max_context_tokens or len(turns) == 1:
                break
            dropped = turns.pop(0)
            self.evicted_turns += 1
            self.evicted_tokens += count_text_tokens(
                dropped["assistant"] + "\n" + dropped["observation"],
                tokenizer=self.tokenizer,
            )
            evicted_this_step += 1

        messages = self._assemble(base_system_prompt, question, turns)
        active_tokens = count_messages_tokens(messages, tokenizer=self.tokenizer)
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
    def _assemble(system_prompt: str, question: str, turns: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        for t in turns:
            msgs.append({"role": "assistant", "content": t["assistant"]})
            msgs.append({"role": "user", "content": t["observation"]})
        return msgs


class MemGPTv2MemoryManager:
    """
    Hardened Week 11 MemGPT-v2 memory & context manager.

    Fixes Week 10 failure modes:
    - Batch `core_update` pins multiple facts in a single tool call.
    - Cooldown-gated memory-pressure alerts (`alert_cooldown_steps=3`) prevent thrashing.
    - Tracks repeated key overwrites explicitly for failure-mode auditing.
    """

    def __init__(
        self,
        max_context_tokens: int = 2400,
        core_memory_max_chars: int = 1400,
        pressure_ratio: float = 0.70,
        alert_cooldown_steps: int = 2,
        tokenizer: Any = None,
    ):
        self.max_context_tokens = max_context_tokens
        self.core_memory_max_chars = core_memory_max_chars
        self.pressure_ratio = pressure_ratio
        self.alert_cooldown_steps = alert_cooldown_steps
        self.tokenizer = tokenizer

        self.core_memory: Dict[str, str] = {}
        self.archival_store: List[Dict[str, Any]] = []
        self.evicted_ledger: List[str] = []

        self.evicted_turns = 0
        self.evicted_tokens = 0
        self.peak_context_tokens = 0
        self.pressure_alerts_fired = 0
        self._last_alert_step = -99
        self.core_write_calls = 0
        self.core_keys_written = 0
        self.core_redundant_overwrites = 0
        self.archival_searches = 0

    def core_update(self, updates: Dict[str, Any]) -> str:
        """Batch-pin one or more {key: value} facts into Core Working Memory in a single turn."""
        if not isinstance(updates, dict) or not updates:
            return "ERROR: 'updates' must be a non-empty JSON object of {key: value} pairs."

        # Gracefully accept legacy {"key": "k", "value": "v"} shape too
        if set(updates.keys()) == {"key", "value"} and isinstance(updates["key"], str):
            updates = {updates["key"]: updates["value"]}

        projected = dict(self.core_memory)
        added_keys: List[str] = []
        for raw_k, raw_v in updates.items():
            k = str(raw_k).strip()[:64]
            if not k:
                continue
            if raw_v is None or str(raw_v).strip() == "":
                projected.pop(k, None)
                continue
            v = str(raw_v).strip()
            if len(v) > 220:
                v = v[:217] + "..."
            if self.core_memory.get(k) == v:
                self.core_redundant_overwrites += 1
            projected[k] = v
            added_keys.append(k)

        total_chars = sum(len(k) + len(v) + 4 for k, v in projected.items())
        if total_chars > self.core_memory_max_chars:
            return (
                f"ERROR: Core Memory exceeds {self.core_memory_max_chars} chars ({total_chars}). "
                "Keep values concise or set obsolete keys to empty string to remove them."
            )

        self.core_memory = projected
        self.core_write_calls += 1
        self.core_keys_written += len(added_keys)
        return (
            f"OK: updated {len(added_keys)} core memory key(s) {added_keys} "
            f"({total_chars}/{self.core_memory_max_chars} chars used). Proceed to next doc or calculation."
        )

    def archival_insert(self, tag: str, content: str, source: str = "auto_evict") -> str:
        entry = {
            "id": len(self.archival_store) + 1,
            "tag": str(tag).strip()[:80],
            "source": source,
            "content": str(content).strip(),
            "tokens": _tokenise(f"{tag} {content}"),
        }
        self.archival_store.append(entry)
        return f"OK: archived #{entry['id']} [{entry['tag']}]."

    def archival_search(self, query: str, top_k: int = 3) -> str:
        self.archival_searches += 1
        if not isinstance(query, str) or not query.strip():
            return "ERROR: 'query' must be a non-empty string."
        if not self.archival_store:
            return "Archival memory is empty."
        if not isinstance(top_k, int) or top_k < 1 or top_k > 6:
            top_k = 3

        q_terms = _tokenise(query)
        if not q_terms:
            return "ERROR: query contained no searchable terms."

        n = len(self.archival_store)
        df = {t: sum(1 for r in self.archival_store if t in r["tokens"]) for t in set(q_terms)}

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for rec in self.archival_store:
            score = 0.0
            tag_toks = set(_tokenise(rec["tag"]))
            for term in q_terms:
                tf = rec["tokens"].count(term)
                if tf > 0:
                    idf = math.log((n + 1) / (df[term] + 1)) + 1.0
                    score += (1.0 + math.log(tf)) * idf * (2.0 if term in tag_toks else 1.0)
            if score > 0:
                scored.append((score, rec))

        if not scored:
            tags = ", ".join(r["tag"] for r in self.archival_store[-8:])
            return f"No archival matches for {query!r}. Available tags: {tags}."

        scored.sort(key=lambda item: (-item[0], -item[1]["id"]))
        lines = [f"Archival matches for {query!r}:"]
        for rank, (score, rec) in enumerate(scored[:top_k], start=1):
            snippet = self._extract_window(rec["content"], q_terms, max_chars=420)
            lines.append(f"{rank}. [tag={rec['tag']} score={score:.2f}] {snippet}")
        return "\n".join(lines)

    @staticmethod
    def _extract_window(text: str, query_terms: List[str], max_chars: int = 420) -> str:
        if len(text) <= max_chars:
            return text
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        term_set = set(query_terms)
        best_i, best_h = 0, -1
        for i, ln in enumerate(lines):
            h = sum(1 for tok in _tokenise(ln) if tok in term_set)
            if h > best_h:
                best_h, best_i = h, i
        window = " | ".join(lines[max(0, best_i - 1) : best_i + 4])
        return window[: max_chars - 3] + "..." if len(window) > max_chars else window

    def render_memory_block(self) -> str:
        lines = ["[CORE MEMORY — PINNED]"]
        if self.core_memory:
            for k, v in self.core_memory.items():
                lines.append(f"- {k}: {v}")
        else:
            lines.append("(empty)")
        if self.evicted_ledger:
            lines.append("[EVICTED — USE archival_memory_search]")
            for item in self.evicted_ledger[-8:]:
                lines.append(f"- {item}")
        return "\n".join(lines)

    def build_messages(
        self,
        base_system_prompt: str,
        question: str,
        turns: List[Dict[str, Any]],
        step: int = 1,
    ) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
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

        if active_tokens > self.max_context_tokens and turns:
            last_turn = turns[-1]
            tag = f"s{last_turn.get('step', '?')}_{last_turn.get('tool', 'obs')}"
            self.archival_insert(tag=tag, content=last_turn["observation"])
            excess_chars = (active_tokens - self.max_context_tokens) * 4 + 140
            obs = last_turn["observation"]
            keep = max(240, len(obs) - excess_chars)
            last_turn["observation"] = (
                obs[:keep] + f"\n...[COMPACTED; full text in archival tag '{tag}']"
            )
            messages = self._assemble(base_system_prompt, question, turns)
            active_tokens = count_messages_tokens(messages, tokenizer=self.tokenizer)

        # Cooldown-gated pressure alert: fire at most once every `alert_cooldown_steps`,
        # and NEVER right after the agent just wrote to Core Memory.
        last_tool = turns[-1].get("tool") if turns else None
        over_threshold = active_tokens >= int(self.max_context_tokens * self.pressure_ratio)
        cooldown_ready = (step - self._last_alert_step) >= self.alert_cooldown_steps
        pressure_warning = (
            over_threshold
            and cooldown_ready
            and bool(turns)
            and last_tool != "core_memory_update"
        )

        if pressure_warning:
            self.pressure_alerts_fired += 1
            self._last_alert_step = step
            alert = (
                f"\n\n[MEMORY NOTE ({active_tokens}/{self.max_context_tokens} tok): "
                "If you need any unpinned numbers from recent docs, save them together in ONE "
                "`core_memory_update` call; otherwise continue directly to your next read/calculation.]"
            )
            if "[MEMORY NOTE (" not in messages[-1]["content"]:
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
        self.evicted_turns += 1
        self.evicted_tokens += count_text_tokens(
            turn.get("assistant", "") + "\n" + obs,
            tokenizer=self.tokenizer,
        )
        tag = f"s{step_num}_{tool_name}"
        if isinstance(tool_args, dict) and "doc_id" in tool_args:
            tag = f"s{step_num}_{tool_args['doc_id']}"
        self.archival_insert(tag=tag, content=obs)
        self.evicted_ledger.append(f"S{step_num}:{tag}")

    def _assemble(self, base_system_prompt: str, question: str, turns: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        full_system = f"{base_system_prompt}\n\n{self.render_memory_block()}"
        msgs = [
            {"role": "system", "content": full_system},
            {"role": "user", "content": question},
        ]
        for t in turns:
            msgs.append({"role": "assistant", "content": t["assistant"]})
            msgs.append({"role": "user", "content": t["observation"]})
        return msgs

    def stats(self) -> Dict[str, Any]:
        return {
            "evicted_turns": self.evicted_turns,
            "evicted_tokens": self.evicted_tokens,
            "peak_context_tokens": self.peak_context_tokens,
            "pressure_alerts_fired": self.pressure_alerts_fired,
            "core_write_calls": self.core_write_calls,
            "core_keys_written": self.core_keys_written,
            "core_redundant_overwrites": self.core_redundant_overwrites,
            "core_memory_final": dict(self.core_memory),
            "archival_searches": self.archival_searches,
            "archival_total_records": len(self.archival_store),
        }
