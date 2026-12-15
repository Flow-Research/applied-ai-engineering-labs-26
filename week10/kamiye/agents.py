"""
Week 10 long-horizon agent arms comparing naive context eviction vs. MemGPT memory.

Applies all three Week 9 trace-audit fixes upfront so formatting bugs do not
confound context/memory evaluation:
- `json.JSONDecoder(strict=False)` to tolerate literal newlines in `"thought"`.
- `max_new_tokens=512` + explicit 1-sentence `"thought"` rule.
- `max_steps=12` for multi-document long-horizon audits.

Arms (all on the same model and archive corpus):
1. `sliding_window_agent` — Naive FIFO eviction under `max_context_tokens`.
2. `memgpt_agent` — Two-tier Core Working Memory + Archival Memory + auto-eviction
   archival + memory-pressure alerts under the exact same `max_context_tokens`.
3. `unbounded_react_agent` — Optional uncapped reference arm (no eviction).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .llm_client import BaseLLMClient, GenerationResult
from .memory import (
    MemGPTMemoryManager,
    SlidingWindowContextManager,
    count_messages_tokens,
)
from .tools import DEFAULT_CORPUS_DIR, ResearchArchiveToolbox


CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    Extract the first valid JSON dictionary from model output.

    Uses `strict=False` so literal newlines inside `"thought"` strings (which
    caused 4 of 9 parse errors in Week 9) do not break valid JSON objects.
    """
    if not text:
        return None

    candidates = [text]
    for match in CODE_FENCE_PATTERN.finditer(text):
        candidates.insert(0, match.group(1))

    decoder = json.JSONDecoder(strict=False)
    for chunk in candidates:
        for idx, char in enumerate(chunk):
            if char != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(chunk[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    return None


def parse_decision(text: str) -> Optional[Dict[str, Any]]:
    """Parse an agent decision JSON object requiring a `type` field."""
    obj = parse_json_object(text)
    if obj is None or "type" not in obj:
        return None
    return obj


def _build_base_system_prompt(toolbox: ResearchArchiveToolbox, memgpt_mode: bool) -> str:
    mem_guidance = ""
    if memgpt_mode:
        mem_guidance = (
            "\nMemory Management Strategy (MemGPT):\n"
            "- Your active context window is strictly capped—older document observations WILL be evicted.\n"
            "- Immediately after reading a document, pin key numbers, doc IDs, or verdicts in Core Working Memory "
            "using `core_memory_set` (Core Working Memory is always visible and NEVER evicted).\n"
            "- Evicted observations are automatically saved to Archival Memory; if you need a detail from an "
            "evicted turn listed in the ledger, call `archival_memory_search` instead of re-reading full documents.\n"
        )

    return (
        "You are an Applied AI Research Auditor conducting long-horizon multi-document audits.\n"
        "Verify every number, errata correction, retraction, peer-review finding, and threshold from archive documents.\n\n"
        f"{toolbox.tool_schema_prompt()}"
        f"{mem_guidance}\n"
        "On each turn, respond with EXACTLY ONE JSON object:\n"
        '1. To call a tool:\n'
        '{"type": "tool_call", "thought": "<1 short sentence, under 25 words>", "tool": "<tool_name>", "args": {<args>}}\n'
        '2. When ready to give your verified final answer:\n'
        '{"type": "final", "answer": "<exact concise answer>", "evidence": ["<doc_id_1>", "<doc_id_2>"]}\n\n'
        "Strict formatting rules:\n"
        "- Keep \"thought\" to ONE short sentence (under 25 words, no bullet lists or essays).\n"
        "- Never invent tool observations or use \"final\" as a tool name.\n"
        "- Use `calculator` for all arithmetic.\n"
        "- Output valid JSON with double quotes."
    )


def _run_managed_loop(
    arm_name: str,
    llm: BaseLLMClient,
    toolbox: ResearchArchiveToolbox,
    question: str,
    context_manager: Any,
    memgpt_mode: bool,
    max_steps: int = 12,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    """Shared execution engine for sliding-window, MemGPT, and unbounded arms."""
    base_system = _build_base_system_prompt(toolbox, memgpt_mode=memgpt_mode)
    turns: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []

    tool_calls = 0
    memory_tool_calls = 0
    llm_calls = 0
    parse_errors = 0
    input_tokens = 0
    output_tokens = 0
    total_latency = 0.0
    peak_context_tokens = 0

    for step in range(1, max_steps + 1):
        if context_manager is not None:
            messages, ctx_meta = context_manager.build_messages(base_system, question, turns)
        else:
            messages = [
                {"role": "system", "content": base_system},
                {"role": "user", "content": question},
            ]
            for t in turns:
                messages.append({"role": "assistant", "content": t["assistant"]})
                messages.append({"role": "user", "content": t["observation"]})
            active_tok = count_messages_tokens(messages, tokenizer=getattr(llm, "tokenizer", None))
            ctx_meta = {
                "active_tokens": active_tok,
                "evicted_this_step": 0,
                "total_evicted_turns": 0,
                "pressure_warning": False,
            }

        peak_context_tokens = max(peak_context_tokens, ctx_meta["active_tokens"])

        res: GenerationResult = llm.generate(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )
        llm_calls += 1
        input_tokens += res.input_tokens
        output_tokens += res.output_tokens
        total_latency += res.latency_s

        decision = parse_decision(res.text)
        step_rec: Dict[str, Any] = {
            "step": step,
            "context_meta": ctx_meta,
            "model_output": res.text,
            "decision": decision,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "latency_s": res.latency_s,
        }
        trace.append(step_rec)

        if decision is None:
            parse_errors += 1
            turns.append(
                {
                    "step": step,
                    "tool": "parse_error",
                    "args": {},
                    "assistant": res.text[:300],
                    "observation": (
                        "Invalid JSON. Keep \"thought\" under 25 words on one line and respond with "
                        'EXACTLY ONE JSON object: {"type": "tool_call", ...} or {"type": "final", "answer": "..."}.'
                    ),
                }
            )
            continue

        dtype = decision.get("type")
        if dtype == "final":
            return _finalize_result(
                arm_name=arm_name,
                answer=str(decision.get("answer", "")).strip(),
                evidence=decision.get("evidence", []),
                steps=step,
                tool_calls=tool_calls,
                memory_tool_calls=memory_tool_calls,
                llm_calls=llm_calls,
                parse_errors=parse_errors,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_latency=total_latency,
                peak_context_tokens=peak_context_tokens,
                context_manager=context_manager,
                trace=trace,
            )

        if dtype == "tool_call":
            tool_name = str(decision.get("tool", "")).strip()
            tool_args = decision.get("args", {})
            observation = toolbox.execute(tool_name, tool_args)
            tool_calls += 1
            if tool_name in ResearchArchiveToolbox.MEMORY_TOOLS:
                memory_tool_calls += 1

            step_rec["tool"] = tool_name
            step_rec["args"] = tool_args
            step_rec["observation"] = observation

            turns.append(
                {
                    "step": step,
                    "tool": tool_name,
                    "args": tool_args if isinstance(tool_args, dict) else {},
                    "assistant": res.text,
                    "observation": f"Observation ({tool_name}):\n{observation}",
                }
            )
            continue

        parse_errors += 1
        turns.append(
            {
                "step": step,
                "tool": "unknown_type",
                "args": {},
                "assistant": res.text[:300],
                "observation": 'Unknown "type". Use either "tool_call" or "final".',
            }
        )

    return _finalize_result(
        arm_name=arm_name,
        answer="NO FINAL ANSWER",
        evidence=[],
        steps=max_steps,
        tool_calls=tool_calls,
        memory_tool_calls=memory_tool_calls,
        llm_calls=llm_calls,
        parse_errors=parse_errors,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_latency=total_latency,
        peak_context_tokens=peak_context_tokens,
        context_manager=context_manager,
        trace=trace,
    )


def _finalize_result(
    arm_name: str,
    answer: str,
    evidence: Any,
    steps: int,
    tool_calls: int,
    memory_tool_calls: int,
    llm_calls: int,
    parse_errors: int,
    input_tokens: int,
    output_tokens: int,
    total_latency: float,
    peak_context_tokens: int,
    context_manager: Any,
    trace: List[Dict[str, Any]],
) -> Dict[str, Any]:
    mem_stats: Dict[str, Any] = {}
    evicted_turns = 0
    if isinstance(context_manager, MemGPTMemoryManager):
        mem_stats = context_manager.stats()
        evicted_turns = context_manager.evicted_turns
    elif isinstance(context_manager, SlidingWindowContextManager):
        evicted_turns = context_manager.evicted_turns
        mem_stats = {
            "evicted_turns": context_manager.evicted_turns,
            "evicted_tokens": context_manager.evicted_tokens,
            "peak_context_tokens": context_manager.peak_context_tokens,
        }

    return {
        "arm": arm_name,
        "answer": answer,
        "evidence": evidence if isinstance(evidence, list) else [],
        "steps": steps,
        "tool_calls": tool_calls,
        "memory_tool_calls": memory_tool_calls,
        "llm_calls": llm_calls,
        "parse_errors": parse_errors,
        "evicted_turns": evicted_turns,
        "peak_context_tokens": peak_context_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency_s": round(total_latency, 4),
        "memory_stats": mem_stats,
        "trace": trace,
    }


def sliding_window_agent(
    llm: BaseLLMClient,
    question: str,
    corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
    max_context_tokens: int = 2400,
    max_steps: int = 12,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    """Arm 1 (Baseline): Multi-tool ReAct under naive FIFO sliding-window truncation."""
    toolbox = ResearchArchiveToolbox(corpus_dir=corpus_dir, memory_manager=None)
    ctx_mgr = SlidingWindowContextManager(
        max_context_tokens=max_context_tokens,
        tokenizer=getattr(llm, "tokenizer", None),
    )
    return _run_managed_loop(
        arm_name="sliding_window",
        llm=llm,
        toolbox=toolbox,
        question=question,
        context_manager=ctx_mgr,
        memgpt_mode=False,
        max_steps=max_steps,
        max_new_tokens=max_new_tokens,
    )


def memgpt_agent(
    llm: BaseLLMClient,
    question: str,
    corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
    max_context_tokens: int = 2400,
    max_steps: int = 12,
    max_new_tokens: int = 512,
    core_memory_max_chars: int = 1200,
) -> Dict[str, Any]:
    """Arm 2 (MemGPT): Multi-tool agent with Core Working Memory + Archival Memory."""
    mem_mgr = MemGPTMemoryManager(
        max_context_tokens=max_context_tokens,
        core_memory_max_chars=core_memory_max_chars,
        tokenizer=getattr(llm, "tokenizer", None),
    )
    toolbox = ResearchArchiveToolbox(corpus_dir=corpus_dir, memory_manager=mem_mgr)
    return _run_managed_loop(
        arm_name="memgpt",
        llm=llm,
        toolbox=toolbox,
        question=question,
        context_manager=mem_mgr,
        memgpt_mode=True,
        max_steps=max_steps,
        max_new_tokens=max_new_tokens,
    )


def unbounded_react_agent(
    llm: BaseLLMClient,
    question: str,
    corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
    max_steps: int = 12,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    """Optional Arm 3 (Oracle Reference): Multi-tool ReAct with no context cap."""
    toolbox = ResearchArchiveToolbox(corpus_dir=corpus_dir, memory_manager=None)
    return _run_managed_loop(
        arm_name="unbounded",
        llm=llm,
        toolbox=toolbox,
        question=question,
        context_manager=None,
        memgpt_mode=False,
        max_steps=max_steps,
        max_new_tokens=max_new_tokens,
    )
