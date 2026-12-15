"""
Week 11 agent arms evaluated inside the HAL-style 15-case benchmark harness:
1. `baseline_sliding` — Naive FIFO sliding-window truncation under `max_context_tokens`.
2. `memgpt_v2` — Hardened Week 9–10 agent with batch `core_memory_update`, cooldown-gated
   memory alerts, comparison-safe calculator, and explicit abstention rules.
3. `unbounded_react` — Optional uncapped reference arm.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .llm_client import BaseLLMClient, GenerationResult
from .memory import (
    MemGPTv2MemoryManager,
    SlidingWindowContextManager,
    count_messages_tokens,
)
from .tools import DEFAULT_CORPUS_DIR, ResearchArchiveToolbox


CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract first valid JSON dict, allowing literal newlines inside strings (`strict=False`)."""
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
    obj = parse_json_object(text)
    if obj is None or "type" not in obj:
        return None
    return obj


def _build_system_prompt(toolbox: ResearchArchiveToolbox, memgpt_mode: bool) -> str:
    mem_rules = ""
    if memgpt_mode:
        mem_rules = (
            "\nMemory rules (strict context cap):\n"
            "- Save ALL needed figures from a document in ONE batch `core_memory_update` call (never overwrite identical keys).\n"
            "- Keep separate input/output token counts intact when rates differ (do not collapse into a single total).\n"
            "- Use `archival_memory_search` to recall details from evicted turns instead of re-reading full documents.\n"
        )

    return (
        "You are an Applied AI Research Auditor verifying claims strictly from local archive documents.\n"
        "Always check relevant errata, retractions, peer-review notes, cost models, and policy rules.\n"
        "If a requested metric is genuinely not recorded anywhere in the archive, do NOT guess—return `INSUFFICIENT_EVIDENCE`.\n\n"
        f"{toolbox.tool_schema_prompt()}"
        f"{mem_rules}\n"
        "Respond with EXACTLY ONE JSON object per turn:\n"
        '1. Tool call: {"type": "tool_call", "thought": "<1 short sentence, <25 words>", "tool": "<tool_name>", "args": {...}}\n'
        '2. Final answer: {"type": "final", "answer": "<exact concise answer>", "evidence": ["<doc_id>", ...]}\n\n'
        "Rules:\n"
        "- Keep \"thought\" to ONE short sentence (<25 words, no bullet lists).\n"
        "- Omit `section` in `read_document` unless you saw the exact heading in `list_documents`.\n"
        "- Never use \"final\" as a tool name; use `calculator` for arithmetic and comparisons."
    )


def _run_agent_loop(
    arm_name: str,
    llm: BaseLLMClient,
    toolbox: ResearchArchiveToolbox,
    question: str,
    context_manager: Any,
    memgpt_mode: bool,
    max_steps: int = 12,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    base_system = _build_system_prompt(toolbox, memgpt_mode=memgpt_mode)
    turns: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = []

    tool_calls = 0
    memory_tool_calls = 0
    tool_errors = 0
    llm_calls = 0
    parse_errors = 0
    input_tokens = 0
    output_tokens = 0
    total_latency = 0.0
    peak_context_tokens = 0
    docs_read: List[str] = []

    for step in range(1, max_steps + 1):
        if context_manager is not None:
            messages, ctx_meta = context_manager.build_messages(
                base_system, question, turns, step=step
            )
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
                    "assistant": res.text[:260],
                    "observation": (
                        'Invalid JSON. Keep "thought" to 1 short sentence and return '
                        'EXACTLY ONE JSON object with "type": "tool_call" or "type": "final".'
                    ),
                }
            )
            continue

        dtype = decision.get("type")
        if dtype == "final":
            return _finalize(
                arm_name=arm_name,
                answer=str(decision.get("answer", "")).strip(),
                evidence=decision.get("evidence", []),
                steps=step,
                tool_calls=tool_calls,
                memory_tool_calls=memory_tool_calls,
                tool_errors=tool_errors,
                llm_calls=llm_calls,
                parse_errors=parse_errors,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_latency=total_latency,
                peak_context_tokens=peak_context_tokens,
                docs_read=docs_read,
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
            if observation.startswith("ERROR:"):
                tool_errors += 1
            if tool_name == "read_document" and isinstance(tool_args, dict) and not observation.startswith("ERROR:"):
                did = str(tool_args.get("doc_id", "")).strip().removesuffix(".md")
                if did:
                    docs_read.append(did)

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
                "assistant": res.text[:260],
                "observation": 'Unknown "type". Use "tool_call" or "final".',
            }
        )

    return _finalize(
        arm_name=arm_name,
        answer="NO FINAL ANSWER",
        evidence=[],
        steps=max_steps,
        tool_calls=tool_calls,
        memory_tool_calls=memory_tool_calls,
        tool_errors=tool_errors,
        llm_calls=llm_calls,
        parse_errors=parse_errors,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_latency=total_latency,
        peak_context_tokens=peak_context_tokens,
        docs_read=docs_read,
        context_manager=context_manager,
        trace=trace,
    )


def _finalize(
    arm_name: str,
    answer: str,
    evidence: Any,
    steps: int,
    tool_calls: int,
    memory_tool_calls: int,
    tool_errors: int,
    llm_calls: int,
    parse_errors: int,
    input_tokens: int,
    output_tokens: int,
    total_latency: float,
    peak_context_tokens: int,
    docs_read: List[str],
    context_manager: Any,
    trace: List[Dict[str, Any]],
) -> Dict[str, Any]:
    mem_stats: Dict[str, Any] = {}
    evicted_turns = 0
    if isinstance(context_manager, MemGPTv2MemoryManager):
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
        "tool_errors": tool_errors,
        "llm_calls": llm_calls,
        "parse_errors": parse_errors,
        "evicted_turns": evicted_turns,
        "peak_context_tokens": peak_context_tokens,
        "docs_read": docs_read,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency_s": round(total_latency, 4),
        "memory_stats": mem_stats,
        "trace": trace,
    }


def baseline_sliding_agent(
    llm: BaseLLMClient,
    question: str,
    corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
    max_context_tokens: int = 2400,
    max_steps: int = 12,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    """Arm 1: Naive FIFO sliding-window baseline under `max_context_tokens`."""
    tb = ResearchArchiveToolbox(corpus_dir=corpus_dir, memory_manager=None)
    cm = SlidingWindowContextManager(
        max_context_tokens=max_context_tokens,
        tokenizer=getattr(llm, "tokenizer", None),
    )
    return _run_agent_loop(
        arm_name="baseline_sliding",
        llm=llm,
        toolbox=tb,
        question=question,
        context_manager=cm,
        memgpt_mode=False,
        max_steps=max_steps,
        max_new_tokens=max_new_tokens,
    )


def memgpt_v2_agent(
    llm: BaseLLMClient,
    question: str,
    corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
    max_context_tokens: int = 2400,
    max_steps: int = 12,
    max_new_tokens: int = 512,
) -> Dict[str, Any]:
    """Arm 2: Hardened Week 11 MemGPT-v2 agent (batch updates + alert cooldown + comparison-safe calc)."""
    mm = MemGPTv2MemoryManager(
        max_context_tokens=max_context_tokens,
        tokenizer=getattr(llm, "tokenizer", None),
    )
    tb = ResearchArchiveToolbox(corpus_dir=corpus_dir, memory_manager=mm)
    return _run_agent_loop(
        arm_name="memgpt_v2",
        llm=llm,
        toolbox=tb,
        question=question,
        context_manager=mm,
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
    """Optional Arm 3: Uncapped ReAct reference (no context eviction)."""
    tb = ResearchArchiveToolbox(corpus_dir=corpus_dir, memory_manager=None)
    return _run_agent_loop(
        arm_name="unbounded_react",
        llm=llm,
        toolbox=tb,
        question=question,
        context_manager=None,
        memgpt_mode=False,
        max_steps=max_steps,
        max_new_tokens=max_new_tokens,
    )
