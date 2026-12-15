"""
Week 9 agent architectures extending Week 3's minimal ReAct loop.

Three comparable experimental arms sharing the exact same model and toolbox:
1. `direct_answer`: No tools baseline.
2. `react_agent`: Multi-tool flat ReAct loop (greedy single-step action selection).
3. `tot_planner_agent`: Tree-of-Thoughts (Yao et al., 2023) inspired agent with
   explicit task decomposition, candidate action branching, state scoring
   (`sure`/`maybe`/`impossible`), and dead-end backtracking.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .llm_client import BaseLLMClient, GenerationResult
from .tools import ResearchArchiveToolbox


# ============================================================
# Shared JSON Parsing Helpers
# ============================================================

CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    Extract the first valid JSON dictionary from model output.

    Supports both raw JSON and fenced ```json ... ``` blocks, using Python's
    JSONDecoder.raw_decode (consistent with Week 3's `parse_decision`).
    """
    if not text:
        return None

    candidates = [text]
    for match in CODE_FENCE_PATTERN.finditer(text):
        candidates.insert(0, match.group(1))

    decoder = json.JSONDecoder()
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
    """Parse an agent decision object requiring a `type` field (`tool_call` or `final`)."""
    obj = parse_json_object(text)
    if obj is None or "type" not in obj:
        return None
    return obj


def _action_signature(decision: Dict[str, Any]) -> str:
    """Canonical signature used to deduplicate candidate branches and detect repeats."""
    dtype = str(decision.get("type", "")).strip()
    if dtype == "final":
        return f"final::{str(decision.get('answer', '')).strip().lower()}"
    tool = str(decision.get("tool", "")).strip()
    args = decision.get("args", {})
    try:
        args_key = json.dumps(args, sort_keys=True, ensure_ascii=False)
    except TypeError:
        args_key = str(args)
    return f"tool::{tool}::{args_key}"


def _is_dead_end_observation(observation: str) -> bool:
    lowered = observation.lower()
    return (
        observation.startswith("ERROR:")
        or "no documents matched" in lowered
    )


# ============================================================
# Arm 1: Direct Answering Baseline (No Tools)
# ============================================================

DIRECT_SYSTEM = """You are an Applied AI Research Auditor.
Answer the user's question directly without using any external tools.
Respond with exactly one JSON object:
{"type": "final", "answer": "<concise final answer>"}
"""


def direct_answer(
    llm: BaseLLMClient,
    question: str,
    max_new_tokens: int = 192,
) -> Dict[str, Any]:
    """Run Arm 1: direct LLM answering with no tools."""
    messages = [
        {"role": "system", "content": DIRECT_SYSTEM},
        {"role": "user", "content": question},
    ]
    res = llm.generate(messages, max_new_tokens=max_new_tokens, temperature=0.0)
    decision = parse_decision(res.text)
    answer = decision.get("answer", res.text) if decision and decision.get("type") == "final" else res.text

    return {
        "arm": "direct",
        "answer": str(answer).strip(),
        "steps": 1,
        "tool_calls": 0,
        "llm_calls": 1,
        "parse_errors": 0 if decision is not None else 1,
        "branches_evaluated": 0,
        "backtracks": 0,
        "input_tokens": res.input_tokens,
        "output_tokens": res.output_tokens,
        "total_tokens": res.total_tokens,
        "latency_s": res.latency_s,
        "trace": [
            {
                "step": 1,
                "model_output": res.text,
                "decision": decision,
                "tokens": res.total_tokens,
            }
        ],
    }


# ============================================================
# Arm 2: Flat Multi-Tool ReAct Agent (Week 3 Extension)
# ============================================================

def build_react_system_prompt(toolbox: ResearchArchiveToolbox) -> str:
    return (
        "You are an Applied AI Research Auditor investigating a local research archive.\n"
        "You must verify claims strictly from archive documents—never guess numbers or policies.\n"
        "Remember to check for errata, retractions, peer review notes, and cost models when relevant.\n\n"
        f"{toolbox.tool_schema_prompt()}\n"
        "On each turn, respond with EXACTLY ONE JSON object in one of these two formats:\n"
        '1. To call a tool:\n'
        '{"type": "tool_call", "thought": "<brief reason>", "tool": "<tool_name>", "args": {<tool_args>}}\n'
        '2. When you have verified all needed facts and are ready to answer:\n'
        '{"type": "final", "answer": "<exact concise answer>", "evidence": ["<doc_id_1>", "<doc_id_2>"]}\n\n'
        "Rules:\n"
        "- Do not invent tool observations.\n"
        "- Use the calculator tool for arithmetic rather than doing mental math.\n"
        "- Keep JSON strictly valid with double quotes."
    )


def react_agent(
    llm: BaseLLMClient,
    toolbox: ResearchArchiveToolbox,
    question: str,
    max_steps: int = 8,
    max_new_tokens: int = 320,
) -> Dict[str, Any]:
    """Run Arm 2: greedy multi-step, multi-tool ReAct loop."""
    messages = [
        {"role": "system", "content": build_react_system_prompt(toolbox)},
        {"role": "user", "content": question},
    ]

    trace: List[Dict[str, Any]] = []
    tool_calls = 0
    llm_calls = 0
    parse_errors = 0
    input_tokens = 0
    output_tokens = 0
    total_latency = 0.0

    for step in range(1, max_steps + 1):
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
        step_record: Dict[str, Any] = {
            "step": step,
            "model_output": res.text,
            "decision": decision,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "latency_s": res.latency_s,
        }
        trace.append(step_record)

        if decision is None:
            parse_errors += 1
            messages.append({"role": "assistant", "content": res.text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        'Invalid format. Respond with EXACTLY ONE JSON object with '
                        '"type": "tool_call" (including "tool" and "args") or '
                        '"type": "final" (including "answer").'
                    ),
                }
            )
            continue

        dtype = decision.get("type")
        if dtype == "final":
            return {
                "arm": "react",
                "answer": str(decision.get("answer", "")).strip(),
                "evidence": decision.get("evidence", []),
                "steps": step,
                "tool_calls": tool_calls,
                "llm_calls": llm_calls,
                "parse_errors": parse_errors,
                "branches_evaluated": 0,
                "backtracks": 0,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "latency_s": round(total_latency, 4),
                "trace": trace,
            }

        if dtype == "tool_call":
            tool_name = decision.get("tool", "")
            tool_args = decision.get("args", {})
            observation = toolbox.execute(tool_name, tool_args)
            tool_calls += 1
            step_record["tool"] = tool_name
            step_record["args"] = tool_args
            step_record["observation"] = observation

            messages.append({"role": "assistant", "content": res.text})
            messages.append({"role": "user", "content": f"Observation ({tool_name}):\n{observation}"})
            continue

        parse_errors += 1
        messages.append({"role": "assistant", "content": res.text})
        messages.append(
            {
                "role": "user",
                "content": 'Unknown "type". Use either "tool_call" or "final".',
            }
        )

    return {
        "arm": "react",
        "answer": "NO FINAL ANSWER",
        "evidence": [],
        "steps": max_steps,
        "tool_calls": tool_calls,
        "llm_calls": llm_calls,
        "parse_errors": parse_errors,
        "branches_evaluated": 0,
        "backtracks": 0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency_s": round(total_latency, 4),
        "trace": trace,
    }


# ============================================================
# Arm 3: Tree-of-Thoughts (ToT) Deliberate Planning Agent
# ============================================================

PLANNER_SYSTEM = """You are an Applied AI Research Audit Planner.
Given an audit question, decompose the task into a concise, ordered list of
CONCEPTUAL verification goals before inspecting the archive.
Think carefully about hidden dependencies: errata logs, retractions, peer review
notes, policy thresholds, and cost models.

Important rules:
- Write plain-English goals, NOT hardcoded tool calls.
- Do NOT invent exact document IDs, section headings, or arithmetic formulas before
  reading the archive (for example, do not guess section names like "EXP-02 Results").

Respond with EXACTLY ONE JSON object:
{
  "subquestions": ["<conceptual goal 1>", "<conceptual goal 2>", "<conceptual goal 3>"],
  "required_checks": ["<e.g. check errata/retractions>", "<e.g. verify thresholds and compute exact value>"]
}
"""

EVALUATOR_SYSTEM = """You are a strict Tree-of-Thoughts state evaluator (Yao et al., 2023).
You are given an audit question, a verification plan, the observations collected so far,
and a numbered list of candidate next actions.

Rate EACH candidate as:
- "sure" (score 3): directly advances an uncompleted plan item using concrete evidence, a valid tool, or a verified final answer once all required checks are done.
- "maybe" (score 2): plausible exploratory step, though less direct.
- "impossible" (score 1): invalid JSON, unknown tool name, repeats an already-seen action/dead end, or jumps to a final answer before checking errata/retractions/peer-review/policy/calculations.

Respond with EXACTLY ONE JSON object:
{
  "best_index": <0-based index of best candidate>,
  "scores": [
    {"index": 0, "verdict": "sure|maybe|impossible", "score": 3, "reason": "<short reason>"}
  ]
}
"""


def _format_plan_block(plan_obj: Optional[Dict[str, Any]], raw_plan: str) -> str:
    if not plan_obj:
        return f"Verification Plan:\n{raw_plan.strip()}"
    lines = ["Verification Plan:"]
    for idx, item in enumerate(plan_obj.get("subquestions", []), start=1):
        lines.append(f"  {idx}. {item}")
    checks = plan_obj.get("required_checks", [])
    if checks:
        lines.append("Required Checks: " + "; ".join(str(c) for c in checks))
    return "\n".join(lines)


def _score_label_to_int(entry: Dict[str, Any]) -> int:
    verdict = str(entry.get("verdict", "")).strip().lower()
    if verdict == "sure":
        return 3
    if verdict == "maybe":
        return 2
    if verdict == "impossible":
        return 1
    try:
        return int(entry.get("score", 2))
    except (TypeError, ValueError):
        return 2


def _is_valid_decision(decision: Optional[Dict[str, Any]], valid_tools: set[str]) -> bool:
    """Deterministically validate decision type and tool name before scoring/execution."""
    if not isinstance(decision, dict):
        return False
    dtype = decision.get("type")
    if dtype == "final":
        return bool(str(decision.get("answer", "")).strip())
    if dtype == "tool_call":
        tool_name = str(decision.get("tool", "")).strip()
        args = decision.get("args", {})
        return tool_name in valid_tools and isinstance(args, dict)
    return False


def tot_planner_agent(
    llm: BaseLLMClient,
    toolbox: ResearchArchiveToolbox,
    question: str,
    max_steps: int = 8,
    branch_factor: int = 2,
    branch_mode: str = "adaptive",
    propose_temperature: float = 0.4,
    max_new_tokens: int = 320,
) -> Dict[str, Any]:
    """
    Run Arm 3: Tree-of-Thoughts deliberate planning & search agent.

    Key mechanisms inspired by Yao et al. (2023):
    1. Explicit task decomposition into conceptual subquestions + required checks.
    2. Candidate action branching (`branch_factor` proposals) with schema validation & deduplication.
    3. State evaluation (`sure=3 / maybe=2 / impossible=1`) to select the best branch.
    4. Dead-end tracking and immediate fallback/backtracking to runner-up branches
       when a tool returns an error or empty match.

    `branch_mode`:
    - "adaptive" (default, T4/L4 friendly): branches on step 1, after any error/dead end,
      and before accepting a candidate "final" answer.
    - "every_step": branches and evaluates on every step (higher token multiplier).
    """
    if branch_mode not in {"adaptive", "every_step"}:
        raise ValueError("branch_mode must be 'adaptive' or 'every_step'")
    if branch_factor < 1:
        raise ValueError("branch_factor must be >= 1")

    valid_tools = set(toolbox.tool_names)
    valid_tools_str = ", ".join(toolbox.tool_names)

    llm_calls = 0
    tool_calls = 0
    parse_errors = 0
    branches_evaluated = 0
    backtracks = 0
    input_tokens = 0
    output_tokens = 0
    total_latency = 0.0

    def _call_llm(msgs: List[Dict[str, str]], tokens: int = max_new_tokens, temp: float = 0.0) -> GenerationResult:
        nonlocal llm_calls, input_tokens, output_tokens, total_latency
        res = llm.generate(msgs, max_new_tokens=tokens, temperature=temp)
        llm_calls += 1
        input_tokens += res.input_tokens
        output_tokens += res.output_tokens
        total_latency += res.latency_s
        return res

    # --------------------------------------------------------
    # Phase A: Task Decomposition (Conceptual Plan)
    # --------------------------------------------------------
    plan_messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user", "content": f"Question: {question}"},
    ]
    plan_res = _call_llm(plan_messages, tokens=220, temp=0.0)
    plan_obj = parse_json_object(plan_res.text)
    plan_text = _format_plan_block(plan_obj, plan_res.text)

    # --------------------------------------------------------
    # Phase B: Multi-Step Execution with Branching & Backtracking
    # --------------------------------------------------------
    system_prompt = (
        build_react_system_prompt(toolbox)
        + "\n\nExecution guidance:\n"
        + "- Treat the verification plan as a checklist of goals, not a rigid script.\n"
        + "- Once `list_documents` gives you exact document IDs, read the relevant documents directly instead of running redundant searches.\n"
        + "- Omit `section` in `read_document` unless you saw that exact section heading in `list_documents`.\n"
        + "- Never put `\"final\"` as a tool name; finalize ONLY with `{\"type\": \"final\", \"answer\": \"...\", \"evidence\": [...]}`."
    )
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question}\n\n{plan_text}"},
    ]

    trace: List[Dict[str, Any]] = [
        {
            "phase": "plan",
            "model_output": plan_res.text,
            "plan": plan_obj,
            "tokens": plan_res.total_tokens,
        }
    ]

    seen_tool_signatures: set[str] = set()
    dead_ends: List[str] = []
    last_step_failed = False

    def _evaluate_candidates(
        step: int,
        candidates: List[Tuple[str, Optional[Dict[str, Any]]]],
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Rank candidates via the ToT evaluator prompt, returning indices sorted best-first."""
        nonlocal branches_evaluated
        branches_evaluated += len(candidates)

        obs_summary = "\n".join(
            f"- Step {t['step']} ({t.get('tool', 'msg')}): {str(t.get('observation', ''))[:240]}"
            for t in trace
            if "observation" in t
        ) or "(no tool observations yet)"

        cand_lines = []
        for idx, (raw, dec) in enumerate(candidates):
            rendered = json.dumps(dec, ensure_ascii=False) if dec is not None else f"INVALID_JSON: {raw[:140]}"
            cand_lines.append(f"[{idx}] {rendered}")

        dead_end_note = (
            "\nAvoid repeating these previous dead ends:\n- " + "\n- ".join(dead_ends)
            if dead_ends
            else ""
        )

        eval_messages = [
            {"role": "system", "content": EVALUATOR_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"{plan_text}\n\n"
                    f"Valid tools: {valid_tools_str}\n\n"
                    f"Observations so far:\n{obs_summary}\n"
                    f"{dead_end_note}\n\n"
                    f"Candidate next actions for step {step}:\n" + "\n".join(cand_lines)
                ),
            },
        ]
        eval_res = _call_llm(eval_messages, tokens=220, temp=0.0)
        eval_obj = parse_json_object(eval_res.text) or {}

        score_map: Dict[int, int] = {}
        for idx, (_, dec) in enumerate(candidates):
            if not _is_valid_decision(dec, valid_tools):
                score_map[idx] = 0
            elif dec.get("type") == "tool_call" and _action_signature(dec) in seen_tool_signatures:
                score_map[idx] = 1
            else:
                score_map[idx] = 2

        for entry in eval_obj.get("scores", []):
            if isinstance(entry, dict) and "index" in entry:
                try:
                    c_idx = int(entry["index"])
                except (TypeError, ValueError):
                    continue
                if 0 <= c_idx < len(candidates):
                    parsed_score = _score_label_to_int(entry)
                    # Deterministic guards: invalid/unknown tools always score 0;
                    # already-executed identical tool calls cap at 1.
                    _, dec = candidates[c_idx]
                    if not _is_valid_decision(dec, valid_tools):
                        parsed_score = 0
                    elif dec.get("type") == "tool_call" and _action_signature(dec) in seen_tool_signatures:
                        parsed_score = min(parsed_score, 1)
                    score_map[c_idx] = parsed_score

        best_hint = eval_obj.get("best_index")
        ranked = sorted(
            range(len(candidates)),
            key=lambda i: (
                score_map.get(i, 0),
                1 if i == best_hint and score_map.get(i, 0) > 0 else 0,
                -i,
            ),
            reverse=True,
        )
        return ranked, {
            "raw_eval": eval_res.text,
            "parsed_eval": eval_obj,
            "score_map": score_map,
            "ranked_indices": ranked,
        }

    for step in range(1, max_steps + 1):
        should_branch = (
            branch_factor > 1
            and (
                branch_mode == "every_step"
                or step == 1
                or last_step_failed
            )
        )

        # Always generate primary greedy candidate first
        primary_res = _call_llm(messages, tokens=max_new_tokens, temp=0.0)
        primary_dec = parse_decision(primary_res.text)
        primary_valid = _is_valid_decision(primary_dec, valid_tools)

        # In adaptive mode, also verify before accepting a candidate "final" answer
        # so the agent catches any skipped errata, retraction, peer-review, or calculation check.
        is_final_check = (
            branch_factor > 1
            and branch_mode == "adaptive"
            and primary_valid
            and primary_dec is not None
            and primary_dec.get("type") == "final"
        )
        if is_final_check:
            should_branch = True

        candidates: List[Tuple[str, Optional[Dict[str, Any]]]] = [(primary_res.text, primary_dec)]
        seen_sigs = {_action_signature(primary_dec)} if primary_dec is not None else set()

        if should_branch:
            for b_idx in range(1, branch_factor):
                alt_messages = list(messages)
                if is_final_check:
                    alt_hint = (
                        "Before finalizing, verify whether any required check from the plan "
                        "(errata, retractions, peer-review notes, policy thresholds, cost model, "
                        "or exact calculator verification) was missed.\n"
                        f"- If something is still unverified, emit ONE tool_call using ONLY these valid tools: {valid_tools_str}.\n"
                        "- If every check is already verified, repeat the exact `{\"type\": \"final\", ...}` JSON object.\n"
                        "Never use \"final\" as a tool name."
                    )
                else:
                    avoid_list = list(seen_sigs) + dead_ends
                    alt_hint = (
                        "Propose an ALTERNATIVE valid next JSON action (different tool, query, or "
                        f"verification step). Valid tool names are ONLY: {valid_tools_str}. "
                        "Use `{\"type\": \"final\", ...}` ONLY when ready to conclude (never `\"tool\": \"final\"`). "
                        + (f"Avoid repeating: {avoid_list}" if avoid_list else "")
                    )
                alt_messages.append({"role": "user", "content": alt_hint})
                alt_res = _call_llm(alt_messages, tokens=max_new_tokens, temp=propose_temperature)
                alt_dec = parse_decision(alt_res.text)
                alt_valid = _is_valid_decision(alt_dec, valid_tools)
                # Drop invalid alternates when the primary candidate is already valid
                # so we don't waste an evaluator call on malformed/unknown tool JSON.
                if not alt_valid and primary_valid:
                    continue
                alt_sig = _action_signature(alt_dec) if alt_dec is not None else f"invalid::{b_idx}"
                if alt_sig not in seen_sigs:
                    seen_sigs.add(alt_sig)
                    candidates.append((alt_res.text, alt_dec))

        eval_info: Optional[Dict[str, Any]] = None
        if len(candidates) > 1:
            ranked_indices, eval_info = _evaluate_candidates(step, candidates)
        else:
            ranked_indices = [0]

        chosen_idx = ranked_indices[0]
        chosen_raw, decision = candidates[chosen_idx]

        step_record: Dict[str, Any] = {
            "step": step,
            "branched": len(candidates) > 1,
            "num_candidates": len(candidates),
            "chosen_candidate_index": chosen_idx,
            "evaluation": eval_info,
            "model_output": chosen_raw,
            "decision": decision,
        }
        trace.append(step_record)

        if decision is None:
            parse_errors += 1
            last_step_failed = True
            messages.append({"role": "assistant", "content": chosen_raw})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        'Invalid format. Return EXACTLY ONE JSON object with '
                        '"type": "tool_call" or "type": "final".'
                    ),
                }
            )
            continue

        dtype = decision.get("type")
        if dtype == "final":
            return {
                "arm": "tot_planner",
                "answer": str(decision.get("answer", "")).strip(),
                "evidence": decision.get("evidence", []),
                "plan": plan_obj,
                "steps": step,
                "tool_calls": tool_calls,
                "llm_calls": llm_calls,
                "parse_errors": parse_errors,
                "branches_evaluated": branches_evaluated,
                "backtracks": backtracks,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "latency_s": round(total_latency, 4),
                "trace": trace,
            }

        if dtype == "tool_call":
            sig = _action_signature(decision)
            tool_name = decision.get("tool", "")
            tool_args = decision.get("args", {})
            observation = toolbox.execute(tool_name, tool_args)
            tool_calls += 1
            seen_tool_signatures.add(sig)

            step_record["tool"] = tool_name
            step_record["args"] = tool_args
            step_record["observation"] = observation

            # Dead-end detection & immediate backtracking to runner-up candidate if available
            if _is_dead_end_observation(observation):
                dead_ends.append(f"{tool_name}({json.dumps(tool_args, sort_keys=True)}) -> {observation[:80]}")
                last_step_failed = True
                backtracks += 1
                step_record["dead_end"] = True

                # Try runner-up candidate immediately if it is a distinct valid tool_call
                fallback_executed = False
                for alt_idx in ranked_indices[1:]:
                    alt_raw, alt_dec = candidates[alt_idx]
                    if (
                        alt_dec is not None
                        and alt_dec.get("type") == "tool_call"
                        and _action_signature(alt_dec) not in seen_tool_signatures
                    ):
                        alt_tool = alt_dec.get("tool", "")
                        alt_args = alt_dec.get("args", {})
                        alt_obs = toolbox.execute(alt_tool, alt_args)
                        tool_calls += 1
                        seen_tool_signatures.add(_action_signature(alt_dec))

                        step_record["backtrack_fallback"] = {
                            "candidate_index": alt_idx,
                            "tool": alt_tool,
                            "args": alt_args,
                            "observation": alt_obs,
                        }
                        messages.append({"role": "assistant", "content": alt_raw})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Note: earlier attempt {tool_name} hit a dead end ({observation[:100]}). "
                                    f"Backtracked to {alt_tool}.\n"
                                    f"Observation ({alt_tool}):\n{alt_obs}"
                                ),
                            }
                        )
                        last_step_failed = _is_dead_end_observation(alt_obs)
                        fallback_executed = True
                        break

                if not fallback_executed:
                    messages.append({"role": "assistant", "content": chosen_raw})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Observation ({tool_name}):\n{observation}\n"
                                "That path was a dead end. Backtrack and try a different tool or query."
                            ),
                        }
                    )
                continue

            last_step_failed = False
            messages.append({"role": "assistant", "content": chosen_raw})
            messages.append({"role": "user", "content": f"Observation ({tool_name}):\n{observation}"})
            continue

        parse_errors += 1
        last_step_failed = True
        messages.append({"role": "assistant", "content": chosen_raw})
        messages.append(
            {
                "role": "user",
                "content": 'Unknown "type". Respond with "tool_call" or "final".',
            }
        )

    return {
        "arm": "tot_planner",
        "answer": "NO FINAL ANSWER",
        "evidence": [],
        "plan": plan_obj,
        "steps": max_steps,
        "tool_calls": tool_calls,
        "llm_calls": llm_calls,
        "parse_errors": parse_errors,
        "branches_evaluated": branches_evaluated,
        "backtracks": backtracks,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "latency_s": round(total_latency, 4),
        "trace": trace,
    }
