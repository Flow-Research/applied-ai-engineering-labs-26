"""
Automated Failure-Mode Taxonomy Classifier & Compact Trace Auditor for Week 11.

Assigns structured failure categories from saved traces so every failed run has
both an automated primary/secondary tag and a concise 1-line-per-step excerpt
ready for manual verification and the final Week 11 Failure-Mode Report.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence


FAILURE_CATEGORIES = (
    "ABSTENTION_FAILURE_HALLUCINATION",
    "MEMORY_WRITE_THRASHING",
    "CONTEXT_EVICTION_AMNESIA",
    "JSON_PARSE_FAILURE",
    "TOOL_SCHEMA_OR_ARG_ERROR",
    "MISSING_REQUIRED_DOCUMENT",
    "STEP_BUDGET_EXHAUSTION",
    "REASONING_OR_FORMULA_ERROR",
)


def classify_failure(task: Dict[str, Any], run: Dict[str, Any]) -> Dict[str, Any]:
    """
    Classify a failed agent run into primary and secondary failure modes using
    observable signals from the execution trace and memory stats.
    """
    tags: List[str] = []
    notes: List[str] = []

    answer = str(run.get("answer", "")).strip()
    required_docs = set(task.get("required_docs", []))
    docs_read = list(run.get("docs_read", []))
    docs_read_set = set(docs_read)
    mem_stats = run.get("memory_stats", {}) or {}

    # 1. Abstention / hallucination check on unanswerable tasks
    if task.get("answer_type") == "abstention" and answer != "NO FINAL ANSWER":
        tags.append("ABSTENTION_FAILURE_HALLUCINATION")
        notes.append(f"Emitted {answer!r} instead of abstaining with INSUFFICIENT_EVIDENCE.")

    # 2. Memory-write thrashing (excessive writes or redundant identical overwrites)
    core_writes = int(mem_stats.get("core_write_calls", 0))
    redundant_ow = int(mem_stats.get("core_redundant_overwrites", 0))
    if core_writes >= 4 or redundant_ow >= 2:
        tags.append("MEMORY_WRITE_THRASHING")
        notes.append(f"core_write_calls={core_writes}, redundant_overwrites={redundant_ow}.")

    # 3. Context eviction amnesia (evictions occurred + re-read an already-read doc or dropped evidence)
    evicted = int(run.get("evicted_turns", 0))
    duplicate_doc_reads = [d for d, cnt in Counter(docs_read).items() if cnt >= 2]
    if evicted > 0 and duplicate_doc_reads:
        tags.append("CONTEXT_EVICTION_AMNESIA")
        notes.append(f"evicted_turns={evicted} and re-read doc(s) {duplicate_doc_reads}.")

    # 4. JSON parse errors
    parse_err = int(run.get("parse_errors", 0))
    if parse_err > 0:
        tags.append("JSON_PARSE_FAILURE")
        notes.append(f"parse_errors={parse_err}.")

    # 5. Tool schema/arg errors (bad section name, unknown tool, invalid calc)
    tool_err = int(run.get("tool_errors", 0))
    if tool_err >= 2:
        tags.append("TOOL_SCHEMA_OR_ARG_ERROR")
        notes.append(f"tool_errors={tool_err}.")

    # 6. Missing required documents
    missing_docs = sorted(required_docs - docs_read_set)
    if missing_docs:
        tags.append("MISSING_REQUIRED_DOCUMENT")
        notes.append(f"Never read required doc(s): {missing_docs}.")

    # 7. Step budget exhaustion
    if answer == "NO FINAL ANSWER":
        tags.append("STEP_BUDGET_EXHAUSTION")
        notes.append(f"Hit max_steps={run.get('steps')} without emitting final JSON.")

    # 8. Reached final answer with all docs read, yet wrong value/verdict
    if not tags:
        tags.append("REASONING_OR_FORMULA_ERROR")
        notes.append(f"Reached final answer {answer!r} (expected {task.get('expected')!r}) despite reading required docs.")

    # Prioritize root-cause tags ahead of symptom (`STEP_BUDGET_EXHAUSTION`)
    priority = {cat: idx for idx, cat in enumerate(FAILURE_CATEGORIES)}
    ordered = sorted(dict.fromkeys(tags), key=lambda t: priority.get(t, 99))

    return {
        "primary": ordered[0],
        "secondary": ordered[1:],
        "notes": notes,
    }


def summarise_failure_taxonomy(
    results: Sequence[Dict[str, Any]],
    arms: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate primary failure-mode counts and task IDs per arm."""
    taxonomy: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        primary_counts: Counter[str] = Counter()
        by_category: Dict[str, List[str]] = {}
        total_failures = 0
        for item in results:
            out = item.get("arms", {}).get(arm)
            if not out or out.get("correct"):
                continue
            total_failures += 1
            fc = out.get("failure_classification") or classify_failure(item, out)
            prim = fc["primary"]
            primary_counts[prim] += 1
            by_category.setdefault(prim, []).append(item["id"])

        taxonomy[arm] = {
            "total_failures": total_failures,
            "primary_counts": dict(primary_counts.most_common()),
            "tasks_by_category": by_category,
        }
    return taxonomy


def format_compact_audit(results_path: Path | str) -> str:
    """Produce a token-efficient text summary of a saved `week11_eval_results.json` file."""
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    lines: List[str] = []
    meta = data.get("metadata", {})
    lines.append(
        f"Model={meta.get('model_id')} | Mode={meta.get('load_mode')} | "
        f"Cap={meta.get('max_context_tokens')} tok | Tasks={meta.get('num_tasks')}"
    )

    lines.append("\n--- PER-STRATUM ACCURACY ---")
    for arm, s in data.get("summary", {}).items():
        strata_str = ", ".join(
            f"{st}={v['correct']}/{v['tasks']}" for st, v in s.get("strata", {}).items()
        )
        lines.append(f"  {arm:16s}: {s['correct']}/{s['tasks']} ({s['accuracy']*100:.1f}%) | {strata_str}")

    lines.append("\n--- FAILURE TAXONOMY ---")
    for arm, tax in data.get("failure_taxonomy", {}).items():
        lines.append(f"  {arm:16s}: {tax['total_failures']} failures -> {tax['primary_counts']}")

    lines.append("\n--- FAILED RUN TRACES (COMPACT) ---")
    for item in data.get("results", []):
        for arm, out in item.get("arms", {}).items():
            if out.get("correct"):
                continue
            fc = out.get("failure_classification") or {}
            lines.append(
                f"\n{item['id']} [{arm}] primary={fc.get('primary')} sec={fc.get('secondary')} "
                f"| ans={out['answer']!r} exp={item['expected']!r} | ev={out['evicted_turns']} tok={out['total_tokens']}"
            )
            for tr in out.get("trace", []):
                dec = tr.get("decision") or {}
                tool = tr.get("tool") or dec.get("type")
                args = tr.get("args") if tr.get("tool") else dec.get("answer")
                obs = str(tr.get("observation", ""))[:75].replace("\n", " ")
                cm = tr.get("context_meta", {})
                lines.append(
                    f"  S{tr['step']:2d}(ctx={cm.get('active_tokens')},ev={cm.get('evicted_this_step',0)}): "
                    f"{tool}({args}) -> {obs}"
                )
    return "\n".join(lines)
