"""
Week 9 Experiment Runner (CLI + Colab importable).

Runs Direct Baseline, Flat Multi-Tool ReAct, and Tree-of-Thoughts Planner arms
on the Research / Evidence Audit benchmark with incremental JSON checkpointing
so Colab disconnects never lose completed tasks.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .agents import direct_answer, react_agent, tot_planner_agent
from .llm_client import (
    DEFAULT_MODEL_ID,
    BaseLLMClient,
    HFModelClient,
    MockLLMClient,
    detect_hardware_profile,
)
from .tasks import WEEK9_TASKS, score_prediction
from .tools import DEFAULT_CORPUS_DIR, ResearchArchiveToolbox


DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent / "week9_results.json"
ALL_ARMS = ("direct", "react", "tot_planner")


def run_experiment(
    llm: BaseLLMClient,
    tasks: Optional[Sequence[Dict[str, Any]]] = None,
    arms: Sequence[str] = ALL_ARMS,
    corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
    results_path: Path | str = DEFAULT_RESULTS_PATH,
    max_steps: int = 8,
    branch_factor: int = 2,
    branch_mode: str = "adaptive",
    propose_temperature: float = 0.4,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Execute selected experimental arms across the audit task set and save
    full results + traces incrementally after every task.
    """
    toolbox = ResearchArchiveToolbox(corpus_dir=corpus_dir)
    selected_tasks = list(tasks) if tasks is not None else list(WEEK9_TASKS)
    results_file = Path(results_path)
    results_file.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": getattr(llm, "model_id", "unknown"),
            "load_mode": getattr(llm, "load_mode", "mock"),
            "enable_thinking": getattr(llm, "enable_thinking", False),
            "hardware": getattr(llm, "hardware", detect_hardware_profile()),
            "arms": list(arms),
            "max_steps": max_steps,
            "branch_factor": branch_factor,
            "branch_mode": branch_mode,
            "propose_temperature": propose_temperature,
            "num_tasks": len(selected_tasks),
        },
        "results": [],
        "summary": {},
    }

    for task in selected_tasks:
        if verbose:
            print(f"\n=== Running {task['id']} ({task['difficulty']}) ===")

        task_entry: Dict[str, Any] = {
            "id": task["id"],
            "difficulty": task["difficulty"],
            "answer_type": task["answer_type"],
            "question": task["question"],
            "expected": task["expected"],
            "required_docs": task.get("required_docs", []),
            "arms": {},
        }

        for arm in arms:
            if arm == "direct":
                out = direct_answer(llm, task["question"])
            elif arm == "react":
                out = react_agent(llm, toolbox, task["question"], max_steps=max_steps)
            elif arm == "tot_planner":
                out = tot_planner_agent(
                    llm,
                    toolbox,
                    task["question"],
                    max_steps=max_steps,
                    branch_factor=branch_factor,
                    branch_mode=branch_mode,
                    propose_temperature=propose_temperature,
                )
            else:
                raise ValueError(f"Unknown arm '{arm}'. Choose from {ALL_ARMS}.")

            score = score_prediction(out["answer"], task)
            out["correct"] = score["correct"]
            out["parsed_prediction"] = score["parsed_prediction"]
            task_entry["arms"][arm] = out

            if verbose:
                status = "PASS" if score["correct"] else "FAIL"
                print(
                    f"  [{arm:11s}] {status} | pred={out['answer']!r} (exp={task['expected']!r}) "
                    f"| steps={out['steps']} tools={out['tool_calls']} "
                    f"tokens={out['total_tokens']} time={out['latency_s']:.2f}s"
                )

        payload["results"].append(task_entry)
        payload["summary"] = summarise_results(payload["results"], arms=arms)

        # Checkpoint after every task so Colab disconnects never lose progress
        results_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if verbose:
        print("\n=== Summary ===")
        print_summary_table(payload["summary"])
        print(f"\nSaved full traces to: {results_file}")

    return payload


def summarise_results(
    results: Sequence[Dict[str, Any]],
    arms: Sequence[str] = ALL_ARMS,
) -> Dict[str, Dict[str, Any]]:
    """Compute aggregate accuracy, step/tool/LLM counts, token cost, and multipliers."""
    summary: Dict[str, Dict[str, Any]] = {}
    n = len(results)
    if n == 0:
        return summary

    for arm in arms:
        runs = [r["arms"][arm] for r in results if arm in r.get("arms", {})]
        if not runs:
            continue
        k = len(runs)
        correct_count = sum(1 for r in runs if r.get("correct"))
        summary[arm] = {
            "tasks": k,
            "correct": correct_count,
            "accuracy": round(correct_count / k, 4),
            "avg_steps": round(sum(r["steps"] for r in runs) / k, 2),
            "avg_tool_calls": round(sum(r["tool_calls"] for r in runs) / k, 2),
            "avg_llm_calls": round(sum(r["llm_calls"] for r in runs) / k, 2),
            "mean_total_tokens": round(sum(r["total_tokens"] for r in runs) / k, 1),
            "mean_latency_s": round(sum(r["latency_s"] for r in runs) / k, 2),
            "total_parse_errors": sum(r.get("parse_errors", 0) for r in runs),
            "total_branches_evaluated": sum(r.get("branches_evaluated", 0) for r in runs),
            "total_backtracks": sum(r.get("backtracks", 0) for r in runs),
        }

    # Add token multiplier relative to Flat ReAct (or Direct if ReAct absent)
    ref_arm = "react" if "react" in summary else ("direct" if "direct" in summary else None)
    if ref_arm and summary[ref_arm]["mean_total_tokens"] > 0:
        ref_tokens = summary[ref_arm]["mean_total_tokens"]
        for arm_stats in summary.values():
            arm_stats["token_multiplier_vs_ref"] = round(
                arm_stats["mean_total_tokens"] / ref_tokens, 2
            )
            arm_stats["ref_arm"] = ref_arm

    return summary


def print_summary_table(summary: Dict[str, Dict[str, Any]]) -> None:
    """Print a compact ASCII summary table for terminal or Colab output."""
    header = (
        f"{'Arm':12s} | {'Acc':>11s} | {'Steps':>5s} | {'Tools':>5s} | "
        f"{'LLMs':>5s} | {'Tokens':>7s} | {'Mult':>5s} | {'Lat(s)':>6s} | {'Backtr':>6s}"
    )
    print(header)
    print("-" * len(header))
    for arm, s in summary.items():
        acc_str = f"{s['correct']}/{s['tasks']} ({s['accuracy']*100:.1f}%)"
        mult = f"{s.get('token_multiplier_vs_ref', 1.0):.2f}x"
        print(
            f"{arm:12s} | {acc_str:>11s} | {s['avg_steps']:>5.2f} | "
            f"{s['avg_tool_calls']:>5.2f} | {s['avg_llm_calls']:>5.2f} | "
            f"{s['mean_total_tokens']:>7.1f} | {mult:>5s} | "
            f"{s['mean_latency_s']:>6.2f} | {s['total_backtracks']:>6d}"
        )


def results_to_dataframe(payload: Dict[str, Any]):
    """Convert experiment payload into a pandas DataFrame (for Colab inspection)."""
    import pandas as pd

    rows = []
    for item in payload.get("results", []):
        row: Dict[str, Any] = {
            "id": item["id"],
            "difficulty": item["difficulty"],
            "expected": item["expected"],
        }
        for arm, out in item.get("arms", {}).items():
            row[f"{arm}_answer"] = out["answer"]
            row[f"{arm}_correct"] = out["correct"]
            row[f"{arm}_steps"] = out["steps"]
            row[f"{arm}_tokens"] = out["total_tokens"]
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Week 9 Research Audit agent benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="HuggingFace model ID.")
    parser.add_argument(
        "--quantize",
        choices=("auto", "4bit", "none"),
        default="auto",
        help="Quantization mode (auto selects 4-bit on T4/<20GB and BF16 on L4/20GB+).",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable Gemma 4 built-in thinking mode (off by default to avoid confounds).",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=ALL_ARMS,
        default=list(ALL_ARMS),
        help="Which experimental arms to run.",
    )
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--branch-factor", type=int, default=2)
    parser.add_argument(
        "--branch-mode",
        choices=("adaptive", "every_step"),
        default="adaptive",
    )
    parser.add_argument("--tasks", nargs="*", help="Optional list of task IDs (e.g., AUDIT-01 AUDIT-03).")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N tasks.")
    parser.add_argument("--output", default=str(DEFAULT_RESULTS_PATH), help="Output JSON path.")
    parser.add_argument("--mock", action="store_true", help="Run a quick dry-run with MockLLMClient.")
    args = parser.parse_args(argv)

    selected_tasks = list(WEEK9_TASKS)
    if args.tasks:
        wanted = set(args.tasks)
        selected_tasks = [t for t in selected_tasks if t["id"] in wanted]
    if args.limit is not None:
        selected_tasks = selected_tasks[: args.limit]

    if args.mock:
        llm: BaseLLMClient = MockLLMClient()
    else:
        llm = HFModelClient(
            model_id=args.model,
            quantize=args.quantize,
            enable_thinking=args.enable_thinking,
        )

    run_experiment(
        llm=llm,
        tasks=selected_tasks,
        arms=args.arms,
        results_path=args.output,
        max_steps=args.max_steps,
        branch_factor=args.branch_factor,
        branch_mode=args.branch_mode,
    )


if __name__ == "__main__":
    main()
