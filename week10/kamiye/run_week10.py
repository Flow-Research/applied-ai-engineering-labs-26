"""
Week 10 Experiment Runner (CLI + Colab importable).

Compares Naive Sliding-Window FIFO truncation (`sliding_window`) against
MemGPT-style Core Working Memory + Archival Memory (`memgpt`) under the exact
same active context cap (`max_context_tokens=2400`), with per-task incremental
JSON checkpointing.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .agents import memgpt_agent, sliding_window_agent, unbounded_react_agent
from .llm_client import (
    DEFAULT_MODEL_ID,
    BaseLLMClient,
    HFModelClient,
    MockLLMClient,
    detect_hardware_profile,
)
from .tasks import WEEK10_TASKS, score_prediction
from .tools import DEFAULT_CORPUS_DIR


DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent / "week10_results.json"
DEFAULT_ARMS = ("sliding_window", "memgpt")
ALL_ARMS = ("sliding_window", "memgpt", "unbounded")


def run_experiment(
    llm: BaseLLMClient,
    tasks: Optional[Sequence[Dict[str, Any]]] = None,
    arms: Sequence[str] = DEFAULT_ARMS,
    corpus_dir: Path | str = DEFAULT_CORPUS_DIR,
    results_path: Path | str = DEFAULT_RESULTS_PATH,
    max_context_tokens: int = 2400,
    max_steps: int = 12,
    max_new_tokens: int = 512,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run Week 10 memory comparison arms with incremental per-task JSON saving."""
    selected_tasks = list(tasks) if tasks is not None else list(WEEK10_TASKS)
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
            "max_context_tokens": max_context_tokens,
            "max_steps": max_steps,
            "max_new_tokens": max_new_tokens,
            "num_tasks": len(selected_tasks),
        },
        "results": [],
        "summary": {},
    }

    for task in selected_tasks:
        if verbose:
            print(f"\n=== Running {task['id']} ({task['difficulty']}) ===")

        entry: Dict[str, Any] = {
            "id": task["id"],
            "difficulty": task["difficulty"],
            "answer_type": task["answer_type"],
            "question": task["question"],
            "expected": task["expected"],
            "required_docs": task.get("required_docs", []),
            "arms": {},
        }

        for arm in arms:
            if arm == "sliding_window":
                out = sliding_window_agent(
                    llm,
                    task["question"],
                    corpus_dir=corpus_dir,
                    max_context_tokens=max_context_tokens,
                    max_steps=max_steps,
                    max_new_tokens=max_new_tokens,
                )
            elif arm == "memgpt":
                out = memgpt_agent(
                    llm,
                    task["question"],
                    corpus_dir=corpus_dir,
                    max_context_tokens=max_context_tokens,
                    max_steps=max_steps,
                    max_new_tokens=max_new_tokens,
                )
            elif arm == "unbounded":
                out = unbounded_react_agent(
                    llm,
                    task["question"],
                    corpus_dir=corpus_dir,
                    max_steps=max_steps,
                    max_new_tokens=max_new_tokens,
                )
            else:
                raise ValueError(f"Unknown arm '{arm}'. Choose from {ALL_ARMS}.")

            sc = score_prediction(out["answer"], task)
            out["correct"] = sc["correct"]
            out["parsed_prediction"] = sc["parsed_prediction"]
            entry["arms"][arm] = out

            if verbose:
                status = "PASS" if sc["correct"] else "FAIL"
                print(
                    f"  [{arm:14s}] {status} | pred={out['answer']!r} (exp={task['expected']!r}) "
                    f"| st={out['steps']} tools={out['tool_calls']}(mem={out['memory_tool_calls']}) "
                    f"evict={out['evicted_turns']} peak_ctx={out['peak_context_tokens']} "
                    f"tok={out['total_tokens']} lat={out['latency_s']:.1f}s perr={out['parse_errors']}"
                )

        payload["results"].append(entry)
        payload["summary"] = summarise_results(payload["results"], arms=arms)

        results_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if verbose:
        print("\n=== Week 10 Summary ===")
        print_summary_table(payload["summary"])
        print(f"\nSaved full traces to: {results_file}")

    return payload


def summarise_results(
    results: Sequence[Dict[str, Any]],
    arms: Sequence[str] = DEFAULT_ARMS,
) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {}
    if not results:
        return summary

    for arm in arms:
        runs = [r["arms"][arm] for r in results if arm in r.get("arms", {})]
        if not runs:
            continue
        k = len(runs)
        correct = sum(1 for r in runs if r.get("correct"))
        summary[arm] = {
            "tasks": k,
            "correct": correct,
            "accuracy": round(correct / k, 4),
            "avg_steps": round(sum(r["steps"] for r in runs) / k, 2),
            "avg_tool_calls": round(sum(r["tool_calls"] for r in runs) / k, 2),
            "avg_memory_tools": round(sum(r["memory_tool_calls"] for r in runs) / k, 2),
            "avg_evicted_turns": round(sum(r["evicted_turns"] for r in runs) / k, 2),
            "max_peak_context_tokens": max(r["peak_context_tokens"] for r in runs),
            "mean_total_tokens": round(sum(r["total_tokens"] for r in runs) / k, 1),
            "mean_latency_s": round(sum(r["latency_s"] for r in runs) / k, 2),
            "total_parse_errors": sum(r.get("parse_errors", 0) for r in runs),
        }

    ref_arm = "sliding_window" if "sliding_window" in summary else next(iter(summary), None)
    if ref_arm and summary[ref_arm]["mean_total_tokens"] > 0:
        ref_tok = summary[ref_arm]["mean_total_tokens"]
        for stats in summary.values():
            stats["token_multiplier_vs_ref"] = round(stats["mean_total_tokens"] / ref_tok, 2)
            stats["ref_arm"] = ref_arm

    return summary


def print_summary_table(summary: Dict[str, Dict[str, Any]]) -> None:
    header = (
        f"{'Arm':14s} | {'Acc':>11s} | {'Steps':>5s} | {'Tools':>5s} | {'MemTl':>5s} | "
        f"{'Evict':>5s} | {'PeakCtx':>7s} | {'Tokens':>7s} | {'Mult':>5s} | {'Lat(s)':>6s} | {'PErr':>4s}"
    )
    print(header)
    print("-" * len(header))
    for arm, s in summary.items():
        acc_str = f"{s['correct']}/{s['tasks']} ({s['accuracy']*100:.1f}%)"
        mult = f"{s.get('token_multiplier_vs_ref', 1.0):.2f}x"
        print(
            f"{arm:14s} | {acc_str:>11s} | {s['avg_steps']:>5.2f} | "
            f"{s['avg_tool_calls']:>5.2f} | {s['avg_memory_tools']:>5.2f} | "
            f"{s['avg_evicted_turns']:>5.2f} | {s['max_peak_context_tokens']:>7d} | "
            f"{s['mean_total_tokens']:>7.1f} | {mult:>5s} | "
            f"{s['mean_latency_s']:>6.2f} | {s['total_parse_errors']:>4d}"
        )


def results_to_dataframe(payload: Dict[str, Any]):
    import pandas as pd

    rows = []
    for item in payload.get("results", []):
        row: Dict[str, Any] = {
            "id": item["id"],
            "difficulty": item["difficulty"],
            "expected": item["expected"],
        }
        for arm, out in item.get("arms", {}).items():
            row[f"{arm}_ans"] = out["answer"]
            row[f"{arm}_ok"] = out["correct"]
            row[f"{arm}_evict"] = out["evicted_turns"]
            row[f"{arm}_tok"] = out["total_tokens"]
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Week 10 MemGPT vs Sliding-Window benchmark.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--quantize", choices=("auto", "4bit", "none"), default="auto")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(DEFAULT_ARMS))
    parser.add_argument("--max-context-tokens", type=int, default=2400)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--tasks", nargs="*", help="Optional task IDs (e.g., LONG-01 LONG-04).")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=str(DEFAULT_RESULTS_PATH))
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)

    selected = list(WEEK10_TASKS)
    if args.tasks:
        wanted = set(args.tasks)
        selected = [t for t in selected if t["id"] in wanted]
    if args.limit is not None:
        selected = selected[: args.limit]

    llm: BaseLLMClient = (
        MockLLMClient()
        if args.mock
        else HFModelClient(
            model_id=args.model,
            quantize=args.quantize,
            enable_thinking=args.enable_thinking,
        )
    )

    run_experiment(
        llm=llm,
        tasks=selected,
        arms=args.arms,
        results_path=args.output,
        max_context_tokens=args.max_context_tokens,
        max_steps=args.max_steps,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
