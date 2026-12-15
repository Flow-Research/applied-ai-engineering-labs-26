"""
Week 11 Automated HAL-Style Evaluation Harness (Kapoor et al., 2025).

Evaluates configured agent arms across the frozen 15-case stratified benchmark
(`eval_tasks.json`), reporting:
- Overall accuracy with 95% Wilson binomial confidence intervals
- Per-stratum accuracy breakdown (simple_errata, multistep_policy, long_horizon, edge_adversarial)
- First-class cost accounting (tokens, latency, USD/task, USD/correct task on local_l4 & hosted_api_small)
- Automated failure-mode taxonomy counts per arm
- Per-task incremental JSON checkpointing (`week11_eval_results.json`)
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .agents import baseline_sliding_agent, memgpt_v2_agent, unbounded_react_agent
from .failure_analysis import classify_failure, summarise_failure_taxonomy
from .llm_client import (
    DEFAULT_MODEL_ID,
    BaseLLMClient,
    HFModelClient,
    MockLLMClient,
    detect_hardware_profile,
)
from .tasks import DEFAULT_TASKS_PATH, load_eval_tasks, score_prediction
from .tools import DEFAULT_CORPUS_DIR


DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent / "week11_eval_results.json"
DEFAULT_ARMS = ("baseline_sliding", "memgpt_v2")
ALL_ARMS = ("baseline_sliding", "memgpt_v2", "unbounded_react")

# Pricing rates (USD per 1M tokens) matching corpus/cost_model_2026.md
COST_TIERS: Dict[str, Tuple[float, float]] = {
    "local_l4": (0.40, 1.20),
    "hosted_api_small": (1.50, 6.00),
}


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute a 95% Wilson score binomial confidence interval in [0.0, 1.0]."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def compute_run_cost_usd(input_tokens: int, output_tokens: int, tier: str = "local_l4") -> float:
    in_rate, out_rate = COST_TIERS[tier]
    return (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0


def run_eval_harness(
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
    """Run all selected arms across the frozen eval suite with incremental JSON saving."""
    selected_tasks = list(tasks) if tasks is not None else load_eval_tasks(DEFAULT_TASKS_PATH)
    out_file = Path(results_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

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
        "failure_taxonomy": {},
    }

    for task in selected_tasks:
        if verbose:
            print(f"\n=== {task['id']} [{task['stratum']}] ===")

        entry: Dict[str, Any] = {
            "id": task["id"],
            "stratum": task["stratum"],
            "answer_type": task["answer_type"],
            "question": task["question"],
            "expected": task["expected"],
            "required_docs": task.get("required_docs", []),
            "arms": {},
        }

        for arm in arms:
            if arm == "baseline_sliding":
                out = baseline_sliding_agent(
                    llm,
                    task["question"],
                    corpus_dir=corpus_dir,
                    max_context_tokens=max_context_tokens,
                    max_steps=max_steps,
                    max_new_tokens=max_new_tokens,
                )
            elif arm == "memgpt_v2":
                out = memgpt_v2_agent(
                    llm,
                    task["question"],
                    corpus_dir=corpus_dir,
                    max_context_tokens=max_context_tokens,
                    max_steps=max_steps,
                    max_new_tokens=max_new_tokens,
                )
            elif arm == "unbounded_react":
                out = unbounded_react_agent(
                    llm,
                    task["question"],
                    corpus_dir=corpus_dir,
                    max_steps=max_steps,
                    max_new_tokens=max_new_tokens,
                )
            else:
                raise ValueError(f"Unknown arm '{arm}'. Valid arms: {ALL_ARMS}")

            score = score_prediction(out["answer"], task)
            out["correct"] = score["correct"]
            out["parsed_prediction"] = score["parsed_prediction"]
            out["cost_usd_local_l4"] = round(
                compute_run_cost_usd(out["input_tokens"], out["output_tokens"], "local_l4"), 6
            )
            out["cost_usd_hosted_api"] = round(
                compute_run_cost_usd(out["input_tokens"], out["output_tokens"], "hosted_api_small"), 6
            )
            out["failure_classification"] = (
                None if out["correct"] else classify_failure(task, out)
            )
            entry["arms"][arm] = out

            if verbose:
                status = "PASS" if out["correct"] else f"FAIL({out['failure_classification']['primary']})"
                print(
                    f"  [{arm:16s}] {status:34s} | ans={out['answer']!r} (exp={task['expected']!r}) "
                    f"| st={out['steps']} tok={out['total_tokens']} ev={out['evicted_turns']} "
                    f"lat={out['latency_s']:.1f}s"
                )

        payload["results"].append(entry)
        payload["summary"] = summarise_eval(payload["results"], arms=arms)
        payload["failure_taxonomy"] = summarise_failure_taxonomy(payload["results"], arms=arms)

        out_file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if verbose:
        print("\n=== Week 11 HAL Evaluation Summary ===")
        print_eval_summary(payload["summary"])
        print(f"\nSaved full traces & taxonomy to: {out_file}")

    return payload


def summarise_eval(
    results: Sequence[Dict[str, Any]],
    arms: Sequence[str] = DEFAULT_ARMS,
) -> Dict[str, Dict[str, Any]]:
    """Compute HAL-style capability, confidence intervals, per-stratum, and USD cost metrics."""
    summary: Dict[str, Dict[str, Any]] = {}
    if not results:
        return summary

    for arm in arms:
        paired = [(r, r["arms"][arm]) for r in results if arm in r.get("arms", {})]
        if not paired:
            continue
        k = len(paired)
        correct = sum(1 for _, out in paired if out.get("correct"))
        acc = correct / k
        ci_low, ci_high = wilson_ci(correct, k)

        # Per-stratum breakdown
        strata: Dict[str, Dict[str, Any]] = {}
        for r, out in paired:
            s = r["stratum"]
            strata.setdefault(s, {"tasks": 0, "correct": 0})
            strata[s]["tasks"] += 1
            if out.get("correct"):
                strata[s]["correct"] += 1
        for s_stats in strata.values():
            s_stats["accuracy"] = round(s_stats["correct"] / s_stats["tasks"], 4)

        mean_cost_l4 = sum(out["cost_usd_local_l4"] for _, out in paired) / k
        mean_cost_api = sum(out["cost_usd_hosted_api"] for _, out in paired) / k
        cost_per_correct_l4 = round(mean_cost_l4 / acc, 6) if acc > 0 else None
        cost_per_correct_api = round(mean_cost_api / acc, 6) if acc > 0 else None

        summary[arm] = {
            "tasks": k,
            "correct": correct,
            "accuracy": round(acc, 4),
            "wilson_95_ci": [ci_low, ci_high],
            "strata": strata,
            "avg_steps": round(sum(out["steps"] for _, out in paired) / k, 2),
            "avg_tool_calls": round(sum(out["tool_calls"] for _, out in paired) / k, 2),
            "avg_memory_tools": round(sum(out["memory_tool_calls"] for _, out in paired) / k, 2),
            "avg_evicted_turns": round(sum(out["evicted_turns"] for _, out in paired) / k, 2),
            "total_tool_errors": sum(out.get("tool_errors", 0) for _, out in paired),
            "total_parse_errors": sum(out.get("parse_errors", 0) for _, out in paired),
            "mean_total_tokens": round(sum(out["total_tokens"] for _, out in paired) / k, 1),
            "mean_latency_s": round(sum(out["latency_s"] for _, out in paired) / k, 2),
            "mean_cost_usd_local_l4": round(mean_cost_l4, 6),
            "cost_per_correct_usd_local_l4": cost_per_correct_l4,
            "mean_cost_usd_hosted_api": round(mean_cost_api, 6),
            "cost_per_correct_usd_hosted_api": cost_per_correct_api,
        }

    ref_arm = "baseline_sliding" if "baseline_sliding" in summary else next(iter(summary), None)
    if ref_arm and summary[ref_arm]["mean_total_tokens"] > 0:
        ref_tok = summary[ref_arm]["mean_total_tokens"]
        for stats in summary.values():
            stats["token_multiplier_vs_ref"] = round(stats["mean_total_tokens"] / ref_tok, 2)
            stats["ref_arm"] = ref_arm

    return summary


def print_eval_summary(summary: Dict[str, Dict[str, Any]]) -> None:
    header = (
        f"{'Arm':16s} | {'Acc (95% CI)':>24s} | {'Steps':>5s} | {'MemTl':>5s} | "
        f"{'Tokens':>7s} | {'Mult':>5s} | {'$/Corr(L4)':>10s} | {'$/Corr(API)':>11s} | {'Lat(s)':>6s}"
    )
    print(header)
    print("-" * len(header))
    for arm, s in summary.items():
        lo, hi = s["wilson_95_ci"]
        acc_str = f"{s['correct']}/{s['tasks']} {s['accuracy']*100:.1f}% [{lo*100:.0f}-{hi*100:.0f}%]"
        mult = f"{s.get('token_multiplier_vs_ref', 1.0):.2f}x"
        c_l4 = f"${s['cost_per_correct_usd_local_l4']:.4f}" if s["cost_per_correct_usd_local_l4"] is not None else "N/A"
        c_api = f"${s['cost_per_correct_usd_hosted_api']:.4f}" if s["cost_per_correct_usd_hosted_api"] is not None else "N/A"
        print(
            f"{arm:16s} | {acc_str:>24s} | {s['avg_steps']:>5.2f} | "
            f"{s['avg_memory_tools']:>5.2f} | {s['mean_total_tokens']:>7.1f} | "
            f"{mult:>5s} | {c_l4:>10s} | {c_api:>11s} | {s['mean_latency_s']:>6.2f}"
        )


def results_to_dataframe(payload: Dict[str, Any]):
    import pandas as pd

    rows = []
    for item in payload.get("results", []):
        row: Dict[str, Any] = {
            "id": item["id"],
            "stratum": item["stratum"],
            "expected": item["expected"],
        }
        for arm, out in item.get("arms", {}).items():
            row[f"{arm}_ans"] = out["answer"]
            row[f"{arm}_ok"] = out["correct"]
            fc = out.get("failure_classification")
            row[f"{arm}_fail"] = fc["primary"] if fc else ""
            row[f"{arm}_tok"] = out["total_tokens"]
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run Week 11 15-case HAL evaluation harness.")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--quantize", choices=("auto", "4bit", "none"), default="auto")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(DEFAULT_ARMS))
    parser.add_argument("--max-context-tokens", type=int, default=2400)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--tasks", nargs="*", help="Optional subset of task IDs.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=str(DEFAULT_RESULTS_PATH))
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args(argv)

    selected = load_eval_tasks(DEFAULT_TASKS_PATH)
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

    run_eval_harness(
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
