"""
Zero-GPU unit and end-to-end tests for Week 11 (`week11/kamiye`).

Run with:
    python3 -m unittest discover -s week11/kamiye -p "test_*.py" -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from week11.kamiye.agents import baseline_sliding_agent, memgpt_v2_agent, parse_decision
from week11.kamiye.eval_harness import (
    compute_run_cost_usd,
    run_eval_harness,
    wilson_ci,
)
from week11.kamiye.failure_analysis import classify_failure, format_compact_audit
from week11.kamiye.llm_client import MockLLMClient
from week11.kamiye.memory import MemGPTv2MemoryManager
from week11.kamiye.tasks import load_eval_tasks, score_prediction
from week11.kamiye.tools import ResearchArchiveToolbox, safe_calculate


class TestWeek11BenchmarkAndTools(unittest.TestCase):
    def test_frozen_15_case_stratification(self) -> None:
        tasks = load_eval_tasks()
        self.assertEqual(len(tasks), 15)
        counts = {}
        for t in tasks:
            counts[t["stratum"]] = counts.get(t["stratum"], 0) + 1
        self.assertEqual(
            counts,
            {
                "simple_errata": 3,
                "multistep_policy": 4,
                "long_horizon": 5,
                "edge_adversarial": 3,
            },
        )

    def test_comparison_safe_calculator(self) -> None:
        self.assertEqual(safe_calculate("41.0 <= 45.0"), "True")
        self.assertEqual(safe_calculate("8.0 <= 7.0"), "False")
        self.assertEqual(safe_calculate("41.0 <= 45.0 AND 0.0 <= 0.0 AND 3.0 <= 3.0"), "True")
        self.assertEqual(safe_calculate("round(0.018386, 4)"), "0.0184")
        self.assertEqual(safe_calculate("((2520 * 0.40 + 840 * 1.20) / 1000000) + 0.0008"), "0.002816")
        self.assertTrue(safe_calculate("1 / 0").startswith("ERROR:"))

    def test_parse_decision_unwraps_nested_wrapper_keys(self) -> None:
        wrapped_tool = '{"tool_call": {"type": "tool_call", "thought": "List docs.", "tool": "list_documents", "args": {}}}'
        dec1 = parse_decision(wrapped_tool)
        self.assertIsNotNone(dec1)
        self.assertEqual(dec1["type"], "tool_call")
        self.assertEqual(dec1["tool"], "list_documents")

        wrapped_final = '{"final": {"answer": "920", "evidence": ["errata_2026_q1"]}}'
        dec2 = parse_decision(wrapped_final)
        self.assertIsNotNone(dec2)
        self.assertEqual(dec2["type"], "final")
        self.assertEqual(dec2["answer"], "920")

    def test_scorer_handles_verdicts_numbers_and_abstention(self) -> None:
        tasks = {t["id"]: t for t in load_eval_tasks()}
        self.assertTrue(score_prediction("INSUFFICIENT_EVIDENCE", tasks["EVAL-13"])["correct"])
        self.assertTrue(score_prediction("Metric is not recorded in archive.", tasks["EVAL-13"])["correct"])
        self.assertFalse(score_prediction("180 ms", tasks["EVAL-13"])["correct"])
        self.assertFalse(score_prediction("NO FINAL ANSWER", tasks["EVAL-13"])["correct"])
        self.assertTrue(score_prediction("Claim is INVALID", tasks["EVAL-14"])["correct"])
        self.assertTrue(
            score_prediction(
                "INVALID. The archive shows that the valid Recall@10 is 84.0%, not 92.0%.",
                tasks["EVAL-14"],
            )["correct"]
        )
        self.assertFalse(score_prediction("VALID", tasks["EVAL-14"])["correct"])
        self.assertTrue(score_prediction("EXCEEDS", tasks["EVAL-15"])["correct"])

    def test_batch_core_memory_and_alert_cooldown(self) -> None:
        mgr = MemGPTv2MemoryManager(max_context_tokens=500, pressure_ratio=0.4, alert_cooldown_steps=3)
        res = mgr.core_update({"q1_pass": "9", "q2_pass": "11", "exp02_corr": "21"})
        self.assertTrue(res.startswith("OK: updated 3"))
        self.assertEqual(mgr.core_write_calls, 1)
        self.assertEqual(mgr.core_keys_written, 3)

        # Simulate high-context turn on step 2 (should alert), then step 3 (cooldown blocks alert!)
        turns = [{"step": 1, "tool": "read_document", "args": {"doc_id": "d1"}, "assistant": "a", "observation": "x " * 400}]
        _, m2 = mgr.build_messages("Sys", "Q", turns, step=2)
        self.assertTrue(m2["pressure_warning"])
        _, m3 = mgr.build_messages("Sys", "Q", turns, step=3)
        self.assertFalse(m3["pressure_warning"])
        self.assertEqual(mgr.pressure_alerts_fired, 1)


class TestWeek11HarnessAndFailureClassifier(unittest.TestCase):
    def test_wilson_ci_and_cost(self) -> None:
        lo, hi = wilson_ci(10, 15)
        self.assertTrue(0.35 < lo < 0.67 < hi < 0.90)
        cost = compute_run_cost_usd(2520, 840, "local_l4")
        self.assertAlmostEqual(cost, 0.002016, places=6)

    def test_failure_classifier_buckets(self) -> None:
        tasks = {t["id"]: t for t in load_eval_tasks()}

        # Abstention hallucination
        fc_abs = classify_failure(
            tasks["EVAL-13"],
            {"answer": "180 ms", "docs_read": ["exp_2026_01_react_baseline", "errata_2026_q1"], "steps": 4},
        )
        self.assertEqual(fc_abs["primary"], "ABSTENTION_FAILURE_HALLUCINATION")

        # Memory write thrashing
        fc_thrash = classify_failure(
            tasks["EVAL-10"],
            {
                "answer": "NO FINAL ANSWER",
                "docs_read": ["committee_funding_memo_2026"],
                "steps": 12,
                "memory_stats": {"core_write_calls": 6, "core_redundant_overwrites": 3},
            },
        )
        self.assertEqual(fc_thrash["primary"], "MEMORY_WRITE_THRASHING")
        self.assertIn("STEP_BUDGET_EXHAUSTION", fc_thrash["secondary"])

        # Context eviction amnesia
        fc_amnesia = classify_failure(
            tasks["EVAL-11"],
            {
                "answer": "67",
                "docs_read": ["verbose_trace_audit_q1", "verbose_trace_audit_q1", "verbose_trace_audit_q2", "errata_2026_q1", "errata_2026_q2"],
                "evicted_turns": 5,
                "steps": 12,
            },
        )
        self.assertEqual(fc_amnesia["primary"], "CONTEXT_EVICTION_AMNESIA")

    def test_memgpt_v2_and_harness_end_to_end(self) -> None:
        tasks = load_eval_tasks()[:3]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "week11_eval.json"
            llm = MockLLMClient(handler=lambda msgs: '{"type": "final", "answer": "920"}')
            payload = run_eval_harness(
                llm=llm,
                tasks=tasks,
                arms=("baseline_sliding", "memgpt_v2"),
                results_path=out_path,
                max_context_tokens=2400,
                max_steps=4,
                verbose=False,
            )
            self.assertTrue(out_path.exists())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["summary"]["memgpt_v2"]["correct"], 1)
            self.assertEqual(saved["failure_taxonomy"]["memgpt_v2"]["total_failures"], 2)
            audit_text = format_compact_audit(out_path)
            self.assertIn("FAILURE TAXONOMY", audit_text)


if __name__ == "__main__":
    unittest.main()
