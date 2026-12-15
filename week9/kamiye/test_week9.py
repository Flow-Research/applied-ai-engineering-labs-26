"""
Zero-GPU unit and end-to-end smoke tests for Week 9 (`week9/kamiye`).

Run with:
    python3 -m unittest discover -s week9/kamiye -p "test_*.py" -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from week9.kamiye.agents import (
    direct_answer,
    parse_decision,
    react_agent,
    tot_planner_agent,
)
from week9.kamiye.llm_client import MockLLMClient, strip_gemma4_thinking
from week9.kamiye.run_week9 import run_experiment, summarise_results
from week9.kamiye.tasks import WEEK9_TASKS, score_prediction
from week9.kamiye.tools import ResearchArchiveToolbox, safe_calculate


class TestToolboxAndCorpus(unittest.TestCase):
    def setUp(self) -> None:
        self.toolbox = ResearchArchiveToolbox()

    def test_corpus_loads_all_12_documents(self) -> None:
        self.assertEqual(len(self.toolbox.documents), 12)
        for doc_id in (
            "review_policy_v2",
            "exp_2026_01_react_baseline",
            "exp_2026_02_tot_agent",
            "exp_2026_03_rag_hybrid",
            "exp_2026_04_memory_agent",
            "errata_2026_q1",
            "errata_2026_q2",
            "cost_model_2026",
            "peer_review_notes_exp02",
            "peer_review_notes_exp04",
            "incident_postmortem_07",
            "benchmark_registry",
        ):
            self.assertIn(doc_id, self.toolbox.documents)

    def test_safe_calculate(self) -> None:
        self.assertEqual(safe_calculate("780 + 140"), "920")
        self.assertEqual(safe_calculate("((3100 * 1.50 + 1080 * 6.00) / 1000000) / 0.70"), "0.0159")
        self.assertTrue(safe_calculate("10 / 0").startswith("ERROR:"))
        self.assertTrue(safe_calculate("__import__('os').system('ls')").startswith("ERROR:"))
        self.assertTrue(safe_calculate("2 ** 1000").startswith("ERROR:"))

    def test_search_and_read_document(self) -> None:
        search_out = self.toolbox.execute("search_archive", {"query": "EXP-02 scorer false positives"})
        self.assertIn("errata_2026_q1", search_out)

        doc_out = self.toolbox.execute("read_document", {"doc_id": "errata_2026_q1", "section": "Correction 2"})
        self.assertIn("70.0%", doc_out)

        missing_doc = self.toolbox.execute("read_document", {"doc_id": "nonexistent_doc"})
        self.assertTrue(missing_doc.startswith("ERROR:"))

        bad_tool = self.toolbox.execute("drop_table", {})
        self.assertTrue(bad_tool.startswith("ERROR:"))


class TestParsingAndScoring(unittest.TestCase):
    def test_strip_gemma4_thinking(self) -> None:
        raw = '<|channel>thought\nLet me check errata first.\n<channel|>{"type": "final", "answer": "920"}'
        cleaned, thought = strip_gemma4_thinking(raw)
        self.assertEqual(thought, "Let me check errata first.")
        self.assertEqual(cleaned, '{"type": "final", "answer": "920"}')

    def test_parse_decision_fenced_and_raw(self) -> None:
        fenced = 'Sure!\n```json\n{"type": "tool_call", "tool": "calculator", "args": {"expression": "2+2"}}\n```'
        dec = parse_decision(fenced)
        self.assertIsNotNone(dec)
        self.assertEqual(dec["tool"], "calculator")

    def test_task_scorer_numeric_and_verdict(self) -> None:
        t1 = next(t for t in WEEK9_TASKS if t["id"] == "AUDIT-04")
        self.assertTrue(score_prediction("$0.0159 USD", t1)["correct"])
        self.assertFalse(score_prediction("0.0139", t1)["correct"])

        t3 = next(t for t in WEEK9_TASKS if t["id"] == "AUDIT-03")
        self.assertTrue(score_prediction("Verdict: FAIL", t3)["correct"])
        self.assertFalse(score_prediction("PASS", t3)["correct"])


class TestAgentsEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.toolbox = ResearchArchiveToolbox()

    def test_direct_and_react_agent(self) -> None:
        task = WEEK9_TASKS[0]  # AUDIT-01 -> 920

        direct_llm = MockLLMClient(responses=['{"type": "final", "answer": "780"}'])
        d_out = direct_answer(direct_llm, task["question"])
        self.assertEqual(d_out["answer"], "780")
        self.assertFalse(score_prediction(d_out["answer"], task)["correct"])

        react_llm = MockLLMClient(
            responses=[
                '{"type": "tool_call", "tool": "read_document", "args": {"doc_id": "exp_2026_01_react_baseline"}}',
                '{"type": "tool_call", "tool": "read_document", "args": {"doc_id": "errata_2026_q1"}}',
                '{"type": "tool_call", "tool": "calculator", "args": {"expression": "780 + 140"}}',
                '{"type": "final", "answer": "920", "evidence": ["exp_2026_01_react_baseline", "errata_2026_q1"]}',
            ]
        )
        r_out = react_agent(react_llm, self.toolbox, task["question"], max_steps=6)
        self.assertEqual(r_out["answer"], "920")
        self.assertEqual(r_out["tool_calls"], 3)
        self.assertTrue(score_prediction(r_out["answer"], task)["correct"])

    def test_tot_planner_branching_and_backtracking(self) -> None:
        task = WEEK9_TASKS[0]  # AUDIT-01 -> 920
        responses = [
            # Phase A: Plan
            '{"subquestions": ["Read EXP-01", "Check Q1 errata", "Compute corrected total"], "required_checks": ["check errata", "use calculator"]}',
            # Step 1 (branches): candidate 0 hits a nonexistent doc (dead end!), candidate 1 reads errata_2026_q1
            '{"type": "tool_call", "tool": "read_document", "args": {"doc_id": "wrong_doc_id"}}',
            '{"type": "tool_call", "tool": "read_document", "args": {"doc_id": "errata_2026_q1"}}',
            # Evaluator picks candidate 0 first -> forces dead-end detection + immediate backtrack to candidate 1!
            '{"best_index": 0, "scores": [{"index": 0, "verdict": "sure", "score": 3}, {"index": 1, "verdict": "maybe", "score": 2}]}',
            # Step 2 (no error after fallback succeeded): calls calculator
            '{"type": "tool_call", "tool": "calculator", "args": {"expression": "780 + 140"}}',
            # Step 3: primary proposes final -> adaptive mode branches to double-check
            '{"type": "final", "answer": "920", "evidence": ["errata_2026_q1"]}',
            '{"type": "tool_call", "tool": "read_document", "args": {"doc_id": "exp_2026_01_react_baseline"}}',
            # Evaluator confirms final answer (index 0)
            '{"best_index": 0, "scores": [{"index": 0, "verdict": "sure", "score": 3}, {"index": 1, "verdict": "maybe", "score": 2}]}',
        ]
        tot_llm = MockLLMClient(responses=responses)
        t_out = tot_planner_agent(
            tot_llm,
            self.toolbox,
            task["question"],
            max_steps=6,
            branch_factor=2,
            branch_mode="adaptive",
        )
        self.assertEqual(t_out["answer"], "920")
        self.assertGreaterEqual(t_out["branches_evaluated"], 2)
        self.assertEqual(t_out["backtracks"], 1)
        self.assertTrue(score_prediction(t_out["answer"], task)["correct"])

    def test_tot_planner_rejects_fake_final_tool_and_deduplicates_final(self) -> None:
        task = WEEK9_TASKS[0]  # AUDIT-01 -> 920
        responses = [
            # Phase A: Plan
            '{"subquestions": ["Find EXP-01", "Check errata"], "required_checks": ["verify errata"]}',
            # Step 1: primary proposes valid final; alternate hallucinates fake tool "final" -> dropped!
            '{"type": "final", "answer": "920", "evidence": ["errata_2026_q1"]}',
            '{"type": "tool_call", "tool": "final", "args": {"answer": "920"}}',
            # No evaluator call should be consumed because the invalid alternate is discarded!
        ]
        tot_llm = MockLLMClient(responses=responses)
        t_out = tot_planner_agent(
            tot_llm,
            self.toolbox,
            task["question"],
            max_steps=4,
            branch_factor=2,
            branch_mode="adaptive",
        )
        self.assertEqual(t_out["answer"], "920")
        self.assertEqual(t_out["backtracks"], 0)
        self.assertEqual(t_out["branches_evaluated"], 0)
        self.assertEqual(t_out["llm_calls"], 3)  # plan + primary + discarded alt

    def test_tot_evaluator_overrides_llm_score_for_invalid_primary_tool(self) -> None:
        task = WEEK9_TASKS[0]
        responses = [
            # Phase A: Plan
            '{"subquestions": ["Find EXP-01"], "required_checks": ["verify errata"]}',
            # Step 1: primary hallucinates invalid tool "final"; alternate emits valid final
            '{"type": "tool_call", "tool": "final", "args": {"answer": "920"}}',
            '{"type": "final", "answer": "920", "evidence": ["errata_2026_q1"]}',
            # Even if evaluator mistakenly scores index 0 as "sure", deterministic guard forces index 0 -> 0
            '{"best_index": 0, "scores": [{"index": 0, "verdict": "sure", "score": 3}, {"index": 1, "verdict": "maybe", "score": 2}]}',
        ]
        tot_llm = MockLLMClient(responses=responses)
        t_out = tot_planner_agent(
            tot_llm,
            self.toolbox,
            task["question"],
            max_steps=4,
            branch_factor=2,
            branch_mode="adaptive",
        )
        self.assertEqual(t_out["answer"], "920")
        self.assertEqual(t_out["backtracks"], 0)
        self.assertEqual(t_out["trace"][1]["chosen_candidate_index"], 1)

    def test_run_experiment_checkpointing_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "results.json"
            llm = MockLLMClient(handler=lambda msgs: '{"type": "final", "answer": "920"}')
            payload = run_experiment(
                llm=llm,
                tasks=WEEK9_TASKS[:2],
                arms=("direct", "react", "tot_planner"),
                results_path=out_path,
                max_steps=3,
                branch_factor=2,
                verbose=False,
            )
            self.assertTrue(out_path.exists())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["results"]), 2)
            self.assertIn("react", saved["summary"])
            self.assertIn("tot_planner", saved["summary"])
            summary = summarise_results(saved["results"])
            self.assertEqual(summary["direct"]["correct"], 1)  # AUDIT-01 matches 920


if __name__ == "__main__":
    unittest.main()
