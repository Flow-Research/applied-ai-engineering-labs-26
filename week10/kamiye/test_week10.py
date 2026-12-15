"""
Zero-GPU unit and end-to-end tests for Week 10 (`week10/kamiye`).

Run with:
    python3 -m unittest discover -s week10/kamiye -p "test_*.py" -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from week10.kamiye.agents import (
    memgpt_agent,
    parse_decision,
    sliding_window_agent,
)
from week10.kamiye.llm_client import MockLLMClient
from week10.kamiye.memory import MemGPTMemoryManager, SlidingWindowContextManager
from week10.kamiye.run_week10 import run_experiment, summarise_results
from week10.kamiye.tasks import WEEK10_TASKS, score_prediction
from week10.kamiye.tools import ResearchArchiveToolbox


class TestWeek10CorpusAndMemory(unittest.TestCase):
    def test_corpus_has_15_documents_including_verbose_logs(self) -> None:
        tb = ResearchArchiveToolbox()
        self.assertEqual(len(tb.documents), 15)
        for doc_id in (
            "verbose_trace_audit_q1",
            "verbose_trace_audit_q2",
            "committee_funding_memo_2026",
        ):
            self.assertIn(doc_id, tb.documents)

    def test_relaxed_json_parser_handles_literal_newlines(self) -> None:
        raw = '{\n  "type": "tool_call",\n  "thought": "Line 1\nLine 2 with raw newline",\n  "tool": "calculator",\n  "args": {"expression": "9 + 11"}\n}'
        dec = parse_decision(raw)
        self.assertIsNotNone(dec)
        self.assertEqual(dec["tool"], "calculator")

    def test_sliding_window_evicts_oldest_turns_under_cap(self) -> None:
        mgr = SlidingWindowContextManager(max_context_tokens=250)
        turns = [
            {"step": 1, "tool": "read_document", "args": {"doc_id": "doc1"}, "assistant": "call 1", "observation": "A " * 450},
            {"step": 2, "tool": "read_document", "args": {"doc_id": "doc2"}, "assistant": "call 2", "observation": "B " * 450},
            {"step": 3, "tool": "calculator", "args": {"expression": "1+1"}, "assistant": "call 3", "observation": "Observation: 2"},
        ]
        msgs, meta = mgr.build_messages("System prompt", "Audit question", turns)
        self.assertGreaterEqual(mgr.evicted_turns, 2)
        self.assertLessEqual(meta["active_tokens"], 250)
        joined = "\n".join(m["content"] for m in msgs)
        self.assertNotIn("A A A", joined)

    def test_memgpt_preserves_core_memory_and_archives_evicted_turns(self) -> None:
        mgr = MemGPTMemoryManager(max_context_tokens=450, pressure_ratio=0.5)
        self.assertTrue(mgr.core_set("q1_pass", "9 runs passed in Q1 staging").startswith("OK:"))

        turns = [
            {
                "step": 1,
                "tool": "read_document",
                "args": {"doc_id": "verbose_trace_audit_q1"},
                "assistant": "reading q1",
                "observation": "Q1 billed tokens = 48600. " + ("telemetry noise " * 180),
            },
            {
                "step": 2,
                "tool": "read_document",
                "args": {"doc_id": "verbose_trace_audit_q2"},
                "assistant": "reading q2",
                "observation": "Q2 billed tokens = 36000. Archival overhead $0.0008.",
            },
        ]
        msgs, meta = mgr.build_messages("System prompt", "Question", turns)
        # Turn 1 must have been evicted into Archival Memory, while Core Working Memory survived!
        self.assertEqual(mgr.evicted_turns, 1)
        self.assertIn("q1_pass: 9 runs passed in Q1 staging", msgs[0]["content"])
        self.assertIn("evicted_s1_verbose_trace_audit_q1", msgs[0]["content"])

        # Agent can recall the evicted Q1 billed tokens via archival_memory_search!
        recalled = mgr.archival_search("Q1 billed tokens 48600")
        self.assertIn("48600", recalled)


class TestWeek10TasksAndAgents(unittest.TestCase):
    def test_scoring_all_6_tasks(self) -> None:
        expected_map = {
            "LONG-01": "25.93%",
            "LONG-02": "$2.82",
            "LONG-03": "FAIL",
            "LONG-04": "83",
            "LONG-05": "PASS",
            "LONG-06": "28.0",
        }
        for task in WEEK10_TASKS:
            self.assertTrue(score_prediction(expected_map[task["id"]], task)["correct"], task["id"])

    def test_memgpt_agent_end_to_end_with_eviction_and_recall(self) -> None:
        task = next(t for t in WEEK10_TASKS if t["id"] == "LONG-01")
        responses = [
            '{"type": "tool_call", "thought": "Read Q1 verbose trace log.", "tool": "read_document", "args": {"doc_id": "verbose_trace_audit_q1"}}',
            '{"type": "tool_call", "thought": "Pin Q1 total billed tokens in core memory.", "tool": "core_memory_set", "args": {"key": "q1_tokens", "value": "48600"}}',
            '{"type": "tool_call", "thought": "Read Q2 verbose trace log.", "tool": "read_document", "args": {"doc_id": "verbose_trace_audit_q2"}}',
            '{"type": "tool_call", "thought": "Compute percentage reduction with calculator.", "tool": "calculator", "args": {"expression": "((48600 - 36000) / 48600) * 100"}}',
            '{"type": "final", "answer": "25.93", "evidence": ["verbose_trace_audit_q1", "verbose_trace_audit_q2"]}',
        ]
        llm = MockLLMClient(responses=responses)
        out = memgpt_agent(llm, task["question"], max_context_tokens=1500, max_steps=8)
        self.assertTrue(score_prediction(out["answer"], task)["correct"])
        self.assertEqual(out["memory_tool_calls"], 1)
        self.assertGreaterEqual(out["evicted_turns"], 1)
        self.assertEqual(out["memory_stats"]["core_memory_final"]["q1_tokens"], "48600")

    def test_run_experiment_checkpointing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "week10_results.json"
            llm = MockLLMClient(handler=lambda msgs: '{"type": "final", "answer": "25.93"}')
            payload = run_experiment(
                llm=llm,
                tasks=WEEK10_TASKS[:2],
                arms=("sliding_window", "memgpt"),
                results_path=out_path,
                max_context_tokens=2000,
                max_steps=4,
                verbose=False,
            )
            self.assertTrue(out_path.exists())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["results"]), 2)
            summary = summarise_results(saved["results"])
            self.assertEqual(summary["sliding_window"]["correct"], 1)
            self.assertEqual(summary["memgpt"]["correct"], 1)


if __name__ == "__main__":
    unittest.main()
