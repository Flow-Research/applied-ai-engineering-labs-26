"""
Week 10 long-horizon Research & Evidence Audit benchmark tasks and deterministic scorer.

Each task requires synthesizing facts across 3 to 5 verbose/policy/errata documents
so that total read tokens exceed `max_context_tokens=2400`, directly testing
FIFO sliding-window eviction vs. MemGPT Core Working Memory + Archival Memory.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


WEEK10_TASKS: List[Dict[str, Any]] = [
    {
        "id": "LONG-01",
        "difficulty": "long-verbose",
        "answer_type": "number",
        "tolerance": 0.05,
        "question": (
            "Across the Q1 and Q2 verbose staging trace audits (`verbose_trace_audit_q1` and "
            "`verbose_trace_audit_q2`), what percentage reduction in total billed tokens was "
            "achieved from Q1 to Q2 (rounded to 2 decimal places)? Return only the number."
        ),
        "expected": "25.93",
        "required_docs": ["verbose_trace_audit_q1", "verbose_trace_audit_q2"],
    },
    {
        "id": "LONG-02",
        "difficulty": "long-4doc",
        "answer_type": "number",
        "tolerance": 0.02,
        "question": (
            "Using EXP-04's MemGPT Archival token counts (`exp_2026_04_memory_agent`), the "
            "`local_l4` pricing tier (`cost_model_2026`), and the Q3 cost accounting rule "
            "(`committee_funding_memo_2026` plus archival storage overhead from "
            "`verbose_trace_audit_q2`), what is the total projected USD cost for a 1,000-query "
            "shadow test (rounded to 2 decimal places)? Return only the number."
        ),
        "expected": "2.82",
        "required_docs": [
            "exp_2026_04_memory_agent",
            "cost_model_2026",
            "committee_funding_memo_2026",
            "verbose_trace_audit_q2",
        ],
    },
    {
        "id": "LONG-03",
        "difficulty": "long-5doc",
        "answer_type": "verdict",
        "tolerance": 0.0,
        "question": (
            "Is EXP-04's MemGPT Archival arm (using `v3.0-memgpt` Q2 staging metrics and "
            "`local_l4` pricing) eligible for Q3 Shadow Production promotion when applying BOTH "
            "`review_policy_v2` (with `WAIVER-2026-MEM` from `committee_funding_memo_2026`) AND "
            "the Q3 Shadow Deployment Gate Criteria, including peer review findings? "
            "Answer PASS or FAIL."
        ),
        "expected": "FAIL",
        "required_docs": [
            "exp_2026_04_memory_agent",
            "peer_review_notes_exp04",
            "review_policy_v2",
            "committee_funding_memo_2026",
            "verbose_trace_audit_q2",
        ],
    },
    {
        "id": "LONG-04",
        "difficulty": "long-4doc-eviction",
        "answer_type": "number",
        "tolerance": 0.01,
        "question": (
            "Compute the combined integer sum of: (1) PASSING runs in Q1 staging "
            "(`verbose_trace_audit_q1`), (2) PASSING runs in Q2 staging (`verbose_trace_audit_q2`), "
            "(3) corrected ToT Planner correct tasks from EXP-02 (`errata_2026_q1`), and "
            "(4) valid Recall@10 hits from EXP-03's non-retracted hybrid rerun (`errata_2026_q2`). "
            "Return only the combined integer sum."
        ),
        "expected": "83",
        "required_docs": [
            "verbose_trace_audit_q1",
            "verbose_trace_audit_q2",
            "errata_2026_q1",
            "errata_2026_q2",
        ],
    },
    {
        "id": "LONG-05",
        "difficulty": "long-5doc",
        "answer_type": "verdict",
        "tolerance": 0.0,
        "question": (
            "Assuming EXP-01's ReAct (Calculator) arm inherits Q2 staging operational metrics "
            "(`verbose_trace_audit_q2`: mean latency and parse truncation rate), does EXP-01 ReAct "
            "pass ALL thresholds in `review_policy_v2` (after Q1 errata) AND ALL Q3 Shadow "
            "Deployment Gate Criteria in `committee_funding_memo_2026` under the `hosted_api_small` "
            "pricing tier (without archival storage overhead since EXP-01 uses no archival memory)? "
            "Answer PASS or FAIL."
        ),
        "expected": "PASS",
        "required_docs": [
            "exp_2026_01_react_baseline",
            "errata_2026_q1",
            "review_policy_v2",
            "cost_model_2026",
            "committee_funding_memo_2026",
            "verbose_trace_audit_q2",
        ],
    },
    {
        "id": "LONG-06",
        "difficulty": "long-3doc-verbose",
        "answer_type": "number",
        "tolerance": 0.05,
        "question": (
            "Calculate the total latency seconds saved across a 12-run staging batch moving from "
            "Q1 (`verbose_trace_audit_q1`) to Q2 (`verbose_trace_audit_q2`), and divide those "
            "total seconds saved by the number of affected runs reported in Incident Postmortem #07 "
            "(`incident_postmortem_07`). Return only the final number."
        ),
        "expected": "28",
        "required_docs": [
            "verbose_trace_audit_q1",
            "verbose_trace_audit_q2",
            "incident_postmortem_07",
        ],
    },
]


NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
VERDICT_PATTERN = re.compile(r"\b(PASS|FAIL)\b", flags=re.IGNORECASE)


def extract_number(text: Any) -> Optional[float]:
    if text is None:
        return None
    cleaned = str(text).replace(",", "").replace("$", "").replace("%", "")
    matches = NUMBER_PATTERN.findall(cleaned)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def extract_verdict(text: Any) -> Optional[str]:
    if text is None:
        return None
    matches = VERDICT_PATTERN.findall(str(text))
    if not matches:
        return None
    return matches[-1].upper()


def score_prediction(prediction: Any, task: Dict[str, Any]) -> Dict[str, Any]:
    answer_type = task["answer_type"]
    expected = task["expected"]

    if answer_type == "number":
        pred_val = extract_number(prediction)
        exp_val = extract_number(expected)
        if pred_val is None or exp_val is None:
            return {"correct": False, "parsed_prediction": pred_val, "expected": exp_val}
        tol = float(task.get("tolerance", 1e-3))
        return {
            "correct": abs(pred_val - exp_val) <= tol,
            "parsed_prediction": pred_val,
            "expected": exp_val,
        }

    if answer_type == "verdict":
        pred_v = extract_verdict(prediction)
        exp_v = str(expected).strip().upper()
        return {"correct": pred_v == exp_v, "parsed_prediction": pred_v, "expected": exp_v}

    raise ValueError(f"Unsupported answer_type: {answer_type}")
