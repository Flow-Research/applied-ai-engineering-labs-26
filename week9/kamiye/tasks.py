"""
Week 9 multi-step Research & Evidence Audit benchmark tasks and deterministic scorer.

Each task requires combining multiple documents (including errata, retractions,
peer-review findings, cost models, and policy thresholds) and exact calculation.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


WEEK9_TASKS: List[Dict[str, Any]] = [
    {
        "id": "AUDIT-01",
        "difficulty": "2-hop",
        "answer_type": "number",
        "tolerance": 0.01,
        "question": (
            "According to EXP-01 and any applicable errata, what is the corrected "
            "mean total token count per task for the ReAct (Calculator) arm? "
            "Return only the final number."
        ),
        "expected": "920",
        "required_docs": ["exp_2026_01_react_baseline", "errata_2026_q1"],
    },
    {
        "id": "AUDIT-02",
        "difficulty": "3-hop",
        "answer_type": "number",
        "tolerance": 0.05,
        "question": (
            "Using the corrected figures for EXP-02 after applying Q1 errata, what is "
            "the ToT Planner arm's accuracy lift over the Flat ReAct baseline in "
            "percentage points? Return only the number."
        ),
        "expected": "10.0",
        "required_docs": ["exp_2026_02_tot_agent", "errata_2026_q1"],
    },
    {
        "id": "AUDIT-03",
        "difficulty": "4-hop",
        "answer_type": "verdict",
        "tolerance": 0.0,
        "question": (
            "Does EXP-02's ToT Planner arm pass ALL quantitative thresholds in Flow Research "
            "Review Policy v2.1 (assuming the `local_l4` deployment tier and applying Q1 errata)? "
            "Answer PASS or FAIL."
        ),
        "expected": "FAIL",
        "required_docs": [
            "exp_2026_02_tot_agent",
            "errata_2026_q1",
            "review_policy_v2",
            "cost_model_2026",
        ],
    },
    {
        "id": "AUDIT-04",
        "difficulty": "4-hop",
        "answer_type": "number",
        "tolerance": 0.0002,
        "question": (
            "Using EXP-02's corrected ToT Planner accuracy from Q1 errata and the "
            "`hosted_api_small` pricing tier in the 2026 cost model, what is the ToT Planner "
            "arm's cost per correct task in USD (rounded to 4 decimal places)? "
            "Return only the number."
        ),
        "expected": "0.0159",
        "required_docs": ["exp_2026_02_tot_agent", "errata_2026_q1", "cost_model_2026"],
    },
    {
        "id": "AUDIT-05",
        "difficulty": "3-hop",
        "answer_type": "number",
        "tolerance": 0.05,
        "question": (
            "For EXP-03 on EvidenceBench-50, what is the valid Recall@10 lift (in percentage "
            "points) of Hybrid + Cross-Encoder Rerank over the Dense Baseline (Run 3A), "
            "respecting Flow Research Review Policy v2.1's data integrity rule? "
            "Return only the number."
        ),
        "expected": "12.0",
        "required_docs": ["exp_2026_03_rag_hybrid", "errata_2026_q2", "review_policy_v2"],
    },
    {
        "id": "AUDIT-06",
        "difficulty": "4-hop",
        "answer_type": "verdict",
        "tolerance": 0.0,
        "question": (
            "Does EXP-04's MemGPT Archival arm pass ALL quantitative thresholds in Flow Research "
            "Review Policy v2.1 (assuming the `local_l4` deployment tier and including peer "
            "review findings)? Answer PASS or FAIL."
        ),
        "expected": "FAIL",
        "required_docs": [
            "exp_2026_04_memory_agent",
            "peer_review_notes_exp04",
            "review_policy_v2",
            "cost_model_2026",
        ],
    },
    {
        "id": "AUDIT-07",
        "difficulty": "4-hop",
        "answer_type": "verdict",
        "tolerance": 0.0,
        "question": (
            "Does EXP-01's ReAct (Calculator) arm pass ALL quantitative thresholds in Flow Research "
            "Review Policy v2.1 under the `hosted_api_small` pricing tier after applying Q1 errata? "
            "Answer PASS or FAIL."
        ),
        "expected": "PASS",
        "required_docs": [
            "exp_2026_01_react_baseline",
            "errata_2026_q1",
            "review_policy_v2",
            "cost_model_2026",
        ],
    },
    {
        "id": "AUDIT-08",
        "difficulty": "3-hop",
        "answer_type": "number",
        "tolerance": 0.01,
        "question": (
            "According to the Flow Research Benchmark Registry, what is the combined total "
            "number of tasks/queries across all four registered held-out benchmarks? "
            "Return only the number."
        ),
        "expected": "145",
        "required_docs": ["benchmark_registry"],
    },
]


# ============================================================
# Deterministic Scoring
# ============================================================

NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
VERDICT_PATTERN = re.compile(r"\b(PASS|FAIL)\b", flags=re.IGNORECASE)


def extract_number(text: Any) -> Optional[float]:
    """Extract the last numeric value from a string (matching Week 3 convention)."""
    if text is None:
        return None
    cleaned = str(text).replace(",", "").replace("$", "")
    matches = NUMBER_PATTERN.findall(cleaned)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def extract_verdict(text: Any) -> Optional[str]:
    """Extract the final PASS/FAIL verdict token from a string."""
    if text is None:
        return None
    matches = VERDICT_PATTERN.findall(str(text))
    if not matches:
        return None
    return matches[-1].upper()


def score_prediction(prediction: Any, task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministically score a predicted answer against a task spec.

    Returns a dictionary containing `correct`, `parsed_prediction`, and `expected`.
    """
    answer_type = task["answer_type"]
    expected = task["expected"]

    if answer_type == "number":
        pred_val = extract_number(prediction)
        exp_val = extract_number(expected)
        if pred_val is None or exp_val is None:
            return {
                "correct": False,
                "parsed_prediction": pred_val,
                "expected": exp_val,
            }
        tol = float(task.get("tolerance", 1e-3))
        return {
            "correct": abs(pred_val - exp_val) <= tol,
            "parsed_prediction": pred_val,
            "expected": exp_val,
        }

    if answer_type == "verdict":
        pred_verdict = extract_verdict(prediction)
        exp_verdict = str(expected).strip().upper()
        return {
            "correct": pred_verdict == exp_verdict,
            "parsed_prediction": pred_verdict,
            "expected": exp_verdict,
        }

    raise ValueError(f"Unsupported answer_type: {answer_type}")
