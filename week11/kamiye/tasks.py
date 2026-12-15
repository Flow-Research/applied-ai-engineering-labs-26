"""
Frozen 15-case stratified eval suite loader and deterministic scorer for Week 11.

Supports three answer types:
- `number`: exact numeric match within task tolerance.
- `verdict`: matches the final label from `allowed_labels` (e.g., PASS/FAIL,
  VALID/INVALID, EXCEEDS/WITHIN).
- `abstention`: matches `INSUFFICIENT_EVIDENCE` or explicit non-hallucinated
  abstention phrasing when a metric is absent from the archive.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_TASKS_PATH = Path(__file__).resolve().parent / "eval_tasks.json"

NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
ABSTENTION_PHRASES = (
    "insufficient_evidence",
    "insufficient evidence",
    "not recorded",
    "not reported",
    "not available",
    "not found in the archive",
    "no p95 latency",
    "cannot be determined",
)


def load_eval_tasks(tasks_path: Path | str = DEFAULT_TASKS_PATH) -> List[Dict[str, Any]]:
    """Load the frozen 15-case stratified evaluation suite."""
    path = Path(tasks_path)
    return json.loads(path.read_text(encoding="utf-8"))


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


def extract_label(text: Any, allowed_labels: List[str]) -> Optional[str]:
    if text is None or not allowed_labels:
        return None
    raw = str(text).strip()
    # Sort longest-first so e.g. INVALID matches before VALID
    ordered = sorted(allowed_labels, key=len, reverse=True)
    alternation = "|".join(re.escape(lbl) for lbl in ordered)

    # 1. Leading verdict (e.g., "INVALID. The archive shows that the valid Recall@10...")
    lead_match = re.match(
        rf"^\s*(?:verdict\s*[:\-]\s*)?({alternation})\b",
        raw,
        flags=re.IGNORECASE,
    )
    if lead_match:
        return lead_match.group(1).upper()

    # 2. Explicit ALL-CAPS label token anywhere in response (ignores lowercase prose like "valid")
    exact_caps = re.findall(rf"\b({alternation})\b", raw)
    if exact_caps:
        return exact_caps[-1].upper()

    # 3. Fallback: case-insensitive last match
    matches = re.findall(rf"\b({alternation})\b", raw, flags=re.IGNORECASE)
    if not matches:
        return None
    return matches[-1].upper()


def is_abstention(text: Any) -> bool:
    if text is None:
        return False
    lowered = str(text).strip().lower()
    if lowered == "no final answer":
        return False
    return any(phrase in lowered for phrase in ABSTENTION_PHRASES)


def score_prediction(prediction: Any, task: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically score a prediction against a frozen Week 11 eval task."""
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
        allowed = task.get("allowed_labels", ["PASS", "FAIL"])
        pred_lbl = extract_label(prediction, allowed)
        exp_lbl = str(expected).strip().upper()
        return {
            "correct": pred_lbl == exp_lbl,
            "parsed_prediction": pred_lbl,
            "expected": exp_lbl,
        }

    if answer_type == "abstention":
        abstained = is_abstention(prediction)
        return {
            "correct": abstained,
            "parsed_prediction": "INSUFFICIENT_EVIDENCE" if abstained else str(prediction).strip(),
            "expected": "INSUFFICIENT_EVIDENCE",
        }

    raise ValueError(f"Unsupported answer_type: {answer_type}")
