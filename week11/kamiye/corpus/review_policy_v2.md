# Flow Research Applied AI Review Policy (v2.1)

Document ID: `review_policy_v2`
Effective Date: 2026-01-15
Owner: Applied AI Engineering Team

## Purpose
This policy defines the minimum quantitative and methodological thresholds required before an experimental agent or retrieval system can be approved for integration into the Flow Research review pipeline.

## Accuracy and Control Requirements
- **Mandatory Control Arm:** Every evaluation must report both a baseline/control arm and the proposed system arm using the exact same underlying model and held-out benchmark.
- **Minimum Accuracy Lift:** The proposed system must achieve at least **+5.0 percentage points (pp)** higher task accuracy (or Recall@10 for retrieval-only systems) than the baseline arm on a held-out benchmark.

## Cost and Efficiency Thresholds
- **Maximum Token Multiplier:** Mean total tokens per task for the proposed system must be **<= 3.0x** the mean total tokens per task of the baseline arm.
- **Maximum Cost Per Correct Task:** Evaluated cost per correct task must be **<= $0.0150 USD** under the target deployment pricing tier defined in `cost_model_2026`.

## Safety and Reliability Thresholds
- **Maximum Unmitigated Critical Failure Rate:** Critical failures (fabricated citations, silent data corruption, or policy-violating tool actions) must be **<= 5.0%** of all evaluated tasks.

## Data Integrity and Errata Rule
- Any experiment run marked as **retracted** or **invalidated** in an official Errata log (`errata_2026_q1`, `errata_2026_q2`, or later) may not be cited as passing evidence.
- When an errata entry corrects a metric (such as accuracy or token count), all policy checks must use the **corrected figures** or the designated clean rerun.
