# Q2 2026 Errata and Retraction Notice

Document ID: `errata_2026_q2`
Date: 2026-05-08
Auditor: Retrieval & Evidence Working Group

## Retraction 1: EXP-03 Run 3B Invalidated
- **Affected Document:** `exp_2026_03_rag_hybrid`
- **Status:** **RETRACTED / INVALIDATED**
- **Reason:** Post-hoc data-hygiene audit found 4 development queries had leaked into the held-out `EvidenceBench-50` evaluation split used for Run 3B, inflating Recall@10 and Precision@5.
- **Policy Action:** Under `review_policy_v2`, Run 3B may not be cited as passing evidence.

## Clean Rerun: Run 3C (Valid Replacement for Run 3B)
- **System:** Hybrid + Cross-Encoder Rerank on deduplicated held-out `EvidenceBench-50` (50 clean queries).
- **Valid Results:**
  - Recall@10: **84.0%** (`42 / 50`)
  - Precision@5: **68.0%**
  - p95 Latency: **395 ms**
  - Mean Total Tokens: **1080**
- **Comparison vs Run 3A (Dense Baseline, 72.0% Recall@10, 900 tokens):**
  - Valid Recall@10 lift: `+12.0` percentage points.
  - Token multiplier: `1080 / 900 = 1.2x`.
