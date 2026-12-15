# Peer Review Notes: EXP-04 (Memory-Managed Agent)

Document ID: `peer_review_notes_exp04`
Date: 2026-04-29
Reviewer: Evaluation & Verification Peer Panel

## Failure Audit of MemGPT Archival Arm (6 Failed Runs out of 25)
All 6 failed runs in `exp_2026_04_memory_agent` were audited line-by-line from saved execution traces:
- **Critical Hallucinated Citations (2 / 25 = 8.0%):** In tasks LA-11 and LA-19, the agent failed to find a note in archival memory and fabricated a plausible-sounding errata figure not present in any document. Both are classified as **unmitigated critical failures**.
- **Memory Eviction / Retrieval Misses (3 / 25 = 12.0%):** The agent stored a note under a vague key and failed to retrieve it during synthesis, producing an incomplete answer (non-critical failure).
- **Arithmetic Rounding Error (1 / 25 = 4.0%):** The agent rounded an intermediate ratio to 1 decimal place before multiplying (non-critical failure).

## Latency and Policy Observations
- Memory write and compaction turns increased mean wall-clock latency from `9.50s` to `13.11s` (+38.0% latency overhead).
- Although accuracy lift (+28.0 pp) and token multiplier (1.4x) both satisfy `review_policy_v2`, the **8.0% critical failure rate** exceeds the policy ceiling of `5.0%`.
