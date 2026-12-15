# Peer Review Notes: EXP-02 (Tree-of-Thoughts Multi-Tool Agent)

Document ID: `peer_review_notes_exp02`
Date: 2026-03-04
Reviewer: Applied AI Engineering Peer Panel

## Trace Audit Summary
Across the 30 evaluated runs of the ToT Planner (`branch_factor=3`), the panel identified the following failure and overhead patterns:
- **JSON / Schema Parse Retries:** 4 occurrences across 30 runs (all recovered on retry).
- **Step-Budget Exhaustion:** 2 runs hit `max_steps=8` without emitting a final answer because the agent repeatedly re-read the same document section.
- **Wrong Initial Query:** 3 runs used overly narrow search queries and had to backtrack after empty search observations.

## Cost and Policy Concerns
- Even before scorer corrections, the `4180` mean total tokens vs `1100` Flat ReAct baseline yields a **3.8x token multiplier**, which violates the `<= 3.0x` limit in `review_policy_v2`.
- **Recommendation:** Reduce `branch_factor` from `3` to `2` and trigger branching only on planning/recovery steps rather than every trivial tool call.
