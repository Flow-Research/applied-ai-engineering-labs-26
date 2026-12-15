# Q3 2026 Shadow Deployment & Committee Funding Memo

Document ID: `committee_funding_memo_2026`
Date: 2026-05-18
Author: Applied AI Engineering Review Committee
Distribution: Research Engineering Leads & Fellowship Cohort

## Background and Shadow Deployment Scope
Before granting production review-pipeline access for Q3 2026, the committee requires every candidate agent architecture to pass a 1,000-query shadow deployment gate in addition to the standing thresholds in `review_policy_v2`. This memo records the operational latency caps, shadow budget ceiling, and temporary research waivers approved for the Q3 2026 cycle. All figures apply strictly to verified, non-retracted runs and must incorporate active Q1/Q2 errata and peer-review audits.

## Q3 Shadow Deployment Gate Criteria
A candidate agent system is eligible for Q3 Shadow Production promotion ONLY if ALL THREE operational criteria hold:
1. **Staging Mean Latency Ceiling:** Latest staging batch mean latency must be **`<= 45.0s`** per run.
2. **Zero Parse Truncation Gate:** Latest staging batch `parse_truncation` failure rate must be **`0.0%`** (0 truncated runs).
3. **Shadow Budget Ceiling:** Total projected inference + infrastructure overhead for a 1,000-query shadow test must not exceed **`$25.00` USD** (i.e., `<= $0.0250` USD per query total, while still respecting the `review_policy_v2` cap of `<= $0.0150` USD per correct task).

## Special Research Waiver (`WAIVER-2026-MEM`)
Because memory-managed agents (`EXP-04` MemGPT Archival architecture) are still undergoing citation-grounding hardening, the committee approved **Temporary Waiver `WAIVER-2026-MEM`** with the following exact terms:
- **Scope:** Applies **exclusively** to `EXP-04` (MemGPT Archival arm) for Q3 shadow trials. Does NOT apply to `EXP-01`, `EXP-02`, or `EXP-03`.
- **Effect:** Raises the maximum allowable unmitigated critical failure rate from `review_policy_v2`'s standard **`5.0%`** by **`+2.0` percentage points**, to a temporary waived ceiling of **`7.0%`**.
- **Strict Enforcement Note:** If a memory-managed system's audited critical failure rate exceeds `7.0%`, it remains **INELIGIBLE (`FAIL`)** even with `WAIVER-2026-MEM` applied.

## Cost Accounting Reminder
When projecting Q3 staging costs for memory-enabled `v3.0-memgpt` systems, analysts must include BOTH:
- Token inference cost computed from `cost_model_2026`, AND
- The `$0.0008` USD per run archival indexing overhead reported in `verbose_trace_audit_q2`.
