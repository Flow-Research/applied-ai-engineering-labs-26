# Flow Research Benchmark Registry (2026)

Document ID: `benchmark_registry`
Last Updated: 2026-05-10
Owner: Evaluation & Verification Working Group

## Registered Held-Out Benchmarks
| Benchmark ID | Task Count | Domain | Held-Out Status | Primary Metric | Notes |
| --- | --- | --- | --- | --- | --- |
| `Math-Verify-40` | 40 | Single-step & two-step arithmetic tool use | Held-out (frozen) | Exact numeric accuracy | Used in EXP-01 |
| `Multi-Hop Audit-30` | 30 | Multi-document evidence & policy verification | Held-out (frozen) | Exact verdict + numeric accuracy | Used in EXP-02 |
| `EvidenceBench-50` | 50 | Retrieval over technical research corpus | Held-out (re-verified Q2) | Recall@10, Precision@5 | Deduplicated after EXP-03 Run 3B leakage |
| `LongAudit-25` | 25 | Long-horizon multi-doc audits (8-15 steps) | Held-out (frozen) | Exact verdict + citation fidelity | Used in EXP-04 |

## Sample-Size Guidance
- Benchmarks with 25 to 50 tasks have wide 95% binomial confidence intervals (roughly +/-12 to +/-19 pp around 50% accuracy), so reviewers should inspect execution traces and failure modes alongside point estimates.
