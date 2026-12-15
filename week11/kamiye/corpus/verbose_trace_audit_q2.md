# Q2 2026 Verbose Trace Audit Log (Staging Batch STG-13 to STG-24)

Document ID: `verbose_trace_audit_q2`
Date: 2026-05-14
Cluster: `colab-l4-pool-04` (NVIDIA L4 22.03 GB, `bf16`, `enable_thinking=False`)
Agent Version: `v3.0-memgpt` (`max_new_tokens=512`, `strict=False` JSON parser, `max_context_tokens=2500`)

## Cluster Telemetry Preamble
Following the Q1 trace postmortem, the team deployed three targeted mitigations for Q2 staging validation (`STG-13` through `STG-24`): relaxed control-character JSON parsing (`strict=False`), an expanded per-turn output budget (`max_new_tokens=512`) paired with a one-sentence thought constraint, and a MemGPT-style two-tier memory manager capping active context at 2,500 tokens. Across all 12 Q2 runs, peak GPU memory remained stable at 16.8 GB, KV-cache spikes were eliminated by observation compaction, and average GPU utilization stayed between 64% and 75%.

## Per-Run Execution Table (Q2 Batch)
| Run ID | Task Type | Steps | Total Tokens | Latency (s) | Status | Failure Tag | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `STG-13` | 2-hop errata | 4 | 2400 | 31.0 | PASS | none | Pinned EXP-01 tokens in core memory |
| `STG-14` | 3-hop lift | 4 | 2600 | 33.0 | PASS | none | Zero evictions triggered |
| `STG-15` | 3-hop registry | 5 | 2800 | 36.0 | PASS | none | Compact stub saved 700 tokens |
| `STG-16` | 4-hop policy | 7 | 3500 | 49.0 | PASS | none | Recovered Q1 failure cleanly |
| `STG-17` | 2-hop cost | 4 | 2500 | 32.0 | PASS | none | Clean completion |
| `STG-18` | 3-hop retraction | 5 | 2900 | 39.0 | PASS | none | Flagged Run 3B retraction via core memory |
| `STG-19` | 4-hop long audit | 9 | 4200 | 61.0 | FAIL | `memory_eviction_miss` | Stored note under ambiguous key `info1` |
| `STG-20` | 4-hop synthesis | 7 | 3400 | 46.0 | PASS | none | Used `archival_memory_search` on step 6 |
| `STG-21` | 4-hop policy+cost | 7 | 3600 | 50.0 | PASS | none | Recovered Q1 failure cleanly |
| `STG-22` | 2-hop lookup | 3 | 2100 | 27.0 | PASS | none | Fastest Q2 run |
| `STG-23` | 4-hop multi-doc | 7 | 3300 | 48.0 | PASS | none | Recovered Q1 failure cleanly |
| `STG-24` | 3-hop audit | 5 | 2700 | 40.0 | PASS | none | Clean final synthesis |

## Batch Aggregate Summary (Q2)
- **Total Runs Evaluated:** `12` (`11` PASS, `1` FAIL due to `memory_eviction_miss` on `STG-19`).
- **Parse Truncation Failures:** **`0` / 12 (`0.0%`)** — completely eliminated by `strict=False` + `max_new_tokens=512`.
- **Total Billed Tokens (All 12 Runs Combined):** `36,000` tokens (mean `3,000` tokens/run), saving **`12,600` tokens** compared to Q1 (`48,600` tokens).
- **Overall Mean Latency:** **`41.0s`** per run (`492.0s` total across 12 runs), saving `14.0s` per run compared to Q1 (`55.0s`).
- **Archival Storage Overhead:** External archival indexing introduced a flat infrastructure overhead of **`$0.0008` USD per run** on top of model token inference cost.
