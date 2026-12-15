# Q1 2026 Verbose Trace Audit Log (Staging Batch STG-01 to STG-12)

Document ID: `verbose_trace_audit_q1`
Date: 2026-03-28
Cluster: `colab-l4-pool-02` (NVIDIA L4 22.03 GB, `bf16`, `enable_thinking=False`)
Agent Version: `v2.0-react-tot` (`max_new_tokens=320`, `strict=True` JSON parser)

## Cluster Telemetry Preamble
During Q1 staging validation, the Applied AI Engineering team executed a 12-run continuous trace audit (`STG-01` through `STG-12`) to profile memory growth, token accumulation, and JSON parsing stability across multi-hop research audits. Average GPU utilization hovered between 61% and 78%, peak VRAM allocation reached 17.4 GB under BF16 weights with KV-cache growth, and zero CUDA out-of-memory interrupts were recorded across the 12-run window. Standard telemetry checkpoints were flushed to disk after each run to guard against session preemption.

## Per-Run Execution Table (Q1 Batch)
| Run ID | Task Type | Steps | Total Tokens | Latency (s) | Status | Failure Tag | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `STG-01` | 2-hop errata | 4 | 3200 | 28.0 | PASS | none | Clean `list_documents` -> `read_document` chain |
| `STG-02` | 3-hop lift | 4 | 3400 | 31.0 | PASS | none | Used calculator accurately |
| `STG-03` | 3-hop registry | 5 | 3800 | 35.0 | PASS | none | Minor redundant search on step 2 |
| `STG-04` | 4-hop policy | 8 | 5900 | 114.0 | FAIL | `parse_truncation` | Hit 320-token cutoff mid-thought on step 6 |
| `STG-05` | 2-hop cost | 4 | 3100 | 29.0 | PASS | none | Clean completion |
| `STG-06` | 3-hop retraction | 5 | 4100 | 39.0 | PASS | none | Correctly flagged Run 3B retraction |
| `STG-07` | 3-hop peer review | 5 | 3900 | 36.0 | PASS | none | Retrieved critical failure notes |
| `STG-08` | 4-hop synthesis | 6 | 4300 | 42.0 | PASS | none | High context growth by step 5 |
| `STG-09` | 4-hop policy+cost | 8 | 6200 | 122.0 | FAIL | `parse_truncation` | Literal newline + cutoff on step 7 |
| `STG-10` | 2-hop lookup | 3 | 2700 | 26.0 | PASS | none | Fastest run in Q1 batch |
| `STG-11` | 4-hop multi-doc | 8 | 4900 | 118.0 | FAIL | `parse_truncation` | Exhausted step budget after 2 retries |
| `STG-12` | 3-hop audit | 5 | 3100 | 40.0 | PASS | none | Clean final synthesis |

## Batch Aggregate Summary (Q1)
- **Total Runs Evaluated:** `12` (`9` clean PASS, `3` FAIL due to `parse_truncation`, i.e., `25.0%` parse truncation rate).
- **Total Billed Tokens (All 12 Runs Combined):** `48,600` tokens (mean `4,050` tokens/run).
- **Latency Breakdown:** The `9` clean runs averaged `34.0s` (`306.0s` total); the `3` truncated runs averaged `118.0s` (`354.0s` total). Combined total latency was `660.0s`, yielding an overall Q1 mean latency of **`55.0s`** per run.
- **Key Bottleneck Noted:** Context histories grew monotonically as full documents stayed in the prompt across turns, accelerating decode latency after step 4 and increasing the risk of verbose thoughts colliding with `max_new_tokens=320`.
