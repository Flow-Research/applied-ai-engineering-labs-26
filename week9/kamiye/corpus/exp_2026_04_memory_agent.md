# Experiment Log EXP-04: Memory-Managed Agent on Long-Horizon Audits

Document ID: `exp_2026_04_memory_agent`
Date: 2026-04-22
Benchmark: `LongAudit-25` (25 long-horizon tasks, held-out)
Model: `google/gemma-4-E4B-it` (`enable_thinking=False`)

## Experimental Setup
To stress-test context management under a strict 4,096-token active window cap, we compared:
1. **Sliding-Window Baseline:** Drops oldest observation turns once active tokens exceed 4,096.
2. **MemGPT Archival Arm:** Maintains a pinned Core Working Memory block plus external `memory_write` and `memory_search` tools with automatic compaction.

## Reported Results
| Arm | Correct / Total | Accuracy | Mean Input Tokens | Mean Output Tokens | Mean Total Tokens | Mean Latency (s) | Critical Failure Rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sliding-Window Baseline | 12 / 25 | 48.0% | 1900 | 500 | 2400 | 9.50 | 4.0% (1/25) |
| MemGPT Archival Arm | 19 / 25 | 76.0% | 2520 | 840 | 3360 | 13.11 | Pending peer review |

## Initial Notes
- Archival memory prevented early-turn evidence loss on 8+ step tasks, improving accuracy from 48.0% to 76.0%.
- Final critical failure classification for the MemGPT Archival arm was delegated to peer review (`peer_review_notes_exp04`).
