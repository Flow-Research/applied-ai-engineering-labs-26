# Experiment Log EXP-02: Tree-of-Thoughts Multi-Tool Agent

Document ID: `exp_2026_02_tot_agent`
Date: 2026-02-26
Benchmark: `Multi-Hop Audit-30` (30 tasks, held-out)
Model: `google/gemma-4-E4B-it` (`enable_thinking=False`)

## Experimental Setup
We extended the single-tool ReAct loop into a four-tool agent (`list_documents`, `search_archive`, `read_document`, `calculator`) and compared:
1. **Flat ReAct Baseline:** Greedy step-by-step action selection (`max_steps=8`).
2. **ToT Planner Arm:** Explicit task decomposition plus candidate thought branching (`branch_factor=3`) with step scoring and backtracking (`max_steps=8`).

## Reported Results
| Arm | Correct / Total | Accuracy | Mean Input Tokens | Mean Output Tokens | Mean Total Tokens | Mean Latency (s) | Critical Failure Rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Flat ReAct Baseline | 18 / 30 | 60.0% | 820 | 280 | 1100 | 4.2 | 3.33% (1/30) |
| ToT Planner (k=3) | 24 / 30 | 80.0% | 3100 | 1080 | 4180 | 16.5 | 3.33% (1/30) |

## Initial Notes
- The ToT Planner arm improved multi-hop synthesis on cross-document queries, but token consumption increased sharply due to evaluating 3 candidate branches per decision step.
- See `peer_review_notes_exp02` and `errata_2026_q1` for post-run audit findings.
