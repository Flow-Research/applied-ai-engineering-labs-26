# Experiment Log EXP-03: Dense vs Hybrid + Rerank Retrieval

Document ID: `exp_2026_03_rag_hybrid`
Date: 2026-03-18
Benchmark: `EvidenceBench-50` (50 queries, held-out)

## Experimental Setup
We compared dense-only vector retrieval (Run 3A) against sparse+dense hybrid retrieval with a cross-encoder reranker (Run 3B).

## Reported Results
| Run | System | Recall@10 | Precision@5 | p95 Latency (ms) | Mean Total Tokens |
| --- | --- | --- | --- | --- | --- |
| Run 3A | Dense Baseline | 72.0% (36/50) | 54.0% | 180 | 900 |
| Run 3B | Hybrid + Cross-Encoder Rerank | 92.0% (46/50) | 76.0% | 410 | 1050 |

## Initial Notes
- Run 3B showed a large apparent jump in Recall@10 (+20.0 pp) at a modest token increase.
- Data hygiene audit was scheduled for Q2 2026; check `errata_2026_q2` for final validity status.
