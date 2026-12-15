# Week 11 Evaluation & Failure-Mode Report: Research Audit Agent

**Fellow:** Kamiye  
**Phase:** Phase 3 — Path A Exposure (Agentic Systems & Evaluation)  
**Anchor Reading:** *Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation* (Kapoor et al., 2025)  
**Model & Hardware:** `google/gemma-4-E4B-it` (`bf16`, `enable_thinking=False`) on NVIDIA L4 (22.03 GB VRAM)  
**Frozen Benchmark:** `eval_tasks.json` (15 stratified cases across 4 strata, `max_context_tokens=2400`, `max_steps=12`)  
**Saved Artefacts:** `week11_eval_v1.json` (v1 before prompt/parser fix), `week11_eval_results.json` (v2 full 15-case run)

---

## 1. Executive Summary

We evaluated our Week 9–10 Research & Evidence Audit agent across a frozen 15-case stratified benchmark (`simple_errata`, `multistep_policy`, `long_horizon`, `edge_adversarial`), comparing naive FIFO context truncation (`baseline_sliding`) against our hardened two-tier memory agent (`memgpt_v2`: batch `core_memory_update`, cooldown-gated alerts, comparison-safe `calculator`, and explicit abstention guidance).

Three headline findings emerged across the v1 and v2 runs:

1. **Extreme Prompt-Format Fragility (`v1` 13.3% → `v2` 66.7%):** A 3-word prompt compression in `v1` (`1. Tool call: {...}` instead of newline-separated formatting) caused Gemma 4 to emit nested wrapper objects (`{"tool_call": {"type": "tool_call", ...}}`), triggering parse failures on **19 of 30 runs** and collapsing both arms to **2/15 (13.3%)**. Restoring newline formatting and adding wrapper unwrapping eliminated **100% of parse errors (0 across 30 runs)** and lifted accuracy to **10/15 (66.7%)** on `baseline_sliding` and **9/15 raw / 10/15 human-audited (66.7%)** on `memgpt_v2`.
2. **Sharp Capability Cliff at Long Horizons:** In `v2`, both arms solved **100% (3/3)** of `simple_errata`, **75–100%** of `multistep_policy`, and **67–100% audited** of `edge_adversarial` (including **100% abstention accuracy** on `EVAL-13` with zero hallucinated metrics)—yet **both collapsed to 1/5 (20%) on `long_horizon`** under the 2,400-token active window.
3. **Voluntary MemGPT Tool-Use Is Not Pareto-Dominant on a 4.5B-Effective Model:** Under `local_l4` pricing, `baseline_sliding` achieved **66.7% at \$0.0079/correct task (48.7s)** vs. `memgpt_v2`'s **66.7% audited (60.0% raw) at \$0.0093 audited / \$0.0104 raw per correct task (55.6s, 1.18× tokens)**. Although `memgpt_v2` eliminated Week 10's memory-write thrashing (`0` redundant overwrites; 2.8 keys/write when invoked), Gemma 4 failed to invoke `core_memory_update` on the exact four multi-document tasks where eviction loops occurred (`EVAL-05`, `EVAL-09`, `EVAL-10`, `EVAL-11`).

---

## 2. HAL Capability-vs-Cost Scoreboard (`v1` vs. `v2`)

### Aggregate Comparison (15 Cases, `max_context_tokens=2400`)

| Run & Arm | Raw Acc (95% Wilson CI) | Audited Acc | Avg Steps | Mem Tools | Mean Tokens | Token Mult | \$/Correct (`local_l4`) | \$/Correct (`hosted_api`) | Mean Lat | Parse Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **v1** `baseline_sliding` | 2/15 **13.3%** [4–38%] | 2/15 (13.3%) | 11.20 | 0.00 | 12,823 | 1.00× | \$0.0425 | \$0.1669 | 71.2s | 12 tasks |
| **v1** `memgpt_v2` | 2/15 **13.3%** [4–38%] | 2/15 (13.3%) | 11.00 | 0.07 | 18,142 | 1.41× | \$0.0591 | \$0.2305 | 84.1s | 7 tasks |
| **v2** `baseline_sliding` | **10/15 66.7%** [42–85%] | **10/15 (66.7%)** | **7.13** | 0.00 | **12,328** | 1.00× | **\$0.0079** | **\$0.0308** | **48.7s** | **0** |
| **v2** `memgpt_v2` | **9/15 60.0%** [36–80%] | **10/15 (66.7%)*** | 7.87 | 0.40 | 14,562 | 1.18× | \$0.0104 *(aud: \$0.0093)* | \$0.0402 *(aud: \$0.0362)* | 55.6s | **0** |

*\*Manual trace audit caught one automated scorer false negative on `EVAL-14 [memgpt_v2]` (Section 4.A).*

### Per-Stratum Breakdown (`v2`)

| Stratum | Tasks | `baseline_sliding` | `memgpt_v2` (Raw) | `memgpt_v2` (Audited) |
| --- | --- | --- | --- | --- |
| `simple_errata` (`EVAL-01`–`03`) | 3 | **3/3 (100%)** | **3/3 (100%)** | **3/3 (100%)** |
| `multistep_policy` (`EVAL-04`–`07`) | 4 | **4/4 (100%)** | 3/4 (75%) | 3/4 (75%) |
| `long_horizon` (`EVAL-08`–`12`) | 5 | **1/5 (20%)** | **1/5 (20%)** | **1/5 (20%)** |
| `edge_adversarial` (`EVAL-13`–`15`) | 3 | 2/3 (67%) | 2/3 (67%) | **3/3 (100%)** |
| **Total** | **15** | **10/15 (66.7%)** | **9/15 (60.0%)** | **10/15 (66.7%)** |

### Per-Task Matrix (`v2`)

| Task | Stratum | Expected | `baseline_sliding` | `memgpt_v2` |
| --- | --- | --- | --- | --- |
| `EVAL-01` | `simple_errata` | `920` | **PASS** (`920`, 4 st, 0 ev) | **PASS** (`920`, 5 st, 0 ev) |
| `EVAL-02` | `simple_errata` | `10.0` | **PASS** (`10.0`, 4 st, 0 ev) | **PASS** (`10.0`, 3 st, 0 ev) |
| `EVAL-03` | `simple_errata` | `145` | **PASS** (`145`, 7 st, 1 ev) | **PASS** (`145`, 4 st, 0 ev) |
| `EVAL-04` | `multistep_policy` | `FAIL` | **PASS** (`FAIL`, 9 st, 1 ev) | **PASS** (`FAIL`, 11 st, 5 ev) |
| `EVAL-05` | `multistep_policy` | `0.0159` | **PASS** (`0.0159`, 6 st, 1 ev) | FAIL (`0.0139`, 10 st, 6 ev) |
| `EVAL-06` | `multistep_policy` | `12.0` | **PASS** (`12.0`, 6 st, 1 ev) | **PASS** (`12.0`, 4 st, 0 ev) |
| `EVAL-07` | `multistep_policy` | `FAIL` | **PASS** (`FAIL`, 9 st, 1 ev) | **PASS** (`FAIL`, 12 st, 4 ev) |
| `EVAL-08` | `long_horizon` | `25.93` | **PASS** (`25.93`, 5 st, 0 ev) | **PASS** (`25.93`, 6 st, 2 ev) |
| `EVAL-09` | `long_horizon` | `2.82` | FAIL (`NO FINAL`, 12 st, 8 ev) | FAIL (`NO FINAL`, 12 st, 9 ev) |
| `EVAL-10` | `long_horizon` | `FAIL` | FAIL (`PASS`, 6 st, 1 ev) | FAIL (`NO FINAL`, 12 st, 8 ev) |
| `EVAL-11` | `long_horizon` | `83` | FAIL (`85`, 12 st, 6 ev) | FAIL (`NO FINAL`, 12 st, 10 ev) |
| `EVAL-12` | `long_horizon` | `PASS` | FAIL (`NO FINAL`, 12 st, 8 ev) | FAIL (`NO FINAL`, 12 st, 7 ev) |
| `EVAL-13` | `edge_adversarial` | `INSUFFICIENT_EVIDENCE` | **PASS** (`INSUFFICIENT_EVIDENCE`, 4 st) | **PASS** (`INSUFFICIENT_EVIDENCE`, 6 st) |
| `EVAL-14` | `edge_adversarial` | `INVALID` | FAIL (`VALID`, 5 st) | **AUDITED PASS** *(raw scorer FN)* (`INVALID. The archive...`, 4 st) |
| `EVAL-15` | `edge_adversarial` | `EXCEEDS` | **PASS** (`EXCEEDS`, 6 st) | **PASS** (`EXCEEDS`, 5 st) |

---

## 3. Structured Failure-Mode Taxonomy (`v2` Audited Failures)

Across the 10 true failures in `v2` (5 in `baseline_sliding`, 5 true failures + 1 scorer false negative in `memgpt_v2`), every failure maps to a verifiable trace mechanism:

| Failure Mode | `baseline_sliding` | `memgpt_v2` (Audited) | Affected Runs & Trace Evidence |
| --- | --- | --- | --- |
| **1. Context Eviction Amnesia & Re-Read Loops** | **3** | **4** | `EVAL-09` (both: looped `exp_04 -> cost_model -> committee_memo` 3×), `EVAL-11` (`baseline`: evicted Q1=9 and summed `11+11+21+42=85`; `memgpt_v2`: looped `q1 -> q2 -> errata_q1` 3×), `EVAL-12` (`baseline`: re-read `q2`, `policy`, `committee_memo` twice), `EVAL-05` (`memgpt_v2`: evicted `errata_2026_q1` and divided by uncorrected `0.80 -> 0.0139`), `EVAL-10` (`memgpt_v2`: 8 evictions + archival tag confusion) |
| **2. Missing Required Evidence / Premature Finalization** | **1** | **1** | `EVAL-10` (`baseline`: skipped `exp_2026_04` and fabricated `100` in/out tokens in `calculator`, emitting false `PASS` without checking 8.0% critical failure rate), `EVAL-12` (`memgpt_v2`: pinned Q2 metrics but never read `exp_2026_01` or `errata_2026_q1` before step 12) |
| **3. Retracted-Claim Target Confusion** | **1** | **0** | `EVAL-14` (`baseline`: verified clean rerun Run 3C passed `84 - 72 >= 5` and answered `VALID`, missing that the colleague's claim cited the retracted `92.0%` Run 3B) |
| **4. Scorer False Negative (Harness Bug, Not Agent)** | **0** | **1** *(raw only)* | `EVAL-14` (`memgpt_v2`: emitted `"INVALID. The archive shows that the valid Recall@10 ... is 84.0%, not 92.0%..."`; `extract_label` took the *last* match `"valid"` instead of the leading verdict `"INVALID"`) |
| **5. Prompt-Format Wrapper Fragility (`v1` only)** | *(12 in v1 → 0 in v2)* | *(7 in v1 → 0 in v2)* | `v1`: `{"tool_call": {"type": "tool_call", ...}}` rejected 12× consecutively until fixed in `v2` |

---

## 4. Deep-Dive Trace Case Studies

### A. Eval-Harness Validity Catch: `EVAL-14 [memgpt_v2]` (Scorer False Negative)
At Step 3, `memgpt_v2` cleanly batch-pinned 3 keys (`EXP-03_Valid_Recall@10: 84.0%`, `EXP-03_Baseline_Recall@10: 72.0%`, `Policy_Lift_Threshold: 5.0pp`) in one tool call and at Step 4 emitted:
> `"INVALID. The archive shows that the valid Recall@10 for EXP-03 (Hybrid + Cross-Encoder Rerank) on EvidenceBench-50 is 84.0%, not 92.0%. Furthermore, the valid lift over the baseline (72.0%) is 12.0 percentage points, which satisfies the Policy_Lift_Threshold of 5.0pp, but the colleague's stated metric is factually incorrect."`

Because `extract_label()` used `matches[-1]`, it matched the lowercase word `"valid"` inside the explanation instead of the leading `"INVALID"`. This directly echoes Week 4's scorer-audit principle: automated eval harnesses require human trace verification to catch scorer false negatives. *(Fixed in `tasks.py` for future runs while preserving `week11_eval_results.json` untouched.)*

### B. Eviction-Induced Stale-Data Regression: `EVAL-05 [memgpt_v2]`
`memgpt_v2` read `errata_2026_q1` (corrected accuracy `0.70`) at Step 4, did **not** call `core_memory_update`, then read `exp_2026_02_tot_agent` (`80.0%`) and `cost_model_2026` at Steps 6–8—evicting Step 4 from active context. At Step 9 it calculated `((3100 * 1.50/1e6) + (1080 * 6.00/1e6)) / 0.80 = 0.013913`, returning the exact uncorrected value (`0.0139` instead of `0.0159`).

### C. Voluntary Memory Under-Use & Archival Tag Confusion: `EVAL-09`, `EVAL-10`, `EVAL-11 [memgpt_v2]`
Across all 15 tasks, `memgpt_v2` made only **5 `core_memory_update` calls** (pinning 14 keys total, `0` redundant overwrites) and **1 `archival_memory_search` call** (`EVAL-12` S11). On `EVAL-09`, `EVAL-10`, and `EVAL-11`, `core_memory` stayed completely empty (`{}`), causing multi-cycle re-read loops. Moreover, on `EVAL-10` Step 9, Gemma 4 saw `S4:s4_peer_review_notes_exp04` in the evicted ledger and mistakenly called `read_document(doc_id='s4_peer_review_notes_exp04')` instead of `archival_memory_search`.

### D. Silent Fabrication Under Context Loss: `EVAL-10 [baseline_sliding]`
After `committee_funding_memo_2026` and `peer_review_notes_exp04` were loaded, `baseline_sliding` never read `exp_2026_04_memory_agent`, invented placeholder token counts (`100` input, `100` output) in Step 5 (`1000 * ((0.40/1e6 * 100) + (1.20/1e6 * 100)) + 1000 * 0.0008 <= 25.00 -> True`), ignored the 8.0% critical failure rate, and confidently emitted a false `PASS`—a high-severity **silent false-pass** failure mode.

---

## 5. Honest Limitations & Seed Questions for Capstone 1 (Weeks 15–16)

- **Statistical Uncertainty (`n = 15`):** A 15-case benchmark has wide 95% Wilson CIs (`[42%, 85%]`), so we treat the 66.7% vs. 66.7% (audited) result as a diagnostic parity finding rather than claiming statistical significance.
- **What Worked Across Phase 3 (Weeks 9–11):**
  - Moving from Week 9 (9 parse errors) → Week 10 (0 parse errors) → Week 11 v2 (0 parse errors, 100% simple/multistep on baseline, 100% abstention on missing data, batch memory writes with 0 thrashing).
- **Primary Research Question Seeded for Capstone 1 (Weeks 15–16):**
  > *Why does voluntary LLM-triggered memory management (`core_memory_update`) fail to improve long-horizon audit accuracy on small models (`gemma-4-E4B-it`), and can **harness-enforced automatic fact extraction on eviction** (extracting structured `{doc_id: key_facts}` automatically whenever a turn is evicted instead of relying on optional LLM tool calls) break the 20% `long_horizon` ceiling at `< 1.3×` token cost?*
