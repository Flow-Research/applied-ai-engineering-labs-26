# Week 10 Analysis Memo: Context & Memory Management for Long-Horizon Audits

**Fellow:** Kamiye  
**Phase:** Phase 3 — Path A Exposure (Agentic Systems & Evaluation)  
**Anchor Reading:** *MemGPT: Towards LLMs as Operating Systems* (Packer et al., 2023)  
**Model & Hardware:** `google/gemma-4-E4B-it` (`bf16`, `enable_thinking=False`) on NVIDIA L4 (22.03 GB VRAM)  
**Saved Artefact:** `week10_results.json` (6 long-horizon tasks, 3,663 lines of saved execution traces)

---

## 1. Objective and Experimental Setup

Week 9 revealed two critical bottlenecks on 4-hop audits: formatting/truncation parse errors (9 total across 8 tasks) and unbounded context growth (up to 31,138 cumulative tokens on a single task). For Week 10, we:

1. **Eliminated the Week 9 formatting confounds upfront** (`json.JSONDecoder(strict=False)`, `max_new_tokens=512`, 1-sentence `"thought"` rule, `max_steps=12`) so the experiment isolates context and memory management cleanly.
2. **Expanded the Research / Evidence Audit corpus to 15 documents** by adding three verbose long-horizon logs (`verbose_trace_audit_q1`, `verbose_trace_audit_q2`, and `committee_funding_memo_2026`, ~620–740 tokens each) so that multi-document audits reliably exceed a strict active context ceiling.
3. **Compared two arms under the exact same active token cap (`max_context_tokens=2400`)** on 6 long-horizon audit tasks (`LONG-01` to `LONG-06`):
   - **`sliding_window` (Baseline):** Naive FIFO eviction—once active prompt tokens exceed 2,400, oldest `(assistant, observation)` turns are silently dropped.
   - **`memgpt` (Two-Tier Managed Memory):** Adds pinned **Core Working Memory** (`core_memory_set` / `core_memory_delete`), external searchable **Archival Memory** (`archival_memory_insert` / `archival_memory_search`), automatic archival of evicted turns into a compact **Evicted Turn Ledger**, and a 72% **memory-pressure alert**.

---

## 2. Aggregate Results (`max_context_tokens=2400`, `max_steps=12`)

| Arm | Accuracy | Avg Steps | Avg Tools | Mem Tools | Avg Evicted | Peak Ctx | Mean Tokens | Token Mult | Mean Latency | Parse Errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sliding_window` | **2/6 (33.3%)** | 9.00 | 8.50 | 0.00 | 2.17 | 2,380 | 16,082.2 | 1.00× | 63.95s | **0** |
| `memgpt` | **2/6 (33.3%)** | 9.50 | 9.00 | 2.50 | 4.00 | 2,430 | 19,235.7 | **1.20×** | 69.02s | **0** |

### Per-Task Matrix

| Task | Difficulty | Expected | `sliding_window` | `memgpt` |
| --- | --- | --- | --- | --- |
| `LONG-01` | 2 verbose docs | `25.93` | **PASS** (`25.93`, 5 st, 0 ev) | **PASS** (`25.93`, 5 st, 1 ev) |
| `LONG-02` | 4 docs + cost | `2.82` | FAIL (`6.18`, 7 st, 1 ev) | FAIL (`0.00`, 10 st, 2 ev) |
| `LONG-03` | 5 docs + waiver | `FAIL` | FAIL (`NO FINAL`, 12 st, 4 ev) | FAIL (`NO FINAL`, 12 st, 6 ev) |
| `LONG-04` | 4 docs eviction | `83` | FAIL (`NO FINAL`, 12 st, 7 ev) | FAIL (`NO FINAL`, 12 st, 5 ev) |
| `LONG-05` | 5 docs + gate | `PASS` | FAIL (`NO FINAL`, 12 st, 1 ev) | FAIL (`NO FINAL`, 12 st, 9 ev) |
| `LONG-06` | 3 verbose docs | `28` | **PASS** (`28`, 6 st, 0 ev) | **PASS** (`28`, 6 st, 1 ev) |

---

## 3. Forensic Trace Audit: Why Both Arms Scored 2/6

### A. Week 9 Formatting Fixes Verified (9 → 0 Parse Errors)
Across **111 consecutive LLM calls** across both arms, JSON parse errors dropped to **zero** (down from 9 in Week 9). Every remaining failure reflects genuine memory, context-budget, or reasoning limitations.

### B. Direct Evidence of FIFO Context Amnesia in `sliding_window`
- **`LONG-04` (7 evictions):** Steps 4–5 read `verbose_trace_audit_q1` and `verbose_trace_audit_q2`, which were immediately evicted by the 2,400-token cap. Steps 6–7 re-read **both exact documents a second time**. By Step 12, `verbose_trace_audit_q1` had been evicted again, and the agent called `calculator('11 + 11 + 3 + 42') -> 67`—forgetting `Q1_PASSING = 9` and duplicating `Q2_PASSING = 11`.
- **`LONG-03` (4 evictions):** Step 4 read `peer_review_notes_exp04` (which establishes the disqualifying 8.0% critical failure rate), evicted it by Step 10, and wasted Step 12 searching for `peer_review_notes_exp04` again.

### C. Four Concrete Failure Modes of Naive MemGPT on a Small Model (`gemma-4-E4B-it`)
Although `memgpt` successfully prevented Q1/Q2 amnesia on `LONG-04` (accurately pinning `Q1_PASSING='9'` and `Q2_PASSING='11'` in Core Working Memory), four engineering bottlenecks prevented it from outscoring `sliding_window`:

1. **Sticky Memory-Pressure Alert Thrashing (`LONG-03`):**
   Because `memgpt`'s system prompt is ~300 tokens heavier than `sliding_window`'s (~639 vs. ~342 tokens), reading two documents pushed active context past the 72% threshold (`1,728` tokens) and kept `[MEMORY PRESSURE ALERT]` firing on **10 consecutive steps**. Gemma 4 responded compulsively—spending **7 of 12 steps** calling `core_memory_set`, overwriting the exact same 3 keys (`Q3_Gate_Latency`, `Q3_Parse_Truncation`, `EXP04_Waiver_Failure_Rate`) twice instead of reading `peer_review_notes_exp04`.
2. **One-Key-Per-Step Budget Tax (`LONG-04`):**
   Pinning scalar values one tool call at a time consumed 3 steps (`S4`, `S7`, `S12`) on top of redundant `search_archive` calls, exhausting `max_steps=12` right before reading `errata_2026_q2`.
3. **Lossy Core-Memory Summarisation (`LONG-02`):**
   After reading `exp_2026_04_memory_agent`, `memgpt` pinned only `exp04_avg_total_tokens='3360'` and `l4_input_rate='0.40e-6'`, discarding the input/output token split (`2520`/`840`) and output rate (`$1.20/1M`). Once the source document was evicted, the agent trusted its incomplete pinned note, computed a per-query figure (`0.002144`), forgot to multiply by 1,000 queries, and rounded to `0.00`.
4. **Zero Archival Memory Recall (`archival_searches = 0` across all 6 tasks):**
   Despite auto-archiving every evicted observation and listing exact tags in the Evicted Turn Ledger, Gemma 4 never once invoked `archival_memory_search`, defaulting to re-calling `read_document` (`LONG-03 S7`, `LONG-05 S8`) when context was lost.

### D. Additional Tool & Comprehension Errors
- **Unsupported Comparison Operators (`LONG-05 [sliding_window]` S10–S12):** The agent wasted its last three steps passing boolean comparisons (`41.0 <= 45.0`, `0.0 <= 0.0`, `0.0225 <= 0.0250`) to `calculator`, which only permitted arithmetic operators.
- **Misreading Errata Delta vs. Corrected Total (`LONG-04`, both arms):** Both arms extracted `3` (the count of removed false positives in `errata_2026_q1`) instead of `21` (the corrected passing count `21 / 30`).

---

## 4. Direct Engineering Changes Feeding Into Week 11

Our Week 10 traces turn directly into three concrete design fixes for the hardened **MemGPT-v2** agent evaluated in Week 11's 15-case HAL harness:
1. **Batch `core_memory_update(updates: dict)`** so the agent pins all facts from a document in **1 step** instead of 3–7 turns.
2. **One-shot alert cooldown** (fire pressure warnings at most once per eviction cycle, and never right after a memory write) to stop alert-induced thrashing.
3. **Comparison-safe `calculator`** (supporting `<=`, `<`, `>=`, `>`, `==`) plus explicit abstention guidance (`INSUFFICIENT_EVIDENCE`) for Week 11's edge/adversarial test cases.
