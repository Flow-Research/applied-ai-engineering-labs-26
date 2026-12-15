# Week 9 Analysis Memo: Multi-Step, Multi-Tool Research Audit Agent

**Fellow:** Kamiye  
**Phase:** Phase 3 — Path A Exposure (Agentic Systems & Evaluation)  
**Anchor Reading:** *Tree of Thoughts: Deliberate Problem Solving with Large Language Models* (Yao et al., 2023)  
**Model & Hardware:** `google/gemma-4-E4B-it` (`bf16`, `enable_thinking=False`) on NVIDIA L4 (22.03 GB VRAM)  
**Saved Artefacts:** `week9_pilot_v1.json` (2-task v1 pilot), `week9_results.json` (8-task v2 full run)

---

## 1. Objective and Experimental Design

Week 9 extends Week 3's minimal single-tool ReAct loop (`Week3/week3_react.py`, `calculator` only, `max_steps=3`) into a **multi-step, multi-tool Research & Evidence Audit agent** operating over a deterministic 12-document local research archive (`corpus/`). The archive includes experiment logs, Flow Research Review Policy v2.1 thresholds, Q1/Q2 errata and retractions, compute cost models, peer-review failure audits, an incident postmortem, and a benchmark registry.

To isolate the effect of agent architecture from model choice (per Week 4's experimental design discipline), all three experimental arms ran on the **exact same model and settings** (`google/gemma-4-E4B-it`, `bf16`, `enable_thinking=False`, `max_steps=8`) with the exact same 4 deterministic tools (`list_documents`, `search_archive`, `read_document`, `calculator`):

1. **`direct` (Control Arm):** Direct answering with no tool access.
2. **`react` (Flat Multi-Tool Baseline):** Greedy step-by-step ReAct loop with structured JSON tool calls.
3. **`tot_planner` (Tree-of-Thoughts Arm):** Explicit upfront task decomposition plus adaptive candidate branching (`branch_factor=2`), state evaluation (`sure=3 / maybe=2 / impossible=1`), and dead-end backtracking.

We evaluated all arms on 8 stratified multi-hop audit tasks (`AUDIT-01` to `AUDIT-08`: five exact numeric tasks and three `PASS`/`FAIL` policy-compliance verdicts requiring 2 to 4 hops across documents).

---

## 2. Iterative Pilot Audit (v1 → v2)

Before running all 8 tasks, we executed a 2-task pilot (`AUDIT-01`, `AUDIT-02`; preserved in `week9_pilot_v1.json`) and audited every trace line-by-line. Although both `react` and `tot_planner` scored 2/2 (100%), the traces exposed two concrete engineering bugs in `tot_planner` that inflated its token usage to **4.92×** the `react` baseline:

1. **Fake `"tool": "final"` Schema Trap (`AUDIT-01`, Steps 5–6):** When the primary candidate was already a valid `{"type": "final", ...}` answer, the adaptive branching prompt asked for an *alternative* action, causing Gemma 4 to wrap `"final"` inside `{"type": "tool_call", "tool": "final", ...}`. The LLM evaluator mistakenly scored that unknown tool `3` (`sure`), triggering two dead-end backtracks and wasting ~12k tokens.
2. **Rigid Plan Anchoring & Hallucinated Section Names (`AUDIT-01` Step 2, `AUDIT-02` Steps 2–3):** Because the v1 planner wrote concrete tool calls before inspecting the archive, it hallucinated `section='EXP-02 Results'` (triggering two `ERROR: section not found` dead ends) and forced a redundant `search_archive` after `list_documents` had already returned exact document IDs.

**Targeted v2 Fixes (`agents.py`):**
- Added deterministic tool-name validation (`_is_valid_decision`) so unknown tools are scored `0` and dropped before evaluator calls.
- Updated adaptive final-check prompting so already-verified `final` responses deduplicate cleanly instead of inventing fake tools.
- Changed `PLANNER_SYSTEM` to produce conceptual verification goals rather than guessed document IDs or section headings.

**Measured v1 → v2 Impact on `tot_planner`:**

| Task | v1 Steps / LLMs / Tokens / Latency | v2 Steps / LLMs / Tokens / Latency | Token Delta | Backtracks |
| --- | --- | --- | --- | --- |
| `AUDIT-01` | 7 / 14 / 28,907 / 166.7s | **4 / 7 / 10,111 / 55.6s** | **-65.0%** | 2 → **0** |
| `AUDIT-02` | 5 / 11 / 15,387 / 128.7s | **3 / 6 / 7,098 / 49.8s** | **-53.9%** | 2 → **0** |

---

## 3. Full 8-Task Results (v2)

| Arm | Accuracy | Reached Final | Accuracy When Final | Avg Steps | Avg Tools | Avg LLMs | Mean Tokens | Token Mult | Mean Latency | Parse Errors | Backtracks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `direct` | **2/8 (25.0%)** | 8/8 | 2/8 (25.0%) | 1.00 | 0.00 | 1.00 | 124.0 | 0.01× | 1.62s | 0 | 0 |
| `react` | **5/8 (62.5%)** | 5/8 | **5/5 (100.0%)** | 6.12 | 5.12 | 6.12 | 10,989.1 | 1.00× | 80.28s | 3 | 0 |
| `tot_planner` | **4/8 (50.0%)** | 4/8 | **4/4 (100.0%)** | 6.38 | 5.12 | 10.12 | 19,398.8 | **1.77×** | 129.47s | 6 | 3 |

### Per-Task Matrix

| Task | Hops | Expected | `direct` | `react` | `tot_planner` |
| --- | --- | --- | --- | --- | --- |
| `AUDIT-01` | 2-hop | `920` | FAIL (`12.5`) | **PASS** (4 st, 5.6k tok) | **PASS** (4 st, 10.1k tok) |
| `AUDIT-02` | 3-hop | `10.0` | FAIL (`4.2`) | **PASS** (3 st, 3.4k tok) | **PASS** (3 st, 7.1k tok) |
| `AUDIT-03` | 4-hop | `FAIL` | PASS (`FAIL`) | FAIL (`NO FINAL`, 8 st) | FAIL (`NO FINAL`, 8 st) |
| `AUDIT-04` | 4-hop | `0.0159` | FAIL (`0.0000`) | FAIL (`NO FINAL`, 8 st) | FAIL (`NO FINAL`, 8 st) |
| `AUDIT-05` | 3-hop | `12.0` | FAIL (`4.2`) | **PASS** (6 st, 10.1k tok) | **PASS** (6 st, 19.6k tok) |
| `AUDIT-06` | 4-hop | `FAIL` | PASS (`FAIL`) | **PASS** (7 st, 12.0k tok) | FAIL (`NO FINAL`, 8 st) |
| `AUDIT-07` | 4-hop | `PASS` | FAIL (`FAIL`) | FAIL (`NO FINAL`, 8 st) | FAIL (`NO FINAL`, 8 st) |
| `AUDIT-08` | 3-hop | `145` | FAIL (`1200`) | **PASS** (5 st, 6.7k tok) | **PASS** (6 st, 15.7k tok) |

---

## 4. Forensic Trace Findings & Failure Analysis

1. **Control Arm Majority-Class Artifact:** `direct` scored 0/5 on every numeric task (hallucinating values like `12.5`, `4.2`, `1200`) and achieved 2/8 purely by outputting `FAIL` on all three binary verdict tasks (`AUDIT-03`, `AUDIT-06`, `AUDIT-07`).
2. **Zero Wrong Final Answers — 100% of Agent Failures Were `max_steps=8` Exhaustion:**
   Whenever either agent reached `"type": "final"`, it was **100% correct** (5/5 for `react`, 4/4 for `tot_planner`). Every single failed run (`AUDIT-03`, `AUDIT-04`, `AUDIT-07` for both arms, plus `AUDIT-06` for `tot_planner`) ended in `NO FINAL ANSWER`, often one step short of completion:
   - `AUDIT-03 [tot_planner]` computed `4180 / 1100 = 3.8` on Step 8 (proving the `<= 3.0x` policy violation) right as the step cap terminated the loop.
   - `AUDIT-04 [tot_planner]` constructed the exact expression `"(3100 * 1.50 / 1000000 + 1080 * 6.00 / 1000000) / 0.70"` (`= 0.0159`) on Step 8, but failed strict JSON parsing.
   - `AUDIT-06 [tot_planner]` completed the local L4 cost calculation (`0.002653`) on Step 8 right before emitting `FAIL`.
3. **Why `tot_planner` Lost to Flat `react` (50.0% vs. 62.5% at 1.77× Tokens):**
   Inspecting all 9 parse errors across the 8 tasks (3 in `react`, 6 in `tot_planner`) exposed two low-level formatting bottlenecks rather than reasoning failures:
   - **Output Truncation in Verbose `"thought"` Fields (5 / 9 parse errors):** When synthesizing across 4 documents, Gemma 4 wrote 800–1,200-character multi-bullet reasoning essays inside `"thought": "..."`, hitting `max_new_tokens=320` mid-sentence before closing the JSON object (`AUDIT-03 [tot] S7`, `AUDIT-04 [react] S5/S8`, `AUDIT-06 [tot] S7`, `AUDIT-07 [tot] S6`).
   - **Literal Newlines Inside JSON Strings (4 / 9 parse errors):** In `AUDIT-04 [tot] S5/S8`, `AUDIT-06 [tot] S5`, and `AUDIT-07 [react] S6`, the JSON object finished with valid closing braces `}}`, but Python's default `json.JSONDecoder(strict=True)` rejected raw newlines inside `"thought"`, wasting a full step per error.
   - **Section-by-Section Reading + Residual `"tool": "final"` Slip:** Reading `review_policy_v2` and `cost_model_2026` one section at a time consumed 4–5 steps before computation, leaving zero margin for parse retries inside `max_steps=8`. Additionally, on `AUDIT-05 [tot_planner]` Steps 4–5 (non-branched turns), the model still emitted `{"type": "tool_call", "tool": "final", ...}` twice before self-correcting.
4. **Context Bloat Motivating Week 10:** Even within an 8-step cap, appending full raw document observations drove single-task token consumption to **17,906 tokens** (`AUDIT-07 [react]`) and **31,138 tokens** (`AUDIT-06 [tot_planner]`).

---

## 5. Limitations & Handoff to Week 10

- **Small Sample Size (`n = 8`):** A 1-task difference (5/8 vs. 4/8) is well within sampling noise; the value of this lab lies in the concrete trace-level failure mechanisms rather than claiming statistical superiority of one arm.
- **Direct Changes Carried Into Week 10:**
  1. Fix JSON parsing (`strict=False` for literal newlines), increase `max_new_tokens` to `512`, enforce concise 1-sentence `"thought"` fields, and raise `max_steps` to `12` so formatting bugs don't confound memory evaluation.
  2. Enforce a strict **active context-window budget** (e.g., 2,500 tokens) on longer, multi-document audits and test whether **MemGPT-style Core Working Memory + Archival Memory** prevents early-turn evidence loss compared to naive FIFO sliding-window truncation.
