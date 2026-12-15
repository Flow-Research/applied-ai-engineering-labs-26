# Q1 2026 Errata and Data Audit Log

Document ID: `errata_2026_q1`
Date: 2026-03-30
Auditor: Evaluation & Verification Working Group

## Correction 1: EXP-01 Token Logger Omission
- **Affected Document:** `exp_2026_01_react_baseline`
- **Issue:** The telemetry script omitted the 140-token system prompt from `Mean Input Tokens` on every task for both arms.
- **Corrected Figures:**
  - Direct Baseline: Mean Input Tokens = `350` (was 210), Mean Output Tokens = `110`, Mean Total Tokens = `460` (was 320).
  - ReAct (Calculator): Mean Input Tokens = `660` (was 520), Mean Output Tokens = `260`, Mean Total Tokens = `920` (was 780).
- **Impact:** Accuracy is unchanged. The corrected ReAct-to-Direct token multiplier is `920 / 460 = 2.0x`.

## Correction 2: EXP-02 Scorer False Positives
- **Affected Document:** `exp_2026_02_tot_agent`
- **Issue:** A regex bug in the numeric normaliser matched intermediate numbers inside rationales on 3 tasks in the ToT Planner arm, producing **3 false positives**.
- **Corrected Figures:**
  - Flat ReAct Baseline: Unchanged at `18 / 30` (`60.0%`).
  - ToT Planner (k=3): Corrected to **`21 / 30` (`70.0%`)** (was 24/30, 80.0%).
- **Impact:** Corrected accuracy lift of ToT Planner over Flat ReAct is **+10.0 percentage points** (down from +20.0 pp). Token counts (`1100` baseline, `4180` ToT) are unaffected.
