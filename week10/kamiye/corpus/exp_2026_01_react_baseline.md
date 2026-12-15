# Experiment Log EXP-01: Single-Tool ReAct Baseline

Document ID: `exp_2026_01_react_baseline`
Date: 2026-02-04
Benchmark: `Math-Verify-40` (40 tasks, held-out)
Model: `Qwen/Qwen2.5-3B-Instruct`

## Experimental Setup
We compared direct LLM answering (no external tools) against a minimal single-tool ReAct loop equipped with an AST-based deterministic calculator (`max_steps=3`).

## Reported Results
| Arm | Correct / Total | Accuracy | Mean Input Tokens | Mean Output Tokens | Mean Total Tokens | Mean Tool Calls | Critical Failure Rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Direct Baseline | 24 / 40 | 60.0% | 210 | 110 | 320 | 0.00 | 0.0% (0/40) |
| ReAct (Calculator) | 33 / 40 | 82.5% | 520 | 260 | 780 | 1.15 | 2.5% (1/40) |

## Initial Notes
- ReAct achieved a +22.5 percentage point accuracy gain over direct answering.
- The single critical failure in the ReAct arm occurred when the model divided by an intermediate rounded figure rather than the exact expression.
- Note: Check quarterly errata logs before citing token figures in final reports.
