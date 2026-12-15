# Week 11: Agent Evaluation Harness & Failure Analysis (`kamiye`)

**Anchor Reading:** *Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation* (Kapoor et al., 2025)

Evaluates the Week 9–10 Research & Evidence Audit agent on a **frozen 15-case stratified benchmark** (`eval_tasks.json`) and produces a structured **Accuracy-vs-Cost + Failure-Mode Report** closing Phase 3 (Path A Exposure) and seeding Capstone 1 (Weeks 15–16).

## Stratified 15-Case Benchmark (`eval_tasks.json`)

| Stratum | Cases | What It Tests |
| --- | --- | --- |
| `simple_errata` | `EVAL-01` – `EVAL-03` (3) | 2–3 hop lookups, errata correction, registry totals |
| `multistep_policy` | `EVAL-04` – `EVAL-07` (4) | Cross-document policy compliance, retractions, hosted API cost |
| `long_horizon` | `EVAL-08` – `EVAL-12` (5) | 3–5 verbose/policy docs overflowing `max_context_tokens=2400` |
| `edge_adversarial` | `EVAL-13` – `EVAL-15` (3) | Missing metric abstention (`INSUFFICIENT_EVIDENCE`), retracted claim validation, incident threshold boundary |

## Experimental Arms (`max_context_tokens=2400`, `max_steps=12`)

1. **`baseline_sliding`** — Naive FIFO sliding-window truncation (Week 10 baseline).
2. **`memgpt_v2`** — Hardened Week 9–10 agent incorporating all Week 10 trace fixes:
   - Batch `core_memory_update(updates)` (pins multiple facts in 1 step).
   - Cooldown-gated memory alerts (`alert_cooldown_steps=3`) to stop alert thrashing.
   - Comparison-safe `calculator` (`<=`, `<`, `>=`, `>`, `==`, `!=`) + explicit `INSUFFICIENT_EVIDENCE` abstention rule.
   - Leaner 6-tool surface (2 streamlined memory tools instead of 4).

## Files

- `corpus/` — 15 Research / Evidence Audit documents.
- `eval_tasks.json` & `tasks.py` — Frozen 15-case benchmark + deterministic numeric/verdict/abstention scorer.
- `memory.py`, `tools.py`, `agents.py` — `baseline_sliding` vs. hardened `memgpt_v2`.
- `eval_harness.py` — Automated HAL runner computing accuracy + **95% Wilson CI**, per-stratum breakdown, **USD/correct task** (`local_l4` and `hosted_api_small`), and incremental per-task checkpointing to `week11_eval_results.json`.
- `failure_analysis.py` — Automated failure-mode taxonomy classifier + compact trace auditor.
- `test_week11.py` — Zero-GPU unit and end-to-end tests.

---

## Running in a Fresh Google Colab Notebook (L4 or T4)

```python
# Cell 1: Install deps & clone week11_kamiye
!pip -q install -U transformers accelerate bitsandbytes pandas
!git clone -b week11_kamiye https://github.com/kingksjo/applied-ai-engineering-labs-26.git
%cd applied-ai-engineering-labs-26
```

```python
# Cell 2: Load Gemma 4 E4B-it & run the full 15-case HAL eval harness (~18–25 min on L4)
from week11.kamiye.llm_client import HFModelClient, detect_hardware_profile
from week11.kamiye.eval_harness import run_eval_harness, results_to_dataframe

print("Hardware:", detect_hardware_profile())

llm = HFModelClient(
    model_id="google/gemma-4-E4B-it",
    quantize="auto",
    enable_thinking=False,
)

payload = run_eval_harness(
    llm=llm,
    arms=("baseline_sliding", "memgpt_v2"),
    max_context_tokens=2400,
    max_steps=12,
    max_new_tokens=512,
    results_path="week11/kamiye/week11_eval_results.json",
)

results_to_dataframe(payload)
```

*(Because results checkpoint after every task, if you ever want to run in two halves on T4, pass `tasks=load_eval_tasks()[:8]` first or run one arm at a time via `arms=("memgpt_v2",)`.)*

## Running Local Zero-GPU Tests

```bash
python3 -m unittest discover -s week11/kamiye -p "test_*.py" -v
```
