# Week 9: Multi-Step, Multi-Tool Research Audit Agent (`kamiye`)

Extends Week 3's minimal single-tool ReAct loop ([`Week3/week3_react.py`](../../Week3/week3_react.py)) into a **multi-step, multi-tool Research & Evidence Audit agent** comparing three experimental arms on the same underlying model (`google/gemma-4-E4B-it` by default):

1. **`direct`** — Direct LLM answering with no tools (control arm).
2. **`react`** — Flat multi-tool ReAct loop (`list_documents`, `search_archive`, `read_document`, `calculator`).
3. **`tot_planner`** — Tree-of-Thoughts inspired planning agent (*Yao et al., 2023*) with explicit task decomposition, candidate action branching, state evaluation (`sure` / `maybe` / `impossible`), and dead-end backtracking.

## Files

- `corpus/` — 12 local Research / Evidence Audit documents (policies, experiment logs, Q1/Q2 errata & retractions, cost models, peer review notes, incident postmortem, benchmark registry).
- `tools.py` — Deterministic 4-tool registry with strict input validation and structured `ERROR:` returns.
- `tasks.py` — 8 stratified multi-hop audit tasks (`AUDIT-01` to `AUDIT-08`) + deterministic numeric & `PASS`/`FAIL` verdict scorer.
- `llm_client.py` — Auto-adapting HuggingFace wrapper:
  - **L4 / A100 (>= 20 GB VRAM):** loads `google/gemma-4-E4B-it` in native **`bfloat16`** automatically.
  - **T4 (< 20 GB VRAM):** automatically switches to **4-bit NF4** (`bitsandbytes`, `fp16` compute) so it fits comfortably in ~6 GB VRAM without OOM.
  - Controls `enable_thinking=False` explicitly so built-in model reasoning doesn't confound the Flat ReAct vs. ToT comparison.
- `agents.py` — All three agent arms and trace loggers.
- `run_week9.py` — Runner with **per-task incremental JSON checkpointing** to `week9_results.json`.
- `test_week9.py` — Zero-GPU unit & end-to-end smoke tests using `MockLLMClient`.

---

## Running in a Fresh Google Colab Notebook (T4 or L4)

Create a **new notebook directly in Colab** (for better L4 allocation), select **T4 or L4 GPU**, and paste these 3 cells:

### Cell 1 — Install Dependencies & Clone Branch
```python
!pip -q install -U transformers accelerate bitsandbytes pandas
!git clone -b week9_kamiye https://github.com/kingksjo/applied-ai-engineering-labs-26.git
%cd applied-ai-engineering-labs-26
```

### Cell 2 — Authenticate with Hugging Face (only needed if HF asks for token)
```python
import os
from huggingface_hub import login
# Optional: paste HF token via Colab Secrets (`HF_TOKEN`) or interactive login
# from google.colab import userdata
# login(token=userdata.get("HF_TOKEN"))
```

### Cell 3 — Inspect GPU & Run All 3 Arms
```python
from week9.kamiye.llm_client import HFModelClient, detect_hardware_profile
from week9.kamiye.run_week9 import run_experiment, results_to_dataframe

print("Detected hardware:", detect_hardware_profile())

# Auto-selects BF16 on L4 (22.5 GB) and 4-bit NF4 on T4 (15 GB)
llm = HFModelClient(
    model_id="google/gemma-4-E4B-it",
    quantize="auto",
    enable_thinking=False,
)

# Tip: start with limit=2 via tasks=WEEK9_TASKS[:2] to verify speed, then run all 8!
payload = run_experiment(
    llm=llm,
    arms=("direct", "react", "tot_planner"),
    max_steps=8,
    branch_factor=2,
    branch_mode="adaptive",
    results_path="week9/kamiye/week9_results.json",
)

results_to_dataframe(payload)
```

*(Optional ablation: pass `branch_mode="every_step"` or `branch_factor=3` to measure the classic ToT accuracy-vs-token-multiplier tradeoff, or swap `model_id="Qwen/Qwen2.5-3B-Instruct"` to compare models directly.)*

---

## Running Local Zero-GPU Tests

```bash
python3 -m unittest discover -s week9/kamiye -p "test_*.py" -v
```
