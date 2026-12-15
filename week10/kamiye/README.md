# Week 10: Context & Memory Management (`kamiye`)

**Anchor Reading:** *MemGPT: Towards LLMs as Operating Systems* (Packer et al., 2023)

Extends the Week 9 Research & Evidence Audit agent to handle **long-horizon, high-context audits** under an explicit active context ceiling (`max_context_tokens=2400`) while fixing all three formatting bottlenecks uncovered in Week 9 (`strict=False` JSON parsing, `max_new_tokens=512` + concise 1-sentence `"thought"`, and `max_steps=12`).

## Experimental Arms (Same Model, Same Context Cap)

1. **`sliding_window` (Baseline):** Naive FIFO eviction—once active prompt tokens exceed `max_context_tokens`, oldest `(assistant, observation)` turns are permanently dropped.
2. **`memgpt` (Two-Tier Managed Memory):**
   - **Core Working Memory (pinned in system prompt):** Compact key-value store (`core_memory_set` / `core_memory_delete`) that survives eviction.
   - **Archival Memory (external searchable store):** Stores agent notes (`archival_memory_insert`) AND **automatically archives every evicted observation** so nothing is permanently lost, queried via `archival_memory_search`.
   - **Evicted Turn Ledger + 72% Memory-Pressure Alerts:** Keeps a compact 1-line stub of evicted turns and warns the model to pin critical figures before eviction.
3. **`unbounded` (Optional Reference):** Uncapped ReAct baseline (no eviction).

## Files

- `corpus/` — 15 documents (the 12 Week 9 audit docs + 3 verbose Q1/Q2 trace logs & Q3 committee memo designed to overflow 2,400 active tokens).
- `memory.py` — `SlidingWindowContextManager` and `MemGPTMemoryManager`.
- `tools.py` — 4 archive tools + 4 MemGPT memory tools.
- `agents.py` — `sliding_window_agent`, `memgpt_agent`, and `unbounded_react_agent`.
- `tasks.py` — 6 long-horizon multi-doc audit tasks (`LONG-01` to `LONG-06`) + deterministic scorer.
- `llm_client.py` — Auto-adapting HuggingFace client (`google/gemma-4-E4B-it`: BF16 on L4, 4-bit NF4 on T4).
- `run_week10.py` — Runner with incremental per-task checkpointing to `week10_results.json`.
- `test_week10.py` — Zero-GPU unit and end-to-end tests.

---

## Running in a Fresh Google Colab Notebook (L4 or T4)

```python
# Cell 1: Install deps & clone week10_kamiye
!pip -q install -U transformers accelerate bitsandbytes pandas
!git clone -b week10_kamiye https://github.com/kingksjo/applied-ai-engineering-labs-26.git
%cd applied-ai-engineering-labs-26
```

```python
# Cell 2: Load Gemma 4 E4B-it & run Sliding-Window vs. MemGPT across all 6 long-horizon tasks
from week10.kamiye.llm_client import HFModelClient, detect_hardware_profile
from week10.kamiye.run_week10 import run_experiment, results_to_dataframe

print("Hardware:", detect_hardware_profile())

llm = HFModelClient(
    model_id="google/gemma-4-E4B-it",
    quantize="auto",
    enable_thinking=False,
)

payload = run_experiment(
    llm=llm,
    arms=("sliding_window", "memgpt"),
    max_context_tokens=2400,
    max_steps=12,
    max_new_tokens=512,
    results_path="week10/kamiye/week10_results.json",
)

results_to_dataframe(payload)
```

*(Estimated runtime on NVIDIA L4 BF16: **~8–14 minutes** for all 6 tasks across both arms because active context is capped at 2,400 tokens—faster per step than Week 9's uncapped runs!)*

## Running Local Zero-GPU Tests

```bash
python3 -m unittest discover -s week10/kamiye -p "test_*.py" -v
```
