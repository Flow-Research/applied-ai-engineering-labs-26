# Inference and Compute Cost Model (2026)

Document ID: `cost_model_2026`
Effective Date: 2026-01-20
Owner: Applied Systems Working Group

## Pricing Tiers
| Tier ID | Description | Input Rate (USD / 1M tokens) | Output Rate (USD / 1M tokens) |
| --- | --- | --- | --- |
| `local_l4` | Amortized local L4 GPU (`gemma-4-E4B-it`) | $0.40 | $1.20 |
| `hosted_api_small` | Managed small-model API tier | $1.50 | $6.00 |

## Standard Cost Formulas
- **Mean Cost Per Task (USD):**
  `cost_per_task = (mean_input_tokens * input_rate + mean_output_tokens * output_rate) / 1_000_000`
- **Cost Per Correct Task (USD):**
  `cost_per_correct_task = cost_per_task / accuracy_fraction`
  where `accuracy_fraction` is in `[0.0, 1.0]` (for example, `70.0%` is `0.70`).

## Notes
- Always apply any active errata corrections to `mean_input_tokens`, `mean_output_tokens`, and `accuracy_fraction` before checking compliance against `review_policy_v2` (`<= $0.0150` USD per correct task).
