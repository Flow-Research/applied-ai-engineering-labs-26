# Incident Postmortem #07: Tool Schema Drift and Silent NaN Propagation

Document ID: `incident_postmortem_07`
Date: 2026-04-14
Incident Date: 2026-04-12
Severity: SEV-2 (Staging Review-Load Simulation)

## Summary
During a 40-case staging review-load simulation, a helper metric tool returned the raw string `"NaN"` for 6 tasks when an optional field was missing. Because the agent's dispatcher did not enforce strict schema validation on tool outputs, `"NaN"` was passed directly into downstream comparisons and caused **6 of 40 runs (15.0%)** to emit silent false `PASS` verdicts.

## Root Cause
1. Missing output-schema validation on external tool return values.
2. Fallback numeric comparison treated non-finite values as non-failing rather than raising a structured `ERROR:` observation.

## Remediation Actions
- Enforced strict input and output schema validation in the tool dispatcher.
- Standardized all tool errors to return explicit `ERROR: <reason>` strings so the agent loop can recover or escalate.
- Added 3 missing-field regression cases to the evaluation harness.
