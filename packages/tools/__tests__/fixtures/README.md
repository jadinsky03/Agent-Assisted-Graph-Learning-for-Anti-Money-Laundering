# RiskSignal Test Fixtures

This directory contains sample JSON payloads for testing the RiskSignal adapter.

## Design Principles

**RiskSignal is the unified ML output contract:**
- `score_raw` is ALWAYS present (continuous ranking score from the model)
- `decision` + `alert_policy` are OPTIONAL (only present when alerting policy is applied)
- Severity is UI-only (for display purposes), NOT for alerting decisions

## Fixtures

### `risk-signal-score-only.json`

A RiskSignal with **only ranking information** (no alerting decision).

Use this when:
- You want agents to rank/sort items by `score_raw`
- No explicit alerting policy has been applied yet
- The downstream consumer should NOT assume any threshold

When adapted to Signal:
- Severity = `LOW` (informational only)
- Message indicates "scored (no policy applied)"

### `risk-signal-with-decision.json`

A RiskSignal with **explicit alerting decision** and policy metadata.

Use this when:
- An alerting policy (top_k, top_quantile, threshold) has been applied
- The item was flagged for review (decision = "alert")
- Full traceability is needed (why was this flagged?)

When adapted to Signal:
- Severity derived from `score_raw` for UI display (HIGH for 0.8723)
- Message indicates "flagged for review" with policy details
- `alert_policy` metadata is preserved for explanation

## Adapter Behavior Summary

| `decision` value | Signal severity | Interpretation |
|------------------|-----------------|----------------|
| `undefined` | `LOW` | Informational; ranked but not flagged |
| `"no_alert"` | `LOW` | Explicitly below alerting threshold |
| `"alert"` | Based on `score_raw` | Flagged for review; severity for UI |

This design ensures:
1. Agents can consume rankings without assuming a fixed threshold
2. Alerting is explicit and traceable
3. UI severity is separate from operational alerting
