# ML → Agents Contract

This document defines the data contract between the ML scoring layer (`aml-ml` service) and the agent pipeline. It specifies the `RiskSignal` schema, alerting policy semantics, and consumption patterns.

## Table of Contents

1. [Overview](#overview)
2. [RiskSignal Schema](#risksignal-schema)
3. [Alert Policy Semantics](#alert-policy-semantics)
4. [Consumption Patterns](#consumption-patterns)
5. [Adapter Functions](#adapter-functions)
6. [Example Workflows](#example-workflows)

---

## Overview

The ML layer produces **RiskSignal** objects that represent scored transactions (edges in the transaction graph). These signals are consumed by the interpretation layer in two ways:

1. **Via JSONL**: Offline inference output files (primary mode for this prototype)
2. **Via API**: `POST /v1/risk-signals` endpoint (real-time, requires `aml-ml` server running)

The `RiskSignalAdapter` converts these signals into `Case` objects, which are then passed to the `CaseAssembler`, `SARWriter`, and `SARVerifier` in the agent pipeline.

---

## RiskSignal Schema

### Core Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `dataset` | string | Yes | Dataset identifier (e.g., "saml-d", "amlworld") |
| `variant` | string | No | Dataset variant (e.g., "LI-Small") |
| `task` | string | Yes | ML task type (e.g., "edge_classification") |
| `subject_type` | string | Yes | Entity type (e.g., "edge", "transaction") |
| `subject_id` | string | Yes | Unique transaction identifier |
| `timestamp` | ISO8601 | No | Transaction timestamp |
| `model_name` | string | Yes | Model that produced the score |
| `model_version` | string | No | Model version string |
| `score_raw` | float | Yes | Raw model logit (unbounded, higher = more suspicious) |
| `score_prob` | float | No | Probability (sigmoid of logit, 0–1 range for display) |
| `calibrated_score` | float | No | Probability-calibrated score |
| `decision` | string | No | "alert" or "no_alert" (only if policy applied) |
| `alert_policy` | object | No | Policy metadata (only if decision present) |
| `evidence` | object | No | Feature attributions and graph context |

### Key Design Principle: `score_raw` vs `score_prob` vs `decision`

**`score_raw`** (always present):
- Unbounded logit value (can be negative or very large)
- Raw model output before sigmoid transformation
- Used for **ranking and case prioritization**
- Provides better score spread at extremes (avoids saturation near 0.9999)

**`score_prob`** (optional but recommended):
- Probability value in [0, 1] range
- Computed as `sigmoid(score_raw)`
- Used for **display and human readability**

**`decision`** (optional):
- Binary: "alert" or "no_alert"
- Only present when an alerting policy is applied
- Accompanied by `alert_policy` metadata for full traceability

### Example: Ranking Only (No Policy)

```json
{
  "dataset": "saml-d",
  "task": "edge_classification",
  "subject_type": "edge",
  "subject_id": "edge:9411005",
  "timestamp": "2023-08-20T07:56:00",
  "model_name": "graphsage",
  "model_version": "saml-d-graphsage",
  "score_raw": 24.25,
  "score_prob": 1.0
}
```

### Example: With Alerting Policy

```json
{
  "dataset": "saml-d",
  "task": "edge_classification",
  "subject_type": "edge",
  "subject_id": "edge:9411005",
  "timestamp": "2023-08-20T07:56:00",
  "model_name": "graphsage",
  "model_version": "saml-d-graphsage",
  "score_raw": 24.25,
  "score_prob": 1.0,
  "decision": "alert",
  "alert_policy": {
    "type": "top_k",
    "params": { "k": 100 },
    "selected_rank": 1,
    "population": 50000
  },
  "evidence": {
    "top_features": [
      { "name": "amount_log1p", "value": 16.04 },
      { "name": "amount_normalized", "value": 1.0 }
    ],
    "graph_summary": {
      "src_id": "4917020979",
      "dst_id": "1285232494",
      "src_degree": 262,
      "dst_degree": 159
    }
  }
}
```

---

## Alert Policy Semantics

### Policy Types

| Policy | Parameters | Semantics |
|--------|------------|-----------|
| `top_k` | `k: int` | Alert the top K highest-scoring signals |
| `top_quantile` | `q: float, window?: string` | Alert top q fraction (e.g., q=0.001 = top 0.1%) |
| `threshold` | `threshold: float` | Alert all signals with `score_raw >= threshold` |

### When to Use Each Policy

| Scenario | Recommended Policy |
|----------|-------------------|
| Fixed analyst capacity (100 reviews/day) | `top_k` with k=100 |
| Compliance requirement (review top 0.1%) | `top_quantile` with q=0.001 |
| Known suspicious threshold from validation | `threshold` |
| Exploration/demo | No policy (ranking only) |

---

## Consumption Patterns

### 1. Via JSONL (Primary Mode)

Generate JSONL (run from `services/aml-ml/` with venv activated):

```bash
python main.py infer \
  --dataset saml-d \
  --model graphsage \
  --policy-type top_k \
  --k 100 \
  --out /absolute/path/to/risk_signals.jsonl
```

Ingest via the API:

```bash
curl -X POST http://localhost:3001/cases/from-risk-signals \
  -H "Content-Type: application/json" \
  -d '{"source": "jsonl", "path": "/absolute/path/to/risk_signals.jsonl"}'
```

### 2. Via API (Real-Time, requires aml-ml server)

Start the ML scoring server first:

```bash
cd services/aml-ml
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python main.py serve --port 4004
```

Then request signals:

```bash
curl -X POST http://localhost:4004/v1/risk-signals \
  -H "Content-Type: application/json" \
  -d '{
    "dataset": "saml-d",
    "split": "test",
    "policy_type": "top_k",
    "policy_params": { "k": 50 },
    "limit": 100
  }'
```

---

## Adapter Functions

The TypeScript adapter converts `RiskSignal` to the pipeline's internal types.

### Location

```
packages/tools/riskSignalAdapter.ts
```

### Functions

#### `riskSignalsToSignals()`

Converts `RiskSignal[]` to `Signal[]` for display and SAR drafting.

```typescript
import { riskSignalsToSignals } from '@aml/tools';

const signals = riskSignalsToSignals(riskSignals, { alertsOnly: false });
```

**Severity Mapping (UI-only, not for alerting decisions):**
| Condition | Severity |
|-----------|----------|
| `decision === "alert"` AND `score_raw >= 0.9` | CRITICAL |
| `decision === "alert"` AND `score_raw >= 0.7` | HIGH |
| `decision === "alert"` AND `score_raw >= 0.5` | MEDIUM |
| `decision === "no_alert"` or missing | LOW |

#### `riskSignalsToTypologyPredictions()`

Converts `RiskSignal[]` to `TypologyPrediction[]`, sorted by score descending.

```typescript
import { riskSignalsToTypologyPredictions } from '@aml/tools';

const predictions = riskSignalsToTypologyPredictions(riskSignals);
```

---

## Example Workflows

### Workflow 1: Offline Batch (Primary)

```
1. Run inference (from services/aml-ml/, venv activated):
   python main.py infer --dataset saml-d --policy-type top_k --k 100 \
     --out /absolute/path/to/signals.jsonl

2. Start API server (from apps/api/):
   npx tsx src/index.ts

3. Ingest JSONL → cases assembled automatically by CaseAssembler
4. Draft SAR for each case via SARWriter (LLM) + SARVerifier (deterministic check)
5. Human analyst reviews and approves via submit-review endpoint
6. Final SAR persisted to apps/api/data/cases/<case_id>/final_sar.json
```

### Workflow 2: Real-Time (Optional)

```
1. Start aml-ml server: python main.py serve --port 4004
2. Start API server:    cd apps/api && npx tsx src/index.ts
3. POST to /v1/risk-signals → RiskSignal[]
4. Save response to JSONL, ingest via /cases/from-risk-signals
```

---

## Schema Locations

| Type | Location |
|------|----------|
| Python Pydantic | `services/aml-ml/src/aml_ml/schemas/risk_signal.py` |
| TypeScript Zod | `packages/schemas/RiskSignal.ts` |
| TS Adapter | `packages/tools/riskSignalAdapter.ts` |
| Case Schema | `packages/schemas/Case.ts` |
| SAR Draft Schema | `packages/schemas/SARDraft.ts` |

---

## Case Schema

Cases group related RiskSignals for investigation. See `packages/schemas/Case.ts`.

### Core Fields

| Field | Type | Description |
|-------|------|-------------|
| `case_id` | UUID | Unique case identifier |
| `dataset` | string | Source dataset |
| `variant` | string? | Dataset variant |
| `created_at` | ISO8601 | Creation timestamp |
| `case_version` | int | Version (increments on updates) |
| `signals` | RiskSignal[] | Full signal objects |
| `signal_ids` | string[] | Stable signal identifiers |
| `entities` | object | Extracted accounts/counterparties |
| `time_range` | object | Start/end timestamps |
| `risk_summary` | object | Top scores, count, max score |
| `cluster_reason` | string | Why signals were grouped |

### Grouping Heuristics (CaseAssembler)

1. **Primary**: Shared `src_id` or `dst_id` AND within 24 hours
2. **Secondary**: Same counterparties OR high entity overlap
3. **No time info**: Group by entity overlap only
4. **Fallback**: Each signal becomes its own case

### Signal ID Generation

Deterministic hash: `sig_{dataset}_{hash(dataset|variant|subject_id|model_name|timestamp)}`

---

## SAR Draft Schema

SAR drafts have machine-checkable grounding. See `packages/schemas/SARDraft.ts`.

### Required Sections

| Section | Description |
|---------|-------------|
| `summary` | Executive summary with `evidence_refs` |
| `timeline` | Chronological events, each with `evidence_refs` |
| `parties` | Accounts, counterparties, primary subject |
| `why_suspicious` | Findings with `evidence_refs` and severity |
| `recommended_next_checks` | Next steps with `evidence_refs` |
| `unknowns` | Explicitly stated information gaps |

### Grounding Contract

**Every claim, event, and recommendation MUST include `evidence_refs`.**

The verifier checks:
1. All refs point to valid signal_ids
2. Mentioned entities exist in signals
3. No fabricated data

---

## Implementation Decisions

### Why Logits for `score_raw` Instead of Probabilities

**Problem:** When using sigmoid probabilities (0–1), scores for high-risk edges saturate near 1.0. For example, top-2000 edges might all have scores in [0.9995, 1.0] with only ~339 unique values — poor resolution for ranking.

**Solution:** Use raw logits (unbounded) for `score_raw`, add `score_prob` for display.

**Benefits:**
1. **Better ranking spread**: Logits like [5.2, 6.1, 7.8, 9.3] distinguish edges that all have prob > 0.99
2. **Stable sorting**: No numerical precision issues at extremes
3. **Backward compatible**: `score_prob` provides the familiar 0–1 range for UIs

### Checkpoint Saving Strategy

**Problem:** Training that's interrupted (OOM, user cancel) only has `model_last.pt` — no `best.pt`.

**Solution:** Save `best.pt` immediately when validation metric improves, not just at training end.

**Files written on each validation improvement:**
- `<run_dir>/best.pt` — run-specific best checkpoint
- `<dataset>/<model>_best.pt` — legacy alias for inference compatibility

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.3 | 2026-03 | Updated pipeline description to reflect CaseAssembler / SARWriter / SARVerifier |
| 1.2 | 2026-02 | Added Case schema, SAR draft with evidence_refs, verifier |
| 1.1 | 2026-02 | score_raw now logit; added score_prob for display |
| 1.0 | 2026-01 | Initial contract: score_raw + optional decision |
