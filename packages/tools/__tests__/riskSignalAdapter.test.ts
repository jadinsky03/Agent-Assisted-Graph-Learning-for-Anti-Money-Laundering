/**
 * Unit tests for RiskSignal adapter.
 *
 * Run with: npx tsx packages/tools/__tests__/riskSignalAdapter.test.ts
 */

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { RiskSignalSchema } from "@aml/schemas";
import {
  riskSignalToSignal,
  riskSignalsToSignals,
  riskSignalToTypologyPrediction,
  riskSignalsToTypologyPredictions,
  scoreToSeverity,
  riskSignalsSummary,
} from "../riskSignalAdapter";

const __dirname = dirname(fileURLToPath(import.meta.url));

// =============================================================================
// Test Utilities
// =============================================================================

function assert(condition: boolean, message: string): void {
  if (!condition) {
    throw new Error(`Assertion failed: ${message}`);
  }
}

function assertEqual<T>(actual: T, expected: T, message: string): void {
  if (actual !== expected) {
    throw new Error(
      `${message}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`
    );
  }
}

function loadFixture(name: string): unknown {
  const path = join(__dirname, "fixtures", name);
  return JSON.parse(readFileSync(path, "utf-8"));
}

// =============================================================================
// Tests
// =============================================================================

console.log("Running RiskSignal adapter tests...\n");

// -----------------------------------------------------------------------------
// Test 1: Parse score-only RiskSignal
// -----------------------------------------------------------------------------
console.log("Test 1: Parse score-only RiskSignal");
{
  const raw = loadFixture("risk-signal-score-only.json");
  const parsed = RiskSignalSchema.parse(raw);

  assertEqual(parsed.dataset, "amlworld", "dataset should be amlworld");
  assertEqual(parsed.variant, "LI-Small", "variant should be LI-Small");
  assertEqual(parsed.task, "edge_classification", "task should match");
  assertEqual(parsed.subject_type, "transaction", "subject_type should match");
  assertEqual(parsed.subject_id, "amlworld_4521893", "subject_id should match");
  assertEqual(parsed.score_raw, 0.8723, "score_raw should match");
  assertEqual(parsed.calibrated_score, 0.71, "calibrated_score should match");
  assertEqual(parsed.decision, undefined, "decision should be undefined");
  assertEqual(parsed.alert_policy, undefined, "alert_policy should be undefined");
  assert(parsed.evidence !== undefined, "evidence should be present");
  assert(
    parsed.evidence!.top_features!.length === 3,
    "should have 3 top features"
  );

  console.log("  PASS: Score-only RiskSignal parses correctly\n");
}

// -----------------------------------------------------------------------------
// Test 2: Parse RiskSignal with decision
// -----------------------------------------------------------------------------
console.log("Test 2: Parse RiskSignal with decision + alert_policy");
{
  const raw = loadFixture("risk-signal-with-decision.json");
  const parsed = RiskSignalSchema.parse(raw);

  assertEqual(parsed.decision, "alert", "decision should be alert");
  assert(parsed.alert_policy !== undefined, "alert_policy should be present");
  assertEqual(parsed.alert_policy!.type, "top_quantile", "policy type should be top_quantile");

  if (parsed.alert_policy!.type === "top_quantile") {
    assertEqual(parsed.alert_policy!.params.q, 0.001, "q should be 0.001");
    assertEqual(parsed.alert_policy!.params.window, "day", "window should be day");
    assertEqual(parsed.alert_policy!.selected_rank, 23, "selected_rank should be 23");
    assertEqual(parsed.alert_policy!.population, 28500, "population should be 28500");
  }

  console.log("  PASS: RiskSignal with decision parses correctly\n");
}

// -----------------------------------------------------------------------------
// Test 3: scoreToSeverity mapping
// -----------------------------------------------------------------------------
console.log("Test 3: scoreToSeverity mapping");
{
  assertEqual(scoreToSeverity(0.95), "CRITICAL", "0.95 -> CRITICAL");
  assertEqual(scoreToSeverity(0.90), "CRITICAL", "0.90 -> CRITICAL");
  assertEqual(scoreToSeverity(0.85), "HIGH", "0.85 -> HIGH");
  assertEqual(scoreToSeverity(0.70), "HIGH", "0.70 -> HIGH");
  assertEqual(scoreToSeverity(0.65), "MEDIUM", "0.65 -> MEDIUM");
  assertEqual(scoreToSeverity(0.50), "MEDIUM", "0.50 -> MEDIUM");
  assertEqual(scoreToSeverity(0.45), "LOW", "0.45 -> LOW");
  assertEqual(scoreToSeverity(0.10), "LOW", "0.10 -> LOW");

  console.log("  PASS: scoreToSeverity maps correctly\n");
}

// -----------------------------------------------------------------------------
// Test 4: Adapter - score-only -> Signal (should be LOW)
// -----------------------------------------------------------------------------
console.log("Test 4: Adapter - score-only RiskSignal -> Signal (LOW severity)");
{
  const raw = loadFixture("risk-signal-score-only.json");
  const parsed = RiskSignalSchema.parse(raw);
  const signal = riskSignalToSignal(parsed);

  assertEqual(signal.severity, "LOW", "severity should be LOW (no decision)");
  assert(signal.id.includes("amlworld_4521893"), "id should include subject_id");
  assertEqual(signal.typology_id, "edge_classification", "typology_id should be task");
  assert(signal.message.includes("scored (no policy applied)"), "message should indicate no policy");
  assert(signal.feature_refs.length === 3, "should have 3 feature refs");
  assertEqual(signal.metadata?.suspicion_score, 0.8723, "metadata.suspicion_score should match score_raw");
  assertEqual(signal.metadata?.calibrated_score, 0.71, "metadata.calibrated_score should match");
  assert(signal.metadata?.extra?.dataset === "amlworld", "extra should carry dataset");

  console.log("  PASS: Score-only RiskSignal converts to LOW severity Signal\n");
}

// -----------------------------------------------------------------------------
// Test 5: Adapter - with decision -> Signal (HIGH severity)
// -----------------------------------------------------------------------------
console.log("Test 5: Adapter - RiskSignal with decision -> Signal (HIGH severity)");
{
  const raw = loadFixture("risk-signal-with-decision.json");
  const parsed = RiskSignalSchema.parse(raw);
  const signal = riskSignalToSignal(parsed);

  // score_raw 0.8723 -> HIGH (0.7-0.9 range)
  assertEqual(signal.severity, "HIGH", "severity should be HIGH for score 0.8723");
  assert(signal.message.includes("flagged for review"), "message should indicate flagged");
  assert(signal.message.includes("top_quantile"), "message should mention policy type");
  assertEqual(signal.metadata?.extra?.decision, "alert", "extra should carry decision");

  console.log("  PASS: RiskSignal with decision converts to HIGH severity Signal\n");
}

// -----------------------------------------------------------------------------
// Test 6: Adapter - RiskSignal -> TypologyPrediction
// -----------------------------------------------------------------------------
console.log("Test 6: Adapter - RiskSignal -> TypologyPrediction");
{
  const raw = loadFixture("risk-signal-with-decision.json");
  const parsed = RiskSignalSchema.parse(raw);
  const prediction = riskSignalToTypologyPrediction(parsed);

  assertEqual(prediction.typology_id, "edge_classification", "typology_id should be task");
  assertEqual(prediction.probability, 0.8723, "probability should be score_raw");
  assertEqual(prediction.suspicion_score, 0.8723, "suspicion_score should be score_raw");
  assertEqual(prediction.model_version, "amlworld-li-small-graphsage-v1.0", "model_version should match");
  assertEqual(prediction.calibrated_score, 0.71, "calibrated_score should match");
  assertEqual(prediction.entity_id, "amlworld_4521893", "entity_id should be subject_id");

  console.log("  PASS: RiskSignal converts to TypologyPrediction\n");
}

// -----------------------------------------------------------------------------
// Test 7: Batch conversion with alertsOnly filter
// -----------------------------------------------------------------------------
console.log("Test 7: Batch conversion with alertsOnly filter");
{
  const scoreOnly = RiskSignalSchema.parse(loadFixture("risk-signal-score-only.json"));
  const withDecision = RiskSignalSchema.parse(loadFixture("risk-signal-with-decision.json"));

  const allSignals = riskSignalsToSignals([scoreOnly, withDecision]);
  assertEqual(allSignals.length, 2, "should have 2 signals without filter");

  const alertsOnly = riskSignalsToSignals([scoreOnly, withDecision], { alertsOnly: true });
  assertEqual(alertsOnly.length, 1, "should have 1 signal with alertsOnly");
  assertEqual(alertsOnly[0].severity, "HIGH", "the alert should be HIGH severity");

  console.log("  PASS: alertsOnly filter works correctly\n");
}

// -----------------------------------------------------------------------------
// Test 8: Summary statistics
// -----------------------------------------------------------------------------
console.log("Test 8: Summary statistics");
{
  const scoreOnly = RiskSignalSchema.parse(loadFixture("risk-signal-score-only.json"));
  const withDecision = RiskSignalSchema.parse(loadFixture("risk-signal-with-decision.json"));

  const summary = riskSignalsSummary([scoreOnly, withDecision]);
  assertEqual(summary.total, 2, "total should be 2");
  assertEqual(summary.alerts, 1, "alerts should be 1");
  assertEqual(summary.scoreMin, 0.8723, "scoreMin should be 0.8723");
  assertEqual(summary.scoreMax, 0.8723, "scoreMax should be 0.8723");
  assertEqual(summary.scoreMean, 0.8723, "scoreMean should be 0.8723");

  const emptySummary = riskSignalsSummary([]);
  assertEqual(emptySummary.total, 0, "empty total should be 0");
  assertEqual(emptySummary.scoreMin, null, "empty scoreMin should be null");

  console.log("  PASS: Summary statistics computed correctly\n");
}

// -----------------------------------------------------------------------------
// Test 9: TypologyPredictions sorted by probability
// -----------------------------------------------------------------------------
console.log("Test 9: TypologyPredictions sorted by probability descending");
{
  // Create signals with different scores
  const low = RiskSignalSchema.parse({
    ...loadFixture("risk-signal-score-only.json"),
    subject_id: "tx_low",
    score_raw: 0.3,
  });
  const high = RiskSignalSchema.parse({
    ...loadFixture("risk-signal-score-only.json"),
    subject_id: "tx_high",
    score_raw: 0.9,
  });
  const mid = RiskSignalSchema.parse({
    ...loadFixture("risk-signal-score-only.json"),
    subject_id: "tx_mid",
    score_raw: 0.6,
  });

  const predictions = riskSignalsToTypologyPredictions([low, high, mid]);
  assertEqual(predictions[0].probability, 0.9, "first should be highest (0.9)");
  assertEqual(predictions[1].probability, 0.6, "second should be mid (0.6)");
  assertEqual(predictions[2].probability, 0.3, "third should be lowest (0.3)");

  console.log("  PASS: TypologyPredictions sorted by probability descending\n");
}

// =============================================================================
// Summary
// =============================================================================

console.log("============================================================");
console.log("All tests passed!");
console.log("============================================================");
