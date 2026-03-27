/**
 * RiskSignal Adapter
 *
 * Converts RiskSignal (unified ML output contract) to the existing Signal and
 * TypologyPrediction types used by the agent pipeline.
 *
 * DESIGN PRINCIPLES:
 * - RiskSignal is the unified ML output contract; alerting is explicit
 * - Severity is UI-only (for display in SAR drafts), NOT for alerting decisions
 * - If `decision` is absent, items are treated as "informational" (LOW severity)
 * - If `decision === "alert"`, severity is derived from score_raw for UI purposes
 *
 * DESIGN CHOICE: When `decision` is missing:
 * - We produce Signal objects with severity="LOW" (informational)
 * - This allows agents to see all scored items ranked by score_raw
 * - Only items with `decision === "alert"` appear as HIGH/CRITICAL
 * - Rationale: Preserves all ML information while making alerting explicit
 */

import type {
  RiskSignal,
  Signal,
  SignalSeverity,
  TypologyPrediction,
  ExplanationFeature,
} from "@aml/schemas";

// =============================================================================
// Severity Mapping (UI-only, NOT for alerting decisions)
// =============================================================================

/**
 * Maps a raw score to UI severity level.
 *
 * This is for DISPLAY PURPOSES ONLY - not for alerting decisions.
 * Alerting should be controlled by the explicit `decision` field.
 */
export function scoreToSeverity(scoreRaw: number): SignalSeverity {
  // Map score ranges to severity levels for UI display
  if (scoreRaw >= 0.9) return "CRITICAL";
  if (scoreRaw >= 0.7) return "HIGH";
  if (scoreRaw >= 0.5) return "MEDIUM";
  return "LOW";
}

/**
 * Determines severity for a RiskSignal.
 *
 * - If decision === "alert": use score-based severity for UI
 * - If decision === "no_alert" or missing: always LOW (informational)
 */
export function riskSignalToSeverity(signal: RiskSignal): SignalSeverity {
  if (signal.decision === "alert") {
    return scoreToSeverity(signal.score_raw);
  }
  // No decision or "no_alert" -> informational only
  return "LOW";
}

// =============================================================================
// RiskSignal -> Signal Adapter
// =============================================================================

/**
 * Converts a RiskSignal to a Signal for the agent pipeline.
 *
 * The Signal type is used for:
 * - Displaying severity levels in the UI
 * - Generating red_flags in SAR drafts
 * - Carrying feature explanations
 */
export function riskSignalToSignal(rs: RiskSignal): Signal {
  const severity = riskSignalToSeverity(rs);

  // Build human-readable message
  const decisionText =
    rs.decision === "alert"
      ? "flagged for review"
      : rs.decision === "no_alert"
        ? "below alert threshold"
        : "scored (no policy applied)";

  const policyText = rs.alert_policy
    ? ` [${rs.alert_policy.type}: ${formatPolicyParams(rs.alert_policy)}]`
    : "";

  const message = `${rs.subject_type} ${rs.subject_id} ${decisionText} (score: ${rs.score_raw.toFixed(3)})${policyText}`;

  // Extract top features from evidence
  const topFeatures: ExplanationFeature[] = [];
  if (rs.evidence?.top_features) {
    for (const f of rs.evidence.top_features) {
      topFeatures.push({
        name: f.name,
        contribution: f.contribution ?? 0,
      });
    }
  }

  // Build feature_refs from top feature names
  const featureRefs = topFeatures.map((f) => f.name);

  return {
    id: `rs_${rs.subject_id}_${rs.model_name}`,
    typology_id: rs.task, // Use task as typology_id (e.g., "edge_classification")
    severity,
    message,
    feature_refs: featureRefs,
    metadata: {
      calibrated_score: rs.calibrated_score,
      suspicion_score: rs.score_raw,
      top_features: topFeatures,
      extra: {
        dataset: rs.dataset,
        variant: rs.variant,
        subject_type: rs.subject_type,
        subject_id: rs.subject_id,
        timestamp: rs.timestamp,
        model_name: rs.model_name,
        model_version: rs.model_version,
        score_raw: rs.score_raw,
        decision: rs.decision,
        alert_policy_type: rs.alert_policy?.type,
      },
    },
  };
}

/**
 * Converts an array of RiskSignals to Signals.
 *
 * @param riskSignals - Array of RiskSignal objects from ML service
 * @param options.alertsOnly - If true, only include items with decision === "alert"
 * @returns Array of Signal objects for the agent pipeline
 */
export function riskSignalsToSignals(
  riskSignals: RiskSignal[],
  options: { alertsOnly?: boolean } = {}
): Signal[] {
  let filtered = riskSignals;

  if (options.alertsOnly) {
    filtered = riskSignals.filter((rs) => rs.decision === "alert");
  }

  return filtered.map(riskSignalToSignal);
}

// =============================================================================
// RiskSignal -> TypologyPrediction Adapter
// =============================================================================

/**
 * Converts a RiskSignal to a TypologyPrediction.
 *
 * The TypologyPrediction type is used for:
 * - Displaying prediction summaries
 * - Ranking by probability
 * - Tracking model versions
 */
export function riskSignalToTypologyPrediction(
  rs: RiskSignal
): TypologyPrediction {
  return {
    typology_id: rs.task,
    label: `${rs.subject_type}:${rs.task}`,
    probability: rs.score_raw, // Use score_raw as probability
    suspicion_score: rs.score_raw,
    model_version: rs.model_version,
    calibrated_score: rs.calibrated_score,
    entity_id: rs.subject_id,
  };
}

/**
 * Converts an array of RiskSignals to TypologyPredictions.
 *
 * @param riskSignals - Array of RiskSignal objects from ML service
 * @returns Array of TypologyPrediction objects, sorted by probability descending
 */
export function riskSignalsToTypologyPredictions(
  riskSignals: RiskSignal[]
): TypologyPrediction[] {
  return riskSignals
    .map(riskSignalToTypologyPrediction)
    .sort((a, b) => b.probability - a.probability);
}

// =============================================================================
// Helpers
// =============================================================================

/**
 * Formats alert policy parameters for human-readable display.
 */
function formatPolicyParams(policy: NonNullable<RiskSignal["alert_policy"]>): string {
  switch (policy.type) {
    case "top_k":
      return `k=${policy.params.k}${policy.params.window ? `, window=${policy.params.window}` : ""}`;
    case "top_quantile":
      return `q=${policy.params.q}${policy.params.window ? `, window=${policy.params.window}` : ""}`;
    case "threshold":
      return `threshold=${policy.params.threshold}`;
    default:
      return "unknown";
  }
}

/**
 * Extracts summary statistics from RiskSignals.
 */
export function riskSignalsSummary(riskSignals: RiskSignal[]): {
  total: number;
  alerts: number;
  scoreMin: number | null;
  scoreMax: number | null;
  scoreMean: number | null;
} {
  if (riskSignals.length === 0) {
    return {
      total: 0,
      alerts: 0,
      scoreMin: null,
      scoreMax: null,
      scoreMean: null,
    };
  }

  const scores = riskSignals.map((rs) => rs.score_raw);
  const alerts = riskSignals.filter((rs) => rs.decision === "alert").length;

  return {
    total: riskSignals.length,
    alerts,
    scoreMin: Math.min(...scores),
    scoreMax: Math.max(...scores),
    scoreMean: scores.reduce((a, b) => a + b, 0) / scores.length,
  };
}
