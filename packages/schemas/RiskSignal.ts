import { z } from "zod";

// =============================================================================
// Alert Policy Schemas
// =============================================================================

/**
 * Top-K alerting: flag the K highest-scoring items in a window.
 */
export const TopKPolicyParamsSchema = z.object({
  k: z.number().int().positive(),
  window: z.enum(["day", "week", "all"]).optional(),
});

/**
 * Top-quantile alerting: flag items above quantile threshold (e.g., q=0.001 for top 0.1%).
 */
export const TopQuantilePolicyParamsSchema = z.object({
  q: z.number().gt(0).lt(1), // e.g., 0.001 for top 0.1%
  window: z.enum(["day", "week", "all"]).optional(),
});

/**
 * Fixed threshold alerting: flag items with score_raw >= threshold.
 */
export const ThresholdPolicyParamsSchema = z.object({
  threshold: z.number(),
});

/**
 * Alert policy configuration that explains why a decision was made.
 */
export const AlertPolicySchema = z.discriminatedUnion("type", [
  z.object({
    type: z.literal("top_k"),
    params: TopKPolicyParamsSchema,
    selected_rank: z.number().int().positive().optional(),
    population: z.number().int().nonnegative().optional(),
  }),
  z.object({
    type: z.literal("top_quantile"),
    params: TopQuantilePolicyParamsSchema,
    selected_rank: z.number().int().positive().optional(),
    population: z.number().int().nonnegative().optional(),
  }),
  z.object({
    type: z.literal("threshold"),
    params: ThresholdPolicyParamsSchema,
    selected_rank: z.number().int().positive().optional(),
    population: z.number().int().nonnegative().optional(),
  }),
]);

export type AlertPolicy = z.infer<typeof AlertPolicySchema>;
export type TopKPolicyParams = z.infer<typeof TopKPolicyParamsSchema>;
export type TopQuantilePolicyParams = z.infer<typeof TopQuantilePolicyParamsSchema>;
export type ThresholdPolicyParams = z.infer<typeof ThresholdPolicyParamsSchema>;

// =============================================================================
// Evidence Schema
// =============================================================================

export const FeatureContributionSchema = z.object({
  name: z.string().min(1),
  value: z.union([z.number(), z.string(), z.boolean(), z.null()]).optional(),
  contribution: z.number().optional(),
});

export const GraphSummarySchema = z.object({
  src_id: z.string().optional(),
  dst_id: z.string().optional(),
  src_degree: z.number().int().nonnegative().optional(),
  dst_degree: z.number().int().nonnegative().optional(),
  src_out_volume: z.number().optional(),
  dst_in_volume: z.number().optional(),
});

export const RiskSignalEvidenceSchema = z.object({
  /** Key features with optional values and contributions */
  top_features: z.array(FeatureContributionSchema).optional(),
  /** Flat map of all tabular feature values (alternative to top_features) */
  tabular_features: z.record(z.union([z.number(), z.string(), z.boolean(), z.null()])).optional(),
  /** Graph-level summary (only if cheap to compute) */
  graph_summary: GraphSummarySchema.optional(),
});

export type RiskSignalEvidence = z.infer<typeof RiskSignalEvidenceSchema>;
export type FeatureContribution = z.infer<typeof FeatureContributionSchema>;
export type GraphSummary = z.infer<typeof GraphSummarySchema>;

// =============================================================================
// RiskSignal Schema
// =============================================================================

/**
 * RiskSignal: Unified model output contract for ML predictions.
 *
 * Design principles:
 * 1. `score_raw` is ALWAYS present - continuous ranking score from the model
 * 2. `decision` and `alert_policy` are OPTIONAL - only present when an explicit
 *    alerting policy is applied downstream
 * 3. Evidence is optional but recommended for explainability
 *
 * This separation allows:
 * - Agents to consume rankings without assuming a fixed threshold
 * - Different alerting policies (top_k, top_quantile, threshold) at inference time
 * - Full traceability of why a decision was made
 */
export const RiskSignalSchema = z.object({
  // -------------------------------------------------------------------------
  // Required: Identification
  // -------------------------------------------------------------------------
  /** Dataset the model was trained on (e.g., "amlsim", "amlworld") */
  dataset: z.string().min(1),
  /** Dataset variant if applicable (e.g., "LI-Small") */
  variant: z.string().optional(),
  /** ML task type (e.g., "edge_classification", "node_classification") */
  task: z.string().min(1),
  /** Type of subject being scored (e.g., "edge", "transaction", "account") */
  subject_type: z.string().min(1),
  /** Unique identifier for the scored subject */
  subject_id: z.string().min(1),
  /** Timestamp of the subject (ISO string or Unix seconds) */
  timestamp: z.union([
    z.string().datetime({ offset: true }),  // With timezone offset
    z.string().regex(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$/),  // Without timezone
    z.number(),  // Unix seconds
  ]),

  // -------------------------------------------------------------------------
  // Required: Model metadata
  // -------------------------------------------------------------------------
  /** Model architecture name (e.g., "graphsage", "random_forest") */
  model_name: z.string().min(1),
  /** Model version identifier (e.g., "v1.2.3", "amlsim-graphsage-20260118") */
  model_version: z.string().min(1),

  // -------------------------------------------------------------------------
  // Required: Continuous score (ALWAYS present)
  // -------------------------------------------------------------------------
  /**
   * Raw model logit (unbounded). Higher values indicate higher risk.
   * Used for ranking and case prioritization.
   * Logits provide better score spread than probabilities at extremes.
   */
  score_raw: z.number(),

  // -------------------------------------------------------------------------
  // Optional: Probability score (for display)
  // -------------------------------------------------------------------------
  /**
   * Probability (sigmoid of score_raw). 0-1 range for human readability.
   * Use this for display purposes; use score_raw for ranking.
   */
  score_prob: z.number().min(0).max(1).optional(),

  // -------------------------------------------------------------------------
  // Optional: Calibrated score
  // -------------------------------------------------------------------------
  /** Calibrated probability if post-hoc calibration was applied (Platt/isotonic) */
  calibrated_score: z.number().min(0).max(1).optional(),

  // -------------------------------------------------------------------------
  // Optional: Decision fields (only when alerting policy is applied)
  // -------------------------------------------------------------------------
  /** Binary alert decision - only present when a policy is applied */
  decision: z.enum(["alert", "no_alert"]).optional(),
  /** The alerting policy that produced the decision */
  alert_policy: AlertPolicySchema.optional(),

  // -------------------------------------------------------------------------
  // Optional: Evidence for explainability
  // -------------------------------------------------------------------------
  evidence: RiskSignalEvidenceSchema.optional(),
});

export type RiskSignal = z.infer<typeof RiskSignalSchema>;

// =============================================================================
// Batch Response Schema (for API responses)
// =============================================================================

export const RiskSignalBatchSchema = z.object({
  request_id: z.string().min(1),
  model_version: z.string().min(1),
  signals: z.array(RiskSignalSchema),
  /** Summary statistics for the batch */
  batch_stats: z
    .object({
      total_scored: z.number().int().nonnegative(),
      total_alerts: z.number().int().nonnegative().optional(),
      score_min: z.number().optional(),
      score_max: z.number().optional(),
      score_mean: z.number().optional(),
    })
    .optional(),
});

export type RiskSignalBatch = z.infer<typeof RiskSignalBatchSchema>;
