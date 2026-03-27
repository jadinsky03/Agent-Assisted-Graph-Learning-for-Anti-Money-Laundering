import { z } from "zod";
import { RiskSignalSchema } from "./RiskSignal";

// =============================================================================
// Case Schema
// =============================================================================

/**
 * Entities extracted from the case signals.
 * Derived from evidence.graph_summary if present.
 */
export const CaseEntitiesSchema = z.object({
  /** Unique account IDs involved in the case */
  accounts: z.array(z.string()),
  /** Counterparty IDs (external entities) */
  counterparties: z.array(z.string()),
});

/**
 * Time range for the case.
 */
export const CaseTimeRangeSchema = z.object({
  /** Earliest timestamp (ISO string) */
  start: z.string().datetime().optional(),
  /** Latest timestamp (ISO string) */
  end: z.string().datetime().optional(),
  /** Whether time info is available */
  has_time: z.boolean(),
});

/**
 * Risk summary for the case.
 */
export const CaseRiskSummarySchema = z.object({
  /** Top N scores (descending) */
  top_scores: z.array(z.number()),
  /** Alert policy used (if any) */
  alert_policy_used: z.string().optional(),
  /** Number of signals in this case */
  count_signals: z.number().int().nonnegative(),
  /** Maximum raw score in the case */
  max_score_raw: z.number(),
  /** Average raw score */
  avg_score_raw: z.number().optional(),
});

/**
 * Case: A grouped set of related RiskSignals for investigation.
 *
 * Cases are the unit of work for SAR drafting. Each case contains:
 * - A set of related signals (grouped by entity overlap and time proximity)
 * - Extracted entities (accounts, counterparties)
 * - Time range metadata
 * - Risk summary for prioritization
 */
export const CaseSchema = z.object({
  /** Unique case identifier (UUID) */
  case_id: z.string().uuid(),
  /** Dataset the signals came from */
  dataset: z.string().min(1),
  /** Dataset variant (e.g., "LI-Small") */
  variant: z.string().optional(),
  /** Creation timestamp (ISO) */
  created_at: z.string().datetime(),
  /** Version number (starts at 1, incremented on updates) */
  case_version: z.number().int().positive().default(1),
  /** Full RiskSignal objects in this case */
  signals: z.array(RiskSignalSchema),
  /** Signal IDs for quick reference (stable identifiers) */
  signal_ids: z.array(z.string()),
  /** Extracted entities */
  entities: CaseEntitiesSchema,
  /** Time range of signals */
  time_range: CaseTimeRangeSchema,
  /** Risk summary for prioritization */
  risk_summary: CaseRiskSummarySchema,
  /** Human-readable explanation of why these signals are grouped */
  cluster_reason: z.string(),
});

/**
 * Lightweight case summary (without full signals) for list views.
 */
export const CaseSummarySchema = z.object({
  case_id: z.string().uuid(),
  dataset: z.string().min(1),
  variant: z.string().optional(),
  created_at: z.string().datetime(),
  case_version: z.number().int().positive(),
  signal_count: z.number().int().nonnegative(),
  entities: CaseEntitiesSchema,
  time_range: CaseTimeRangeSchema,
  risk_summary: CaseRiskSummarySchema,
  cluster_reason: z.string(),
});

export type CaseEntities = z.infer<typeof CaseEntitiesSchema>;
export type CaseTimeRange = z.infer<typeof CaseTimeRangeSchema>;
export type CaseRiskSummary = z.infer<typeof CaseRiskSummarySchema>;
export type Case = z.infer<typeof CaseSchema>;
export type CaseSummary = z.infer<typeof CaseSummarySchema>;

// =============================================================================
// Helper Functions
// =============================================================================

/**
 * Converts a Case to a CaseSummary (removes full signals).
 */
export function caseToSummary(c: Case): CaseSummary {
  return {
    case_id: c.case_id,
    dataset: c.dataset,
    variant: c.variant,
    created_at: c.created_at,
    case_version: c.case_version,
    signal_count: c.signals.length,
    entities: c.entities,
    time_range: c.time_range,
    risk_summary: c.risk_summary,
    cluster_reason: c.cluster_reason,
  };
}
