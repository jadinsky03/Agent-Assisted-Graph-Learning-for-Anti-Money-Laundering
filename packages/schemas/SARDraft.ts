import { z } from "zod";

// =============================================================================
// Evidence Reference Schema
// =============================================================================

/**
 * Evidence reference format: "signal_id" or "signal_id.field.path"
 * Examples:
 *   - "sig_tx_001" (reference entire signal)
 *   - "sig_tx_001.evidence.top_features[0]" (reference specific feature)
 *   - "sig_tx_001.score_raw" (reference specific field)
 */
export const EvidenceRefSchema = z.string().min(1);

// =============================================================================
// Grounded Claim Schemas
// =============================================================================

/**
 * A claim/statement that MUST be grounded in evidence.
 */
export const GroundedClaimSchema = z.object({
  /** The textual claim or statement */
  text: z.string().min(1),
  /** References to signals that support this claim */
  evidence_refs: z.array(EvidenceRefSchema).min(1),
});

/**
 * A timeline event with evidence grounding.
 */
export const TimelineEventSchema = z.object({
  /** Description of what happened */
  event: z.string().min(1),
  /** When it occurred (if known) */
  timestamp: z.string().optional(),
  /** References to signals that document this event */
  evidence_refs: z.array(EvidenceRefSchema).min(1),
});

/**
 * A suspicious activity finding with evidence grounding.
 */
export const SuspiciousActivitySchema = z.object({
  /** Description of why this is suspicious */
  claim: z.string().min(1),
  /** Severity level (derived from signal severities) */
  severity: z.enum(["LOW", "MEDIUM", "HIGH", "CRITICAL"]).optional(),
  /** References to signals supporting this finding */
  evidence_refs: z.array(EvidenceRefSchema).min(1),
});

/**
 * A recommended next check/action with evidence grounding.
 */
export const RecommendedCheckSchema = z.object({
  /** Description of the recommended check */
  check: z.string().min(1),
  /** Priority level */
  priority: z.enum(["LOW", "MEDIUM", "HIGH"]).optional(),
  /** References to signals that justify this recommendation */
  evidence_refs: z.array(EvidenceRefSchema).min(1),
});

// =============================================================================
// Parties Schema
// =============================================================================

/**
 * Parties involved in the suspicious activity.
 */
export const SARPartiesSchema = z.object({
  /** Account identifiers */
  accounts: z.array(z.string()),
  /** Counterparty identifiers */
  counterparties: z.array(z.string()),
  /** Primary subject (if identified) */
  primary_subject: z.string().optional(),
});

// =============================================================================
// SAR Draft Schema
// =============================================================================

/**
 * SARDraft: A Suspicious Activity Report draft with machine-checkable grounding.
 *
 * DESIGN PRINCIPLES:
 * 1. Every claim MUST have at least one evidence_ref
 * 2. Evidence refs must resolve to actual signal_ids in the case
 * 3. Optional field paths allow referencing specific data within signals
 * 4. unknowns explicitly lists missing information (honesty over fabrication)
 *
 * This structure enables:
 * - Deterministic verification of grounding
 * - Audit trail from SAR statements to ML outputs
 * - Clear separation of facts vs. unknowns
 */
export const SARDraftSchema = z.object({
  /** Unique draft identifier */
  draft_id: z.string().uuid(),
  /** Case this draft belongs to */
  case_id: z.string().uuid(),
  /** Draft version (for tracking edits) */
  draft_version: z.number().int().positive().default(1),
  /** Creation timestamp */
  created_at: z.string().datetime(),
  /** Model that generated this draft */
  model_id: z.string().optional(),

  // -------------------------------------------------------------------------
  // Content Sections (all grounded in evidence)
  // -------------------------------------------------------------------------

  /** Executive summary with evidence grounding */
  summary: GroundedClaimSchema,

  /** Chronological timeline of events */
  timeline: z.array(TimelineEventSchema),

  /** Parties involved */
  parties: SARPartiesSchema,

  /** Why this activity is suspicious (each finding grounded) */
  why_suspicious: z.array(SuspiciousActivitySchema).min(1),

  /** Recommended next investigative steps */
  recommended_next_checks: z.array(RecommendedCheckSchema),

  /** Explicitly stated unknowns (information gaps) */
  unknowns: z.array(z.string()),

  // -------------------------------------------------------------------------
  // Metadata
  // -------------------------------------------------------------------------

  /** Raw prompt used to generate this draft (for provenance) */
  generation_prompt_hash: z.string().optional(),
  /** Total token count used */
  token_count: z.number().int().nonnegative().optional(),
});

/**
 * Lightweight summary of a SAR draft for list views.
 */
export const SARDraftSummarySchema = z.object({
  draft_id: z.string().uuid(),
  case_id: z.string().uuid(),
  draft_version: z.number().int().positive(),
  created_at: z.string().datetime(),
  summary_preview: z.string().max(200),
  finding_count: z.number().int().nonnegative(),
  unknown_count: z.number().int().nonnegative(),
});

export type EvidenceRef = z.infer<typeof EvidenceRefSchema>;
export type GroundedClaim = z.infer<typeof GroundedClaimSchema>;
export type TimelineEvent = z.infer<typeof TimelineEventSchema>;
export type SuspiciousActivity = z.infer<typeof SuspiciousActivitySchema>;
export type RecommendedCheck = z.infer<typeof RecommendedCheckSchema>;
export type SARParties = z.infer<typeof SARPartiesSchema>;
export type SARDraft = z.infer<typeof SARDraftSchema>;
export type SARDraftSummary = z.infer<typeof SARDraftSummarySchema>;

// =============================================================================
// Helper Functions
// =============================================================================

/**
 * Extracts all evidence_refs from a SAR draft for verification.
 */
export function extractAllEvidenceRefs(draft: SARDraft): string[] {
  const refs: string[] = [];

  // Summary
  refs.push(...draft.summary.evidence_refs);

  // Timeline
  for (const event of draft.timeline) {
    refs.push(...event.evidence_refs);
  }

  // Why suspicious
  for (const finding of draft.why_suspicious) {
    refs.push(...finding.evidence_refs);
  }

  // Recommended checks
  for (const check of draft.recommended_next_checks) {
    refs.push(...check.evidence_refs);
  }

  return refs;
}

/**
 * Parses an evidence ref into signal_id and optional field path.
 * Format: "signal_id" or "signal_id.field.path"
 */
export function parseEvidenceRef(ref: string): {
  signal_id: string;
  field_path: string | null;
} {
  const dotIndex = ref.indexOf(".");
  if (dotIndex === -1) {
    return { signal_id: ref, field_path: null };
  }
  return {
    signal_id: ref.substring(0, dotIndex),
    field_path: ref.substring(dotIndex + 1),
  };
}
