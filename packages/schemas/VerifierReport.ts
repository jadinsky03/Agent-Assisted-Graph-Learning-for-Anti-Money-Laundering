import { z } from "zod";

// =============================================================================
// Verifier Issue Schema
// =============================================================================

/**
 * Issue severity levels.
 */
export const IssueSeveritySchema = z.enum(["ERROR", "WARNING", "INFO"]);

/**
 * Issue types for categorization.
 */
export const IssueTypeSchema = z.enum([
  "MISSING_SECTION",
  "EMPTY_EVIDENCE_REFS",
  "INVALID_SIGNAL_REF",
  "INVALID_FIELD_PATH",
  "UNKNOWN_ENTITY",
  "UNGROUNDED_AMOUNT",
  "UNGROUNDED_TIMESTAMP",
  "SCHEMA_VIOLATION",
]);

/**
 * A single verification issue.
 */
export const VerifierIssueSchema = z.object({
  /** Issue type for categorization */
  type: IssueTypeSchema,
  /** Severity level */
  severity: IssueSeveritySchema,
  /** Human-readable description */
  message: z.string().min(1),
  /** JSON path to the problematic field (e.g., "why_suspicious[0].evidence_refs") */
  path: z.string().optional(),
  /** The invalid value (if applicable) */
  invalid_value: z.string().optional(),
  /** Expected value or valid options (if applicable) */
  expected: z.string().optional(),
});

// =============================================================================
// Verifier Report Schema
// =============================================================================

/**
 * VerifierReport: Output of the deterministic SAR draft verifier.
 *
 * The verifier checks:
 * 1. All required sections are present
 * 2. Every claim/event/check has non-empty evidence_refs
 * 3. Every evidence_ref resolves to an existing signal_id
 * 4. Optional field paths in refs exist in the signal
 * 5. Mentioned entities exist in the case signals
 * 6. Mentioned amounts come from evidence/top_features
 *
 * SCORING:
 * - Starts at 1.0
 * - Each ERROR deducts 0.2
 * - Each WARNING deducts 0.05
 * - Minimum score is 0.0
 * - pass=true requires score >= 0.6 AND no ERROR-level issues
 */
export const VerifierReportSchema = z.object({
  /** Draft that was verified */
  draft_id: z.string().uuid(),
  /** Case ID for context */
  case_id: z.string().uuid(),
  /** Verification timestamp */
  verified_at: z.string().datetime(),

  /** Overall pass/fail result */
  pass: z.boolean(),
  /** Verification score (0-1) */
  score: z.number().min(0).max(1),

  /** List of issues found */
  issues: z.array(VerifierIssueSchema),

  /** Summary statistics */
  stats: z.object({
    /** Total evidence refs checked */
    total_refs_checked: z.number().int().nonnegative(),
    /** Valid refs that resolved successfully */
    valid_refs: z.number().int().nonnegative(),
    /** Invalid refs (signal not found) */
    invalid_refs: z.number().int().nonnegative(),
    /** Refs with invalid field paths */
    invalid_field_paths: z.number().int().nonnegative(),
    /** Total entities mentioned in draft */
    entities_mentioned: z.number().int().nonnegative(),
    /** Entities that exist in signals */
    entities_verified: z.number().int().nonnegative(),
  }),

  /** Signal IDs that were available for verification */
  available_signal_ids: z.array(z.string()),
});

export type IssueSeverity = z.infer<typeof IssueSeveritySchema>;
export type IssueType = z.infer<typeof IssueTypeSchema>;
export type VerifierIssue = z.infer<typeof VerifierIssueSchema>;
export type VerifierReport = z.infer<typeof VerifierReportSchema>;
