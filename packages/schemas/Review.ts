import { z } from "zod";
import { SARDraftSchema } from "./SARDraft";

// =============================================================================
// Review Status Schema
// =============================================================================

export const ReviewStatusSchema = z.enum(["approved", "rejected", "pending"]);

// =============================================================================
// Review Schema
// =============================================================================

/**
 * Review: Human review of a SAR draft.
 *
 * Captures:
 * - Reviewer's edits to the draft
 * - Notes explaining changes or rejection reason
 * - Final approval/rejection status
 */
export const ReviewSchema = z.object({
  /** Unique review identifier */
  review_id: z.string().uuid(),
  /** Case this review belongs to */
  case_id: z.string().uuid(),
  /** Draft that was reviewed */
  draft_id: z.string().uuid(),
  /** Review timestamp */
  reviewed_at: z.string().datetime(),
  /** Reviewer identifier (optional, for audit) */
  reviewer_id: z.string().optional(),

  /** Final status */
  status: ReviewStatusSchema,

  /** Edited draft (if reviewer made changes) */
  edited_draft: SARDraftSchema.optional(),

  /** Reviewer's notes */
  reviewer_notes: z.string().optional(),

  /** Specific changes made (for audit trail) */
  changes_made: z
    .array(
      z.object({
        /** JSON path that was changed */
        path: z.string(),
        /** What it was changed from (summary) */
        from: z.string().optional(),
        /** What it was changed to (summary) */
        to: z.string().optional(),
      })
    )
    .optional(),
});

/**
 * Final SAR: Approved SAR ready for filing.
 */
export const FinalSARSchema = z.object({
  /** Case ID */
  case_id: z.string().uuid(),
  /** Original draft ID */
  draft_id: z.string().uuid(),
  /** Review that approved this */
  review_id: z.string().uuid(),
  /** Final SAR content */
  sar: SARDraftSchema,
  /** When finalized */
  finalized_at: z.string().datetime(),
  /** Case version at finalization */
  case_version: z.number().int().positive(),
});

export type ReviewStatus = z.infer<typeof ReviewStatusSchema>;
export type Review = z.infer<typeof ReviewSchema>;
export type FinalSAR = z.infer<typeof FinalSARSchema>;
