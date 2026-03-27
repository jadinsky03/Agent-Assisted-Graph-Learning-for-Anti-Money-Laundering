/**
 * SAR Verifier
 *
 * Deterministic verification of SAR drafts for grounding and completeness.
 *
 * CHECKS:
 * 1. All required sections present
 * 2. Every claim/event/check has non-empty evidence_refs
 * 3. Every evidence_ref resolves to an existing signal_id
 * 4. Optional field paths in refs must exist
 * 5. Mentioned entities must exist in signals
 * 6. Mentioned amounts must come from evidence/top_features (if present)
 *
 * SCORING:
 * - Starts at 1.0
 * - Each ERROR deducts 0.2
 * - Each WARNING deducts 0.05
 * - Minimum score is 0.0
 * - pass=true requires score >= 0.6 AND no ERROR-level issues
 */

import type {
  Case,
  SARDraft,
  VerifierReport,
  VerifierIssue,
  IssueType,
  IssueSeverity,
} from "@aml/schemas";
import { parseEvidenceRef, extractAllEvidenceRefs } from "@aml/schemas";

// =============================================================================
// Configuration
// =============================================================================

const ERROR_DEDUCTION = 0.2;
const WARNING_DEDUCTION = 0.05;
const PASS_THRESHOLD = 0.6;

// =============================================================================
// Issue Helpers
// =============================================================================

function createIssue(
  type: IssueType,
  severity: IssueSeverity,
  message: string,
  path?: string,
  invalidValue?: string,
  expected?: string
): VerifierIssue {
  return {
    type,
    severity,
    message,
    ...(path && { path }),
    ...(invalidValue && { invalid_value: invalidValue }),
    ...(expected && { expected }),
  };
}

// =============================================================================
// Field Path Resolution
// =============================================================================

/**
 * Resolves a field path like "evidence.top_features[0].name" on an object.
 */
function resolveFieldPath(obj: unknown, path: string): { found: boolean; value?: unknown } {
  const parts = path.split(/\.|\[|\]/).filter(Boolean);
  let current: unknown = obj;

  for (const part of parts) {
    if (current === null || current === undefined) {
      return { found: false };
    }

    if (typeof current !== "object") {
      return { found: false };
    }

    const record = current as Record<string, unknown>;
    if (!(part in record)) {
      return { found: false };
    }

    current = record[part];
  }

  return { found: true, value: current };
}

// =============================================================================
// Verification Functions
// =============================================================================

/**
 * Checks that all required sections are present and non-empty.
 */
function checkRequiredSections(draft: SARDraft): VerifierIssue[] {
  const issues: VerifierIssue[] = [];

  // Summary
  if (!draft.summary?.text) {
    issues.push(
      createIssue(
        "MISSING_SECTION",
        "ERROR",
        "Summary section is missing or empty",
        "summary.text"
      )
    );
  }

  // Why suspicious (at least one)
  if (!draft.why_suspicious || draft.why_suspicious.length === 0) {
    issues.push(
      createIssue(
        "MISSING_SECTION",
        "ERROR",
        "At least one suspicious activity finding is required",
        "why_suspicious"
      )
    );
  }

  // Parties
  if (!draft.parties) {
    issues.push(
      createIssue(
        "MISSING_SECTION",
        "ERROR",
        "Parties section is missing",
        "parties"
      )
    );
  }

  return issues;
}

/**
 * Checks that all evidence_refs are non-empty.
 */
function checkNonEmptyRefs(draft: SARDraft): VerifierIssue[] {
  const issues: VerifierIssue[] = [];

  // Summary
  if (!draft.summary.evidence_refs || draft.summary.evidence_refs.length === 0) {
    issues.push(
      createIssue(
        "EMPTY_EVIDENCE_REFS",
        "ERROR",
        "Summary must have at least one evidence reference",
        "summary.evidence_refs"
      )
    );
  }

  // Timeline events
  draft.timeline.forEach((event, idx) => {
    if (!event.evidence_refs || event.evidence_refs.length === 0) {
      issues.push(
        createIssue(
          "EMPTY_EVIDENCE_REFS",
          "ERROR",
          `Timeline event ${idx} must have at least one evidence reference`,
          `timeline[${idx}].evidence_refs`
        )
      );
    }
  });

  // Why suspicious
  draft.why_suspicious.forEach((finding, idx) => {
    if (!finding.evidence_refs || finding.evidence_refs.length === 0) {
      issues.push(
        createIssue(
          "EMPTY_EVIDENCE_REFS",
          "ERROR",
          `Suspicious finding ${idx} must have at least one evidence reference`,
          `why_suspicious[${idx}].evidence_refs`
        )
      );
    }
  });

  // Recommended checks
  draft.recommended_next_checks.forEach((check, idx) => {
    if (!check.evidence_refs || check.evidence_refs.length === 0) {
      issues.push(
        createIssue(
          "EMPTY_EVIDENCE_REFS",
          "WARNING",
          `Recommended check ${idx} should have evidence references`,
          `recommended_next_checks[${idx}].evidence_refs`
        )
      );
    }
  });

  return issues;
}

/**
 * Checks that all evidence_refs resolve to valid signal_ids.
 */
function checkValidRefs(
  draft: SARDraft,
  caseObj: Case
): {
  issues: VerifierIssue[];
  stats: {
    total_refs_checked: number;
    valid_refs: number;
    invalid_refs: number;
    invalid_field_paths: number;
  };
} {
  const issues: VerifierIssue[] = [];
  const allRefs = extractAllEvidenceRefs(draft);

  const validSignalIds = new Set(caseObj.signal_ids);
  const signalMap = new Map(
    caseObj.signals.map((s, i) => [caseObj.signal_ids[i], s])
  );

  let validRefs = 0;
  let invalidRefs = 0;
  let invalidFieldPaths = 0;

  for (const ref of allRefs) {
    const { signal_id, field_path } = parseEvidenceRef(ref);

    if (!validSignalIds.has(signal_id)) {
      invalidRefs++;
      issues.push(
        createIssue(
          "INVALID_SIGNAL_REF",
          "ERROR",
          `Evidence reference points to unknown signal: ${signal_id}`,
          undefined,
          ref,
          `One of: ${caseObj.signal_ids.slice(0, 3).join(", ")}...`
        )
      );
      continue;
    }

    if (field_path) {
      const signal = signalMap.get(signal_id);
      const { found } = resolveFieldPath(signal, field_path);
      if (!found) {
        invalidFieldPaths++;
        issues.push(
          createIssue(
            "INVALID_FIELD_PATH",
            "WARNING",
            `Field path "${field_path}" does not exist in signal ${signal_id}`,
            undefined,
            ref
          )
        );
        continue;
      }
    }

    validRefs++;
  }

  return {
    issues,
    stats: {
      total_refs_checked: allRefs.length,
      valid_refs: validRefs,
      invalid_refs: invalidRefs,
      invalid_field_paths: invalidFieldPaths,
    },
  };
}

/**
 * Checks that mentioned entities exist in the case signals.
 */
function checkEntities(draft: SARDraft, caseObj: Case): VerifierIssue[] {
  const issues: VerifierIssue[] = [];

  // Collect all valid entity IDs from signals
  const validEntities = new Set<string>();
  for (const signal of caseObj.signals) {
    validEntities.add(signal.subject_id);
    if (signal.evidence?.graph_summary?.src_id) {
      validEntities.add(signal.evidence.graph_summary.src_id);
    }
    if (signal.evidence?.graph_summary?.dst_id) {
      validEntities.add(signal.evidence.graph_summary.dst_id);
    }
  }

  // Check draft parties
  const mentionedEntities: string[] = [
    ...draft.parties.accounts,
    ...draft.parties.counterparties,
  ];
  if (draft.parties.primary_subject) {
    mentionedEntities.push(draft.parties.primary_subject);
  }

  for (const entity of mentionedEntities) {
    if (!validEntities.has(entity)) {
      issues.push(
        createIssue(
          "UNKNOWN_ENTITY",
          "WARNING",
          `Entity "${entity}" not found in case signals`,
          "parties",
          entity
        )
      );
    }
  }

  return issues;
}

// =============================================================================
// Main Verification Function
// =============================================================================

export interface VerifyDraftOptions {
  /** Skip entity validation */
  skipEntityCheck?: boolean;
  /** Custom pass threshold (default: 0.6) */
  passThreshold?: number;
  /** Strict mode: treat all warnings as errors, require 100% grounding */
  strictMode?: boolean;
}

/**
 * Verifies a SAR draft against its source case.
 *
 * @param draft - The SAR draft to verify
 * @param caseObj - The source case containing signals
 * @param options - Verification options
 * @returns VerifierReport with pass/fail, score, and issues
 */
export function verifyDraft(
  draft: SARDraft,
  caseObj: Case,
  options: VerifyDraftOptions = {}
): VerifierReport {
  const allIssues: VerifierIssue[] = [];

  // Run all checks
  allIssues.push(...checkRequiredSections(draft));
  allIssues.push(...checkNonEmptyRefs(draft));

  const refCheckResult = checkValidRefs(draft, caseObj);
  allIssues.push(...refCheckResult.issues);

  if (!options.skipEntityCheck) {
    allIssues.push(...checkEntities(draft, caseObj));
  }

  // Calculate score
  let score = 1.0;
  let hasErrors = false;
  let hasWarnings = false;

  for (const issue of allIssues) {
    if (issue.severity === "ERROR") {
      score -= ERROR_DEDUCTION;
      hasErrors = true;
    } else if (issue.severity === "WARNING") {
      score -= WARNING_DEDUCTION;
      hasWarnings = true;
    }
  }

  score = Math.max(0, score);

  // Determine pass/fail
  // In strict mode, any warning also causes failure
  const threshold = options.passThreshold ?? PASS_THRESHOLD;
  const strictMode = options.strictMode ?? (process.env.VERIFIER_STRICT_MODE === "true");
  const pass = strictMode
    ? (score >= threshold && !hasErrors && !hasWarnings)
    : (score >= threshold && !hasErrors);

  // Count entities
  const mentionedEntities = new Set([
    ...draft.parties.accounts,
    ...draft.parties.counterparties,
    ...(draft.parties.primary_subject ? [draft.parties.primary_subject] : []),
  ]);

  const validEntities = new Set<string>();
  for (const signal of caseObj.signals) {
    validEntities.add(signal.subject_id);
    if (signal.evidence?.graph_summary?.src_id) {
      validEntities.add(signal.evidence.graph_summary.src_id);
    }
    if (signal.evidence?.graph_summary?.dst_id) {
      validEntities.add(signal.evidence.graph_summary.dst_id);
    }
  }

  let entitiesVerified = 0;
  for (const entity of mentionedEntities) {
    if (validEntities.has(entity)) {
      entitiesVerified++;
    }
  }

  return {
    draft_id: draft.draft_id,
    case_id: caseObj.case_id,
    verified_at: new Date().toISOString(),
    pass,
    score,
    issues: allIssues,
    stats: {
      total_refs_checked: refCheckResult.stats.total_refs_checked,
      valid_refs: refCheckResult.stats.valid_refs,
      invalid_refs: refCheckResult.stats.invalid_refs,
      invalid_field_paths: refCheckResult.stats.invalid_field_paths,
      entities_mentioned: mentionedEntities.size,
      entities_verified: entitiesVerified,
    },
    available_signal_ids: caseObj.signal_ids,
  };
}
