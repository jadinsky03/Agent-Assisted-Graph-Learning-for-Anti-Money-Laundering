/**
 * Case Persistence Layer
 *
 * File-based storage for cases, SAR drafts, verifier reports, and reviews.
 *
 * Directory structure:
 *   data/cases/{case_id}/
 *     case.json           - Full Case object
 *     drafts/{draft_id}.json
 *     verifier/{draft_id}.json
 *     reviews/{review_id}.json
 *     prompt_logs/{draft_id}.json
 *     final_sar.json      - Approved SAR (if any)
 */

import { promises as fs } from "fs";
import { join, dirname } from "path";
import type {
  Case,
  CaseSummary,
  SARDraft,
  VerifierReport,
  Review,
  FinalSAR,
} from "@aml/schemas";
import {
  CaseSchema,
  SARDraftSchema,
  VerifierReportSchema,
  ReviewSchema,
  FinalSARSchema,
  caseToSummary,
} from "@aml/schemas";
import type { PromptLogEntry } from "./llm";

// =============================================================================
// Configuration
// =============================================================================

const DATA_DIR = process.env.DATA_DIR ?? "data";
const CASES_DIR = join(DATA_DIR, "cases");

// =============================================================================
// Helpers
// =============================================================================

async function ensureDir(dir: string): Promise<void> {
  await fs.mkdir(dir, { recursive: true });
}

async function writeJson(path: string, data: unknown): Promise<void> {
  await ensureDir(dirname(path));
  await fs.writeFile(path, JSON.stringify(data, null, 2));
}

async function readJson<T>(path: string): Promise<T | null> {
  try {
    const content = await fs.readFile(path, "utf-8");
    return JSON.parse(content) as T;
  } catch {
    return null;
  }
}

function getCaseDir(caseId: string): string {
  return join(CASES_DIR, caseId);
}

// =============================================================================
// Case Operations
// =============================================================================

/**
 * Saves a Case to disk.
 */
export async function saveCase(c: Case): Promise<void> {
  const caseDir = getCaseDir(c.case_id);
  await writeJson(join(caseDir, "case.json"), c);
}

/**
 * Loads a Case from disk.
 */
export async function loadCase(caseId: string): Promise<Case | null> {
  const path = join(getCaseDir(caseId), "case.json");
  const data = await readJson(path);
  if (!data) return null;
  return CaseSchema.parse(data);
}

/**
 * Lists all case IDs.
 */
export async function listCaseIds(): Promise<string[]> {
  try {
    const entries = await fs.readdir(CASES_DIR, { withFileTypes: true });
    return entries.filter((e) => e.isDirectory()).map((e) => e.name);
  } catch {
    return [];
  }
}

/**
 * Lists all case summaries (without full signals).
 */
export async function listCaseSummaries(): Promise<CaseSummary[]> {
  const caseIds = await listCaseIds();
  const summaries: CaseSummary[] = [];

  for (const caseId of caseIds) {
    const c = await loadCase(caseId);
    if (c) {
      summaries.push(caseToSummary(c));
    }
  }

  return summaries;
}

/**
 * Updates a Case version (for edits).
 */
export async function updateCaseVersion(
  caseId: string,
  updates: Partial<Case>
): Promise<Case | null> {
  const c = await loadCase(caseId);
  if (!c) return null;

  const updated: Case = {
    ...c,
    ...updates,
    case_id: caseId, // Ensure ID doesn't change
    case_version: c.case_version + 1,
  };

  await saveCase(updated);
  return updated;
}

// =============================================================================
// Draft Operations
// =============================================================================

/**
 * Saves a SAR draft.
 */
export async function saveDraft(draft: SARDraft): Promise<void> {
  const caseDir = getCaseDir(draft.case_id);
  await writeJson(join(caseDir, "drafts", `${draft.draft_id}.json`), draft);
}

/**
 * Loads a SAR draft.
 */
export async function loadDraft(
  caseId: string,
  draftId: string
): Promise<SARDraft | null> {
  const path = join(getCaseDir(caseId), "drafts", `${draftId}.json`);
  const data = await readJson(path);
  if (!data) return null;
  return SARDraftSchema.parse(data);
}

/**
 * Lists all draft IDs for a case.
 */
export async function listDraftIds(caseId: string): Promise<string[]> {
  try {
    const draftsDir = join(getCaseDir(caseId), "drafts");
    const entries = await fs.readdir(draftsDir);
    return entries.filter((e) => e.endsWith(".json")).map((e) => e.replace(".json", ""));
  } catch {
    return [];
  }
}

/**
 * Gets the latest draft for a case.
 */
export async function getLatestDraft(caseId: string): Promise<SARDraft | null> {
  const draftIds = await listDraftIds(caseId);
  if (draftIds.length === 0) return null;

  // Load all drafts and find latest by created_at
  const drafts: SARDraft[] = [];
  for (const draftId of draftIds) {
    const draft = await loadDraft(caseId, draftId);
    if (draft) drafts.push(draft);
  }

  if (drafts.length === 0) return null;

  return drafts.sort(
    (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
  )[0];
}

// =============================================================================
// Verifier Report Operations
// =============================================================================

/**
 * Saves a verifier report.
 */
export async function saveVerifierReport(report: VerifierReport): Promise<void> {
  const caseDir = getCaseDir(report.case_id);
  await writeJson(join(caseDir, "verifier", `${report.draft_id}.json`), report);
}

/**
 * Loads a verifier report.
 */
export async function loadVerifierReport(
  caseId: string,
  draftId: string
): Promise<VerifierReport | null> {
  const path = join(getCaseDir(caseId), "verifier", `${draftId}.json`);
  const data = await readJson(path);
  if (!data) return null;
  return VerifierReportSchema.parse(data);
}

// =============================================================================
// Review Operations
// =============================================================================

/**
 * Saves a review.
 */
export async function saveReview(review: Review): Promise<void> {
  const caseDir = getCaseDir(review.case_id);
  await writeJson(join(caseDir, "reviews", `${review.review_id}.json`), review);
}

/**
 * Loads a review.
 */
export async function loadReview(
  caseId: string,
  reviewId: string
): Promise<Review | null> {
  const path = join(getCaseDir(caseId), "reviews", `${reviewId}.json`);
  const data = await readJson(path);
  if (!data) return null;
  return ReviewSchema.parse(data);
}

/**
 * Lists all review IDs for a case.
 */
export async function listReviewIds(caseId: string): Promise<string[]> {
  try {
    const reviewsDir = join(getCaseDir(caseId), "reviews");
    const entries = await fs.readdir(reviewsDir);
    return entries.filter((e) => e.endsWith(".json")).map((e) => e.replace(".json", ""));
  } catch {
    return [];
  }
}

// =============================================================================
// Final SAR Operations
// =============================================================================

/**
 * Saves a final (approved) SAR.
 */
export async function saveFinalSAR(finalSar: FinalSAR): Promise<void> {
  const caseDir = getCaseDir(finalSar.case_id);
  await writeJson(join(caseDir, "final_sar.json"), finalSar);
}

/**
 * Loads the final SAR for a case (if exists).
 */
export async function loadFinalSAR(caseId: string): Promise<FinalSAR | null> {
  const path = join(getCaseDir(caseId), "final_sar.json");
  const data = await readJson(path);
  if (!data) return null;
  return FinalSARSchema.parse(data);
}

// =============================================================================
// Prompt Log Operations
// =============================================================================

/**
 * Saves prompt log entries for a draft.
 */
export async function savePromptLogs(
  caseId: string,
  draftId: string,
  logs: PromptLogEntry[]
): Promise<void> {
  const caseDir = getCaseDir(caseId);
  await writeJson(join(caseDir, "prompt_logs", `${draftId}.json`), logs);
}

/**
 * Loads prompt log entries for a draft.
 */
export async function loadPromptLogs(
  caseId: string,
  draftId: string
): Promise<PromptLogEntry[]> {
  const path = join(getCaseDir(caseId), "prompt_logs", `${draftId}.json`);
  const data = await readJson<PromptLogEntry[]>(path);
  return data ?? [];
}

// =============================================================================
// Batch Operations
// =============================================================================

/**
 * Saves multiple cases.
 */
export async function saveCases(cases: Case[]): Promise<void> {
  await Promise.all(cases.map(saveCase));
}

/**
 * Deletes a case and all its artifacts.
 */
export async function deleteCase(caseId: string): Promise<boolean> {
  try {
    const caseDir = getCaseDir(caseId);
    await fs.rm(caseDir, { recursive: true, force: true });
    return true;
  } catch {
    return false;
  }
}
