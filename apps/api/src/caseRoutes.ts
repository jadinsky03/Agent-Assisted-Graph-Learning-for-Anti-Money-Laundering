/**
 * Case Management API Routes
 *
 * Endpoints for the Agent Layer MVP:
 * - POST /cases/from-risk-signals - Create cases from RiskSignals
 * - GET /cases - List all cases
 * - GET /cases/:case_id - Get a single case
 * - POST /cases/:case_id/draft-sar - Generate SAR draft
 * - GET /cases/:case_id/drafts/:draft_id - Get a specific draft
 * - POST /cases/:case_id/submit-review - Submit review (approve/reject)
 * - GET /cases/:case_id/final-sar - Get final approved SAR
 */

import { FastifyInstance } from "fastify";
import { v4 as uuidv4 } from "uuid";
import { z } from "zod";
import { promises as fs } from "fs";
import {
  RiskSignalSchema,
  CaseSchema,
  SARDraftSchema,
  ReviewSchema,
  FinalSARSchema,
  caseToSummary,
  type Case,
  type SARDraft,
  type Review,
  type FinalSAR,
  type CaseSummary,
} from "@aml/schemas";
import {
  assembleCases,
  loadRiskSignalsFromJSONL,
  writeSARDraft,
  verifyDraft,
} from "@aml/agents";
import {
  saveCase,
  loadCase,
  listCaseSummaries,
  saveDraft,
  loadDraft,
  getLatestDraft,
  saveVerifierReport,
  loadVerifierReport,
  saveReview,
  saveFinalSAR,
  loadFinalSAR,
  saveCases,
  savePromptLogs,
} from "@aml/tools";
import { getPromptLog, clearPromptLog } from "@aml/tools";

// =============================================================================
// Request/Response Schemas
// =============================================================================

const FromRiskSignalsBodySchema = z.object({
  source: z.enum(["jsonl", "api"]),
  path: z.string().optional(),
  query: z.object({}).passthrough().optional(),
  dataset: z.string().optional(),
  include_signals: z.boolean().default(false),
});

const SubmitReviewBodySchema = z.object({
  edited_draft: SARDraftSchema.optional(),
  reviewer_notes: z.string().optional(),
  status: z.enum(["approved", "rejected"]),
  reviewer_id: z.string().optional(),
});

// =============================================================================
// Route Registration
// =============================================================================

export async function registerCaseRoutes(app: FastifyInstance): Promise<void> {
  /**
   * POST /cases/from-risk-signals
   *
   * Create cases from RiskSignals (JSONL file or API query).
   */
  app.post<{
    Body: z.infer<typeof FromRiskSignalsBodySchema>;
  }>("/cases/from-risk-signals", async (req, reply) => {
    const body = FromRiskSignalsBodySchema.parse(req.body);

    let riskSignals: z.infer<typeof RiskSignalSchema>[] = [];

    if (body.source === "jsonl") {
      if (!body.path) {
        return reply.code(400).send({ error: "path is required for jsonl source" });
      }

      try {
        const content = await fs.readFile(body.path, "utf-8");
        riskSignals = loadRiskSignalsFromJSONL(content);
      } catch (error) {
        return reply.code(400).send({
          error: `Failed to load JSONL: ${error instanceof Error ? error.message : "unknown error"}`,
        });
      }
    } else if (body.source === "api") {
      // TODO: Implement API source (call /v1/risk-signals endpoint)
      return reply.code(501).send({ error: "API source not yet implemented" });
    }

    if (riskSignals.length === 0) {
      return reply.code(400).send({ error: "No risk signals found" });
    }

    // Assemble cases
    const cases = assembleCases(riskSignals, { dataset: body.dataset });

    // Save all cases
    await saveCases(cases);

    // Return summaries or full cases
    if (body.include_signals) {
      return reply.send({
        count: cases.length,
        cases,
      });
    } else {
      return reply.send({
        count: cases.length,
        cases: cases.map(caseToSummary),
      });
    }
  });

  /**
   * GET /cases
   *
   * List all cases (summaries only).
   */
  app.get("/cases", async (_req, reply) => {
    const summaries = await listCaseSummaries();
    // Sort by max_score_raw descending
    summaries.sort((a, b) => b.risk_summary.max_score_raw - a.risk_summary.max_score_raw);
    return reply.send({
      count: summaries.length,
      cases: summaries,
    });
  });

  /**
   * GET /cases/:case_id
   *
   * Get a single case with full signals.
   */
  app.get<{ Params: { case_id: string } }>("/cases/:case_id", async (req, reply) => {
    const { case_id } = req.params;

    const caseObj = await loadCase(case_id);
    if (!caseObj) {
      return reply.code(404).send({ error: "Case not found" });
    }

    return reply.send(caseObj);
  });

  /**
   * POST /cases/:case_id/draft-sar
   *
   * Generate a SAR draft for a case using the LLM.
   */
  app.post<{ Params: { case_id: string } }>(
    "/cases/:case_id/draft-sar",
    async (req, reply) => {
      const { case_id } = req.params;

      const caseObj = await loadCase(case_id);
      if (!caseObj) {
        return reply.code(404).send({ error: "Case not found" });
      }

      // Clear prompt log before generation
      clearPromptLog();

      try {
        // Generate SAR draft
        const result = await writeSARDraft(caseObj);

        // Run verifier
        const verifierReport = verifyDraft(result.draft, caseObj);

        // Save draft, verifier report, and prompt logs
        await saveDraft(result.draft);
        await saveVerifierReport(verifierReport);
        await savePromptLogs(case_id, result.draft.draft_id, getPromptLog());

        return reply.send({
          draft: result.draft,
          verifier: verifierReport,
          usage: result.usage,
          prompt_hash: result.promptHash,
        });
      } catch (error) {
        return reply.code(500).send({
          error: `Failed to generate SAR draft: ${error instanceof Error ? error.message : "unknown error"}`,
        });
      }
    }
  );

  /**
   * GET /cases/:case_id/drafts
   *
   * List all drafts for a case.
   */
  app.get<{ Params: { case_id: string } }>(
    "/cases/:case_id/drafts",
    async (req, reply) => {
      const { case_id } = req.params;

      const caseObj = await loadCase(case_id);
      if (!caseObj) {
        return reply.code(404).send({ error: "Case not found" });
      }

      const draft = await getLatestDraft(case_id);
      const verifier = draft ? await loadVerifierReport(case_id, draft.draft_id) : null;

      return reply.send({
        latest_draft: draft,
        latest_verifier: verifier,
      });
    }
  );

  /**
   * GET /cases/:case_id/drafts/:draft_id
   *
   * Get a specific draft with its verifier report.
   */
  app.get<{ Params: { case_id: string; draft_id: string } }>(
    "/cases/:case_id/drafts/:draft_id",
    async (req, reply) => {
      const { case_id, draft_id } = req.params;

      const draft = await loadDraft(case_id, draft_id);
      if (!draft) {
        return reply.code(404).send({ error: "Draft not found" });
      }

      const verifier = await loadVerifierReport(case_id, draft_id);

      return reply.send({
        draft,
        verifier,
      });
    }
  );

  /**
   * POST /cases/:case_id/submit-review
   *
   * Submit a human review (approve or reject a draft).
   */
  app.post<{
    Params: { case_id: string };
    Body: z.infer<typeof SubmitReviewBodySchema>;
  }>("/cases/:case_id/submit-review", async (req, reply) => {
    const { case_id } = req.params;
    const body = SubmitReviewBodySchema.parse(req.body);

    const caseObj = await loadCase(case_id);
    if (!caseObj) {
      return reply.code(404).send({ error: "Case not found" });
    }

    // Get latest draft
    const latestDraft = await getLatestDraft(case_id);
    if (!latestDraft) {
      return reply.code(400).send({ error: "No draft exists for this case" });
    }

    // Create review
    const review: Review = {
      review_id: uuidv4(),
      case_id,
      draft_id: latestDraft.draft_id,
      reviewed_at: new Date().toISOString(),
      status: body.status,
      reviewer_notes: body.reviewer_notes,
      reviewer_id: body.reviewer_id,
      edited_draft: body.edited_draft,
    };

    // Save review
    await saveReview(review);

    // If approved, save final SAR
    if (body.status === "approved") {
      const finalDraft = body.edited_draft ?? latestDraft;

      const finalSar: FinalSAR = {
        case_id,
        draft_id: latestDraft.draft_id,
        review_id: review.review_id,
        sar: finalDraft,
        finalized_at: new Date().toISOString(),
        case_version: caseObj.case_version,
      };

      await saveFinalSAR(finalSar);

      return reply.send({
        status: "approved",
        review,
        final_sar: finalSar,
      });
    }

    return reply.send({
      status: "rejected",
      review,
    });
  });

  /**
   * GET /cases/:case_id/final-sar
   *
   * Get the final approved SAR for a case.
   */
  app.get<{ Params: { case_id: string } }>(
    "/cases/:case_id/final-sar",
    async (req, reply) => {
      const { case_id } = req.params;

      const finalSar = await loadFinalSAR(case_id);
      if (!finalSar) {
        return reply.code(404).send({ error: "No final SAR exists for this case" });
      }

      return reply.send(finalSar);
    }
  );
}
