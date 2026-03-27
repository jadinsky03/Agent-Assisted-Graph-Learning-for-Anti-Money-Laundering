/**
 * SAR Writer Agent
 *
 * Generates SAR (Suspicious Activity Report) drafts from Cases using an LLM.
 *
 * KEY CONSTRAINTS:
 * 1. Every claim MUST include evidence_refs pointing to valid signal_ids
 * 2. Use ONLY facts present in Case.signals
 * 3. If information is missing, mark as "unknown" or omit
 * 4. No invented entities, amounts, timestamps, or relationships
 */

import { v4 as uuidv4 } from "uuid";
import { createHash } from "crypto";
import type { Case, SARDraft } from "@aml/schemas";
import { SARDraftSchema } from "@aml/schemas";
import type { LLMClient, LLMCompletionRequest, PromptLogEntry } from "@aml/tools";
import { createLLMClient, logPrompt } from "@aml/tools";

// =============================================================================
// Prompt Templates
// =============================================================================

const SYSTEM_PROMPT = `You are a compliance analyst assistant. Your task is to draft Suspicious Activity Reports (SARs) based on ML-detected risk signals.

CRITICAL RULES:
1. Every claim, event, and recommendation MUST include evidence_refs pointing to signal IDs
2. Use ONLY facts present in the provided signals - NO speculation or invention
3. If information is missing, explicitly list it in the "unknowns" section
4. Be concise and factual - this is a legal document
5. Response MUST be valid JSON matching the specified schema

Signal IDs are provided for each signal. Reference them in your evidence_refs.`;

function buildUserPrompt(c: Case): string {
  // Build signal summaries for the LLM
  const signalSummaries = c.signals.map((signal, idx) => {
    const signalId = c.signal_ids[idx];
    const gs = signal.evidence?.graph_summary;
    const topFeatures = signal.evidence?.top_features?.slice(0, 3) ?? [];

    return `
Signal ID: ${signalId}
- Subject: ${signal.subject_type} (${signal.subject_id})
- Score: ${signal.score_raw.toFixed(3)} (${signal.decision ?? "no decision"})
- Model: ${signal.model_name} v${signal.model_version}
- Timestamp: ${signal.timestamp}
${gs ? `- Graph: src=${gs.src_id}, dst=${gs.dst_id}` : ""}
${topFeatures.length > 0 ? `- Top features: ${topFeatures.map((f) => `${f.name}=${f.value ?? "?"} (contrib: ${f.contribution?.toFixed(2) ?? "?"})`).join(", ")}` : ""}
`.trim();
  });

  return `
# Case Information

Case ID: ${c.case_id}
Dataset: ${c.dataset}${c.variant ? ` (${c.variant})` : ""}
Created: ${c.created_at}
Cluster Reason: ${c.cluster_reason}

## Entities
- Accounts: ${c.entities.accounts.join(", ") || "(none)"}
- Counterparties: ${c.entities.counterparties.join(", ") || "(none)"}

## Time Range
${c.time_range.has_time ? `From ${c.time_range.start} to ${c.time_range.end}` : "No timestamp information available"}

## Risk Summary
- Total Signals: ${c.risk_summary.count_signals}
- Max Score: ${c.risk_summary.max_score_raw.toFixed(3)}
- Top Scores: ${c.risk_summary.top_scores.map((s) => s.toFixed(3)).join(", ")}

## Signals (${c.signals.length} total)

${signalSummaries.join("\n\n")}

---

Generate a SAR draft as JSON with this exact structure:
{
  "summary": {
    "text": "Executive summary of suspicious activity",
    "evidence_refs": ["signal_id_1", "signal_id_2"]
  },
  "timeline": [
    {
      "event": "Description of event",
      "timestamp": "ISO timestamp if known",
      "evidence_refs": ["signal_id"]
    }
  ],
  "parties": {
    "accounts": ["MUST be from Accounts list above"],
    "counterparties": ["MUST be from Counterparties list above"],
    "primary_subject": "OPTIONAL: pick one account or counterparty as primary, or omit this field"
  },
  "why_suspicious": [
    {
      "claim": "Specific reason for suspicion",
      "severity": "HIGH|MEDIUM|LOW|CRITICAL",
      "evidence_refs": ["signal_id"]
    }
  ],
  "recommended_next_checks": [
    {
      "check": "Recommended investigative action",
      "priority": "HIGH|MEDIUM|LOW",
      "evidence_refs": ["signal_id"]
    }
  ],
  "unknowns": ["List of missing information that would be helpful"]
}

CRITICAL CONSTRAINTS:
- All evidence_refs MUST use signal IDs from this list ONLY: ${c.signal_ids.join(", ")}
- parties.accounts MUST ONLY contain values from this list: ${c.entities.accounts.join(", ") || "(none - leave empty array)"}
- parties.counterparties MUST ONLY contain values from this list: ${c.entities.counterparties.join(", ") || "(none - leave empty array)"}
- Do NOT invent, transform, or create any entity names - use EXACT values from the lists above
- Be specific and cite evidence for every claim
`;
}

// =============================================================================
// SAR Writer
// =============================================================================

export interface SARWriterOptions {
  /** LLM client to use (default: creates from env) */
  client?: LLMClient;
  /** Model to use (overrides client default) */
  model?: string;
  /** Temperature (default: 0.3 for consistency) */
  temperature?: number;
  /** Max tokens (default: 4096) */
  maxTokens?: number;
  /** Number of retry attempts on parse failure */
  retries?: number;
}

export interface SARWriterResult {
  /** Generated SAR draft */
  draft: SARDraft;
  /** Raw LLM response (for debugging) */
  rawResponse: string;
  /** Token usage */
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    total_tokens: number;
  };
  /** Prompt hash for provenance */
  promptHash: string;
}

/**
 * Generates a SAR draft from a Case using an LLM.
 */
export async function writeSARDraft(
  caseObj: Case,
  options: SARWriterOptions = {}
): Promise<SARWriterResult> {
  const client = options.client ?? createLLMClient();
  const retries = options.retries ?? 2;

  // Build the prompt
  const systemPrompt = SYSTEM_PROMPT;
  const userPrompt = buildUserPrompt(caseObj);

  // Hash the prompt for provenance
  const promptHash = createHash("sha256")
    .update(systemPrompt + userPrompt)
    .digest("hex")
    .substring(0, 16);

  const request: LLMCompletionRequest = {
    messages: [
      { role: "system", content: systemPrompt },
      { role: "user", content: userPrompt },
    ],
    model: options.model,
    temperature: options.temperature ?? 0.3,
    max_tokens: options.maxTokens ?? 1200,  // Reduced for cost control
    json_mode: true,
  };

  let lastError: Error | null = null;
  let rawResponse = "";

  for (let attempt = 0; attempt <= retries; attempt++) {
    const startTime = Date.now();

    try {
      const response = await client.complete(request);
      rawResponse = response.content;

      // Log the prompt/response
      const logEntry: PromptLogEntry = {
        timestamp: new Date().toISOString(),
        provider: client.provider,
        model: response.model,
        request,
        response,
        duration_ms: Date.now() - startTime,
      };
      logPrompt(logEntry);

      // Parse the response
      const parsedContent = JSON.parse(rawResponse);

      // Add missing fields - spread parsedContent first, then override with correct metadata
      const draftData = {
        ...parsedContent,
        draft_id: uuidv4(),
        case_id: caseObj.case_id,
        draft_version: 1,
        created_at: new Date().toISOString(),
        model_id: response.model,
        generation_prompt_hash: promptHash,
        token_count: response.usage.total_tokens,
      };

      // Validate with Zod
      const draft = SARDraftSchema.parse(draftData);

      return {
        draft,
        rawResponse,
        usage: response.usage,
        promptHash,
      };
    } catch (error) {
      lastError = error instanceof Error ? error : new Error(String(error));

      // Log failed attempt
      const logEntry: PromptLogEntry = {
        timestamp: new Date().toISOString(),
        provider: client.provider,
        model: options.model ?? "unknown",
        request,
        response: null,
        error: lastError.message,
        duration_ms: Date.now() - startTime,
      };
      logPrompt(logEntry);

      if (attempt < retries) {
        console.warn(
          `SAR draft generation attempt ${attempt + 1} failed, retrying...`,
          lastError.message
        );
        // Add a small delay between retries
        await new Promise((resolve) => setTimeout(resolve, 1000));
      }
    }
  }

  throw new Error(
    `Failed to generate SAR draft after ${retries + 1} attempts: ${lastError?.message}`
  );
}

/**
 * Validates that a draft's evidence_refs match case signal_ids.
 * Returns list of invalid refs (empty if all valid).
 */
export function validateDraftRefs(draft: SARDraft, caseObj: Case): string[] {
  const validIds = new Set(caseObj.signal_ids);
  const invalidRefs: string[] = [];

  const checkRefs = (refs: string[]) => {
    for (const ref of refs) {
      // Extract signal_id from ref (may have field path)
      const signalId = ref.includes(".") ? ref.split(".")[0] : ref;
      if (!validIds.has(signalId)) {
        invalidRefs.push(ref);
      }
    }
  };

  // Check all evidence refs
  checkRefs(draft.summary.evidence_refs);
  for (const event of draft.timeline) {
    checkRefs(event.evidence_refs);
  }
  for (const finding of draft.why_suspicious) {
    checkRefs(finding.evidence_refs);
  }
  for (const check of draft.recommended_next_checks) {
    checkRefs(check.evidence_refs);
  }

  return invalidRefs;
}
