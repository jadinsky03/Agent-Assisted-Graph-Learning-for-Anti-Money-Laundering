/**
 * Integration Tests
 *
 * Tests the full flow: RiskSignals → Case → SAR Draft → Verify
 */

import { describe, it, expect, beforeEach } from "vitest";
import { assembleCases, loadRiskSignalsFromJSONL } from "../caseAssembler";
import { writeSARDraft } from "../sarWriter";
import { verifyDraft } from "../sarVerifier";
import { MockLLMClient } from "@aml/tools";

// Sample JSONL matching the fixture format
const SAMPLE_JSONL = `{"dataset":"amlworld","variant":"LI-Small","task":"edge_classification","subject_type":"transaction","subject_id":"tx_001","timestamp":"2026-01-15T10:30:00Z","model_name":"gin","model_version":"v1.0","score_raw":2.45,"score_prob":0.92,"decision":"alert","alert_policy":{"type":"top_k","params":{"k":100},"selected_rank":3,"population":28500},"evidence":{"top_features":[{"name":"src_out_degree_log","value":4.2,"contribution":0.31}],"graph_summary":{"src_id":"acct_A001","dst_id":"acct_B001","src_degree":67,"dst_degree":12}}}
{"dataset":"amlworld","variant":"LI-Small","task":"edge_classification","subject_type":"transaction","subject_id":"tx_002","timestamp":"2026-01-15T11:15:00Z","model_name":"gin","model_version":"v1.0","score_raw":2.31,"score_prob":0.91,"decision":"alert","alert_policy":{"type":"top_k","params":{"k":100},"selected_rank":5,"population":28500},"evidence":{"top_features":[{"name":"dst_in_degree_log","value":3.8,"contribution":0.28}],"graph_summary":{"src_id":"acct_A001","dst_id":"acct_C001","src_degree":67,"dst_degree":8}}}`;

describe("Integration: Full Pipeline", () => {
  let mockClient: MockLLMClient;

  beforeEach(() => {
    mockClient = new MockLLMClient();
  });

  it("loads signals, assembles cases, and groups correctly", () => {
    const signals = loadRiskSignalsFromJSONL(SAMPLE_JSONL);

    expect(signals).toHaveLength(2);

    const cases = assembleCases(signals);

    // Should group together (shared acct_A001)
    expect(cases).toHaveLength(1);
    expect(cases[0].signals).toHaveLength(2);
    expect(cases[0].entities.accounts).toContain("acct_A001");
  });

  it("generates SAR draft with mock LLM and verifies", async () => {
    const signals = loadRiskSignalsFromJSONL(SAMPLE_JSONL);
    const cases = assembleCases(signals);
    const testCase = cases[0];

    // Generate draft with mock LLM
    const result = await writeSARDraft(testCase, { client: mockClient });

    expect(result.draft).toBeDefined();
    expect(result.draft.case_id).toBe(testCase.case_id);
    expect(result.draft.summary).toBeDefined();
    expect(result.draft.why_suspicious.length).toBeGreaterThan(0);

    // Verify the draft
    const report = verifyDraft(result.draft, testCase);

    // Mock LLM generates valid refs, so should pass
    // (unless mock doesn't know the exact signal IDs)
    expect(report).toBeDefined();
    expect(report.stats.total_refs_checked).toBeGreaterThan(0);
  });

  it("handles custom mock response with correct signal IDs", async () => {
    const signals = loadRiskSignalsFromJSONL(SAMPLE_JSONL);
    const cases = assembleCases(signals);
    const testCase = cases[0];

    // Create mock response with correct signal IDs
    const customResponse = JSON.stringify({
      summary: {
        text: "Suspicious activity detected involving multiple transactions",
        evidence_refs: testCase.signal_ids.slice(0, 1),
      },
      timeline: [
        {
          event: "Initial flagged transaction",
          timestamp: "2026-01-15T10:30:00Z",
          evidence_refs: [testCase.signal_ids[0]],
        },
      ],
      parties: {
        accounts: ["acct_A001"],
        counterparties: ["acct_B001", "acct_C001"],
      },
      why_suspicious: [
        {
          claim: "High-risk score from ML model",
          severity: "HIGH",
          evidence_refs: [testCase.signal_ids[0]],
        },
      ],
      recommended_next_checks: [
        {
          check: "Review account activity",
          priority: "HIGH",
          evidence_refs: [testCase.signal_ids[0]],
        },
      ],
      unknowns: ["Beneficial ownership unclear"],
    });

    mockClient.setConfig({ fixedResponse: customResponse });

    const result = await writeSARDraft(testCase, { client: mockClient });
    const report = verifyDraft(result.draft, testCase);

    expect(report.pass).toBe(true);
    expect(report.score).toBeGreaterThanOrEqual(0.6);
    expect(report.stats.invalid_refs).toBe(0);
  });

  it("verifier catches invalid refs from bad LLM response", async () => {
    const signals = loadRiskSignalsFromJSONL(SAMPLE_JSONL);
    const cases = assembleCases(signals);
    const testCase = cases[0];

    // Create mock response with INVALID signal IDs
    const badResponse = JSON.stringify({
      summary: {
        text: "Test summary",
        evidence_refs: ["sig_INVALID_123"],
      },
      timeline: [],
      parties: { accounts: [], counterparties: [] },
      why_suspicious: [
        {
          claim: "Test claim",
          severity: "HIGH",
          evidence_refs: ["sig_ALSO_INVALID"],
        },
      ],
      recommended_next_checks: [],
      unknowns: [],
    });

    mockClient.setConfig({ fixedResponse: badResponse });

    const result = await writeSARDraft(testCase, { client: mockClient });
    const report = verifyDraft(result.draft, testCase);

    expect(report.pass).toBe(false);
    expect(report.stats.invalid_refs).toBeGreaterThan(0);
    expect(report.issues.some((i) => i.type === "INVALID_SIGNAL_REF")).toBe(true);
  });

  it("case time range is correctly computed", () => {
    const signals = loadRiskSignalsFromJSONL(SAMPLE_JSONL);
    const cases = assembleCases(signals);

    expect(cases[0].time_range.has_time).toBe(true);
    expect(cases[0].time_range.start).toBe("2026-01-15T10:30:00.000Z");
    expect(cases[0].time_range.end).toBe("2026-01-15T11:15:00.000Z");
  });

  it("risk summary contains correct values", () => {
    const signals = loadRiskSignalsFromJSONL(SAMPLE_JSONL);
    const cases = assembleCases(signals);

    const summary = cases[0].risk_summary;

    expect(summary.count_signals).toBe(2);
    expect(summary.max_score_raw).toBe(2.45);
    expect(summary.top_scores).toContain(2.45);
    expect(summary.top_scores).toContain(2.31);
    expect(summary.alert_policy_used).toBe("top_k");
  });
});
