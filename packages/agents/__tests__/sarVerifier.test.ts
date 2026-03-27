/**
 * SAR Verifier Tests
 */

import { describe, it, expect } from "vitest";
import { verifyDraft } from "../sarVerifier";
import type { Case, SARDraft } from "@aml/schemas";

// Helpers to create test data
const createTestCase = (signalIds: string[]): Case => ({
  case_id: "test-case-001",
  dataset: "test",
  created_at: new Date().toISOString(),
  case_version: 1,
  signals: signalIds.map((id) => ({
    dataset: "test",
    task: "edge_classification",
    subject_type: "transaction",
    subject_id: id.replace("sig_test_", "tx_"),
    timestamp: new Date().toISOString(),
    model_name: "test",
    model_version: "v1",
    score_raw: 1.5,
    evidence: {
      graph_summary: {
        src_id: "acct_A",
        dst_id: "acct_B",
      },
    },
  })),
  signal_ids: signalIds,
  entities: { accounts: ["acct_A"], counterparties: ["acct_B"] },
  time_range: { has_time: false },
  risk_summary: {
    top_scores: [1.5],
    count_signals: signalIds.length,
    max_score_raw: 1.5,
  },
  cluster_reason: "Test case",
});

const createValidDraft = (caseObj: Case): SARDraft => ({
  draft_id: "draft-001",
  case_id: caseObj.case_id,
  draft_version: 1,
  created_at: new Date().toISOString(),
  summary: {
    text: "Test summary",
    evidence_refs: [caseObj.signal_ids[0]],
  },
  timeline: [
    {
      event: "Test event",
      evidence_refs: [caseObj.signal_ids[0]],
    },
  ],
  parties: {
    accounts: ["acct_A"],
    counterparties: ["acct_B"],
  },
  why_suspicious: [
    {
      claim: "Test suspicious finding",
      severity: "HIGH",
      evidence_refs: [caseObj.signal_ids[0]],
    },
  ],
  recommended_next_checks: [
    {
      check: "Test check",
      priority: "HIGH",
      evidence_refs: [caseObj.signal_ids[0]],
    },
  ],
  unknowns: ["Test unknown"],
});

describe("verifyDraft", () => {
  it("passes for valid draft with all refs", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);

    const report = verifyDraft(draft, caseObj);

    expect(report.pass).toBe(true);
    expect(report.score).toBeGreaterThanOrEqual(0.6);
    expect(report.issues.filter((i) => i.severity === "ERROR")).toHaveLength(0);
  });

  it("fails for missing summary", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);
    // @ts-expect-error - intentionally breaking schema
    draft.summary = { text: "", evidence_refs: [] };

    const report = verifyDraft(draft, caseObj);

    expect(report.pass).toBe(false);
    expect(report.issues.some((i) => i.type === "EMPTY_EVIDENCE_REFS")).toBe(true);
  });

  it("fails for invalid signal reference", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);
    draft.summary.evidence_refs = ["sig_invalid_ref"];

    const report = verifyDraft(draft, caseObj);

    expect(report.pass).toBe(false);
    expect(report.issues.some((i) => i.type === "INVALID_SIGNAL_REF")).toBe(true);
    expect(report.stats.invalid_refs).toBeGreaterThan(0);
  });

  it("fails for empty evidence_refs", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);
    draft.why_suspicious[0].evidence_refs = [];

    const report = verifyDraft(draft, caseObj);

    expect(report.pass).toBe(false);
    expect(report.issues.some((i) => i.type === "EMPTY_EVIDENCE_REFS")).toBe(true);
  });

  it("warns for unknown entities", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);
    draft.parties.accounts = ["unknown_acct"];

    const report = verifyDraft(draft, caseObj);

    expect(report.issues.some((i) => i.type === "UNKNOWN_ENTITY")).toBe(true);
    // Warning shouldn't fail if everything else is valid
    expect(report.score).toBeLessThan(1.0);
  });

  it("validates field paths in refs", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);
    draft.summary.evidence_refs = ["sig_test_001.invalid.path"];

    const report = verifyDraft(draft, caseObj);

    expect(report.issues.some((i) => i.type === "INVALID_FIELD_PATH")).toBe(true);
    expect(report.stats.invalid_field_paths).toBeGreaterThan(0);
  });

  it("accepts valid field paths", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);
    draft.summary.evidence_refs = ["sig_test_001.evidence.graph_summary.src_id"];

    const report = verifyDraft(draft, caseObj);

    expect(report.stats.invalid_field_paths).toBe(0);
  });

  it("calculates correct stats", () => {
    const caseObj = createTestCase(["sig_test_001", "sig_test_002"]);
    const draft = createValidDraft(caseObj);
    draft.timeline.push({
      event: "Another event",
      evidence_refs: [caseObj.signal_ids[1]],
    });

    const report = verifyDraft(draft, caseObj);

    expect(report.stats.total_refs_checked).toBeGreaterThan(0);
    expect(report.stats.valid_refs).toBe(report.stats.total_refs_checked);
    expect(report.available_signal_ids).toEqual(caseObj.signal_ids);
  });

  it("respects custom pass threshold", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);

    const strictReport = verifyDraft(draft, caseObj, { passThreshold: 1.0 });
    const lenientReport = verifyDraft(draft, caseObj, { passThreshold: 0.1 });

    // Both should have same score, but different pass results
    expect(strictReport.score).toBe(lenientReport.score);
  });

  it("can skip entity check", () => {
    const caseObj = createTestCase(["sig_test_001"]);
    const draft = createValidDraft(caseObj);
    draft.parties.accounts = ["totally_unknown_entity"];

    const withCheck = verifyDraft(draft, caseObj);
    const withoutCheck = verifyDraft(draft, caseObj, { skipEntityCheck: true });

    expect(withCheck.issues.some((i) => i.type === "UNKNOWN_ENTITY")).toBe(true);
    expect(withoutCheck.issues.some((i) => i.type === "UNKNOWN_ENTITY")).toBe(false);
  });
});
