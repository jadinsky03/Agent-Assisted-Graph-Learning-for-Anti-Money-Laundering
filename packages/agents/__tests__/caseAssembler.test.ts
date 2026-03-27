/**
 * Case Assembler Tests
 */

import { describe, it, expect } from "vitest";
import { assembleCases, generateSignalId, loadRiskSignalsFromJSONL } from "../caseAssembler";
import type { RiskSignal } from "@aml/schemas";

// Sample signals for testing
const createSignal = (overrides: Partial<RiskSignal> = {}): RiskSignal => ({
  dataset: "test",
  task: "edge_classification",
  subject_type: "transaction",
  subject_id: `tx_${Math.random().toString(36).slice(2, 8)}`,
  timestamp: new Date().toISOString(),
  model_name: "test_model",
  model_version: "v1.0",
  score_raw: 1.5,
  ...overrides,
});

describe("generateSignalId", () => {
  it("generates deterministic IDs", () => {
    const signal = createSignal({ subject_id: "tx_001" });
    const id1 = generateSignalId(signal);
    const id2 = generateSignalId(signal);
    expect(id1).toBe(id2);
  });

  it("generates different IDs for different signals", () => {
    const signal1 = createSignal({ subject_id: "tx_001" });
    const signal2 = createSignal({ subject_id: "tx_002" });
    expect(generateSignalId(signal1)).not.toBe(generateSignalId(signal2));
  });

  it("includes dataset in ID prefix", () => {
    const signal = createSignal({ dataset: "amlworld" });
    const id = generateSignalId(signal);
    expect(id).toMatch(/^sig_amlworld_/);
  });
});

describe("assembleCases", () => {
  it("returns empty array for empty input", () => {
    const cases = assembleCases([]);
    expect(cases).toEqual([]);
  });

  it("creates single case for single signal", () => {
    const signal = createSignal();
    const cases = assembleCases([signal]);

    expect(cases).toHaveLength(1);
    expect(cases[0].signals).toHaveLength(1);
    expect(cases[0].signal_ids).toHaveLength(1);
  });

  it("groups signals with shared entities", () => {
    const signal1 = createSignal({
      subject_id: "tx_001",
      timestamp: "2026-01-15T10:00:00Z",
      evidence: { graph_summary: { src_id: "acct_A", dst_id: "acct_B" } },
    });
    const signal2 = createSignal({
      subject_id: "tx_002",
      timestamp: "2026-01-15T11:00:00Z",
      evidence: { graph_summary: { src_id: "acct_A", dst_id: "acct_C" } },
    });

    const cases = assembleCases([signal1, signal2]);

    expect(cases).toHaveLength(1);
    expect(cases[0].signals).toHaveLength(2);
    expect(cases[0].entities.accounts).toContain("acct_A");
  });

  it("separates signals with no shared entities", () => {
    const signal1 = createSignal({
      subject_id: "tx_001",
      evidence: { graph_summary: { src_id: "acct_A", dst_id: "acct_B" } },
    });
    const signal2 = createSignal({
      subject_id: "tx_002",
      evidence: { graph_summary: { src_id: "acct_X", dst_id: "acct_Y" } },
    });

    const cases = assembleCases([signal1, signal2]);

    expect(cases).toHaveLength(2);
  });

  it("sorts cases by max_score_raw descending", () => {
    const lowScore = createSignal({ subject_id: "tx_low", score_raw: 0.5 });
    const highScore = createSignal({ subject_id: "tx_high", score_raw: 2.5 });

    const cases = assembleCases([lowScore, highScore]);

    expect(cases).toHaveLength(2);
    expect(cases[0].risk_summary.max_score_raw).toBe(2.5);
    expect(cases[1].risk_summary.max_score_raw).toBe(0.5);
  });

  it("computes correct risk summary", () => {
    const signals = [
      createSignal({ subject_id: "tx_1", score_raw: 2.0 }),
      createSignal({ subject_id: "tx_2", score_raw: 1.5 }),
      createSignal({ subject_id: "tx_3", score_raw: 1.0 }),
    ];
    // Give them shared entity to group together
    signals.forEach((s, i) => {
      s.evidence = { graph_summary: { src_id: "shared_acct", dst_id: `dst_${i}` } };
    });

    const cases = assembleCases(signals);

    expect(cases).toHaveLength(1);
    expect(cases[0].risk_summary.count_signals).toBe(3);
    expect(cases[0].risk_summary.max_score_raw).toBe(2.0);
    expect(cases[0].risk_summary.top_scores).toEqual([2.0, 1.5, 1.0]);
  });

  it("handles signals without timestamps", () => {
    const signal1 = createSignal({
      subject_id: "tx_001",
      timestamp: 0, // Unix epoch as number
      evidence: { graph_summary: { src_id: "acct_A", dst_id: "acct_B" } },
    });
    const signal2 = createSignal({
      subject_id: "tx_002",
      timestamp: 0,
      evidence: { graph_summary: { src_id: "acct_A", dst_id: "acct_C" } },
    });

    const cases = assembleCases([signal1, signal2]);

    expect(cases).toHaveLength(1); // Should still group by entity
  });

  it("extracts entities correctly", () => {
    const signal = createSignal({
      evidence: {
        graph_summary: { src_id: "acct_source", dst_id: "acct_dest" },
      },
    });

    const cases = assembleCases([signal]);

    expect(cases[0].entities.accounts).toContain("acct_source");
    expect(cases[0].entities.counterparties).toContain("acct_dest");
  });
});

describe("loadRiskSignalsFromJSONL", () => {
  it("parses valid JSONL", () => {
    const jsonl = `{"dataset":"test","task":"edge_classification","subject_type":"tx","subject_id":"001","timestamp":"2026-01-01T00:00:00Z","model_name":"m","model_version":"v1","score_raw":1.0}
{"dataset":"test","task":"edge_classification","subject_type":"tx","subject_id":"002","timestamp":"2026-01-01T00:00:00Z","model_name":"m","model_version":"v1","score_raw":2.0}`;

    const signals = loadRiskSignalsFromJSONL(jsonl);

    expect(signals).toHaveLength(2);
    expect(signals[0].subject_id).toBe("001");
    expect(signals[1].subject_id).toBe("002");
  });

  it("throws on invalid JSON", () => {
    const jsonl = `{"invalid json`;

    expect(() => loadRiskSignalsFromJSONL(jsonl)).toThrow();
  });

  it("skips empty lines", () => {
    const jsonl = `{"dataset":"test","task":"edge_classification","subject_type":"tx","subject_id":"001","timestamp":"2026-01-01T00:00:00Z","model_name":"m","model_version":"v1","score_raw":1.0}

{"dataset":"test","task":"edge_classification","subject_type":"tx","subject_id":"002","timestamp":"2026-01-01T00:00:00Z","model_name":"m","model_version":"v1","score_raw":2.0}`;

    const signals = loadRiskSignalsFromJSONL(jsonl);

    expect(signals).toHaveLength(2);
  });
});
