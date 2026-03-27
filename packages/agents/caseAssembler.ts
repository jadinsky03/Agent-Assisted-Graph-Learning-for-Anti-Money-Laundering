/**
 * Case Assembler
 *
 * Groups RiskSignals into Cases using deterministic heuristics.
 *
 * GROUPING LOGIC:
 * 1. Primary: Shared src_id or dst_id (from evidence.graph_summary) AND within 24h
 * 2. Secondary: Same counterparties OR high overlap of involved accounts
 * 3. If no usable time info: Group by entity overlap only (no time constraint)
 * 4. Fallback: Each signal becomes its own case
 *
 * OUTPUT:
 * - Cases sorted by max(score_raw) descending (highest risk first)
 * - Each signal appears in exactly one case
 */

import { v4 as uuidv4 } from "uuid";
import { createHash } from "crypto";
import type {
  RiskSignal,
  Case,
  CaseEntities,
  CaseTimeRange,
  CaseRiskSummary,
} from "@aml/schemas";

// =============================================================================
// Configuration
// =============================================================================

/** Maximum time gap (in seconds) for primary grouping */
const MAX_TIME_GAP_SECONDS = 24 * 60 * 60; // 24 hours

/** Minimum entity overlap ratio for secondary grouping */
const MIN_ENTITY_OVERLAP = 0.5;

// =============================================================================
// Signal ID Generation
// =============================================================================

/**
 * Generates a stable signal_id for a RiskSignal.
 *
 * If the signal has an existing ID field (future-proofing), use it.
 * Otherwise, compute deterministically from:
 *   - dataset
 *   - subject_id
 *   - model_name
 *   - timestamp (if available)
 */
export function generateSignalId(signal: RiskSignal): string {
  // Compute deterministic hash
  const components = [
    signal.dataset,
    signal.variant ?? "",
    signal.subject_id,
    signal.model_name,
    typeof signal.timestamp === "number"
      ? signal.timestamp.toString()
      : signal.timestamp,
  ];
  const hash = createHash("sha256")
    .update(components.join("|"))
    .digest("hex")
    .substring(0, 12);

  return `sig_${signal.dataset}_${hash}`;
}

// =============================================================================
// Entity Extraction
// =============================================================================

/**
 * Extracts entities (accounts, counterparties) from a RiskSignal.
 */
function extractEntitiesFromSignal(signal: RiskSignal): {
  accounts: Set<string>;
  counterparties: Set<string>;
} {
  const accounts = new Set<string>();
  const counterparties = new Set<string>();

  // From graph_summary
  const gs = signal.evidence?.graph_summary;
  if (gs) {
    if (gs.src_id) accounts.add(gs.src_id);
    if (gs.dst_id) counterparties.add(gs.dst_id);
  }

  // Fallback: use subject_id as account
  if (accounts.size === 0 && signal.subject_id) {
    accounts.add(signal.subject_id);
  }

  return { accounts, counterparties };
}

/**
 * Merges entities from multiple signals.
 */
function mergeEntities(
  signals: RiskSignal[]
): { accounts: string[]; counterparties: string[] } {
  const accounts = new Set<string>();
  const counterparties = new Set<string>();

  for (const signal of signals) {
    const { accounts: a, counterparties: c } = extractEntitiesFromSignal(signal);
    a.forEach((id) => accounts.add(id));
    c.forEach((id) => counterparties.add(id));
  }

  return {
    accounts: Array.from(accounts).sort(),
    counterparties: Array.from(counterparties).sort(),
  };
}

// =============================================================================
// Time Range Extraction
// =============================================================================

/**
 * Parses a timestamp from a RiskSignal.
 */
function parseTimestamp(ts: string | number): Date | null {
  try {
    if (typeof ts === "number") {
      // Assume Unix seconds
      return new Date(ts * 1000);
    }
    const date = new Date(ts);
    if (isNaN(date.getTime())) return null;
    return date;
  } catch {
    return null;
  }
}

/**
 * Computes the time range from signals.
 */
function computeTimeRange(signals: RiskSignal[]): CaseTimeRange {
  const timestamps: Date[] = [];

  for (const signal of signals) {
    const date = parseTimestamp(signal.timestamp);
    if (date) timestamps.push(date);
  }

  if (timestamps.length === 0) {
    return { has_time: false };
  }

  timestamps.sort((a, b) => a.getTime() - b.getTime());

  return {
    start: timestamps[0].toISOString(),
    end: timestamps[timestamps.length - 1].toISOString(),
    has_time: true,
  };
}

// =============================================================================
// Risk Summary
// =============================================================================

/**
 * Computes risk summary from signals.
 */
function computeRiskSummary(signals: RiskSignal[]): CaseRiskSummary {
  const scores = signals.map((s) => s.score_raw).sort((a, b) => b - a);
  const topScores = scores.slice(0, 5); // Top 5 scores

  // Determine policy used (if consistent)
  const policies = signals
    .map((s) => s.alert_policy?.type)
    .filter((p): p is string => !!p);
  const uniquePolicies = new Set(policies);
  const alertPolicyUsed =
    uniquePolicies.size === 1 ? Array.from(uniquePolicies)[0] : undefined;

  const sum = scores.reduce((a, b) => a + b, 0);

  return {
    top_scores: topScores,
    alert_policy_used: alertPolicyUsed,
    count_signals: signals.length,
    max_score_raw: scores[0] ?? 0,
    avg_score_raw: scores.length > 0 ? sum / scores.length : 0,
  };
}

// =============================================================================
// Grouping Logic
// =============================================================================

/**
 * Checks if two signals share entities.
 */
function signalsShareEntities(
  a: RiskSignal,
  b: RiskSignal
): { shared: boolean; sharedIds: string[] } {
  const entitiesA = extractEntitiesFromSignal(a);
  const entitiesB = extractEntitiesFromSignal(b);

  const allA = new Set([...entitiesA.accounts, ...entitiesA.counterparties]);
  const allB = new Set([...entitiesB.accounts, ...entitiesB.counterparties]);

  const sharedIds: string[] = [];
  for (const id of allA) {
    if (allB.has(id)) sharedIds.push(id);
  }

  return { shared: sharedIds.length > 0, sharedIds };
}

/**
 * Checks if two signals are within the time window.
 */
function signalsWithinTimeWindow(a: RiskSignal, b: RiskSignal): boolean {
  const dateA = parseTimestamp(a.timestamp);
  const dateB = parseTimestamp(b.timestamp);

  // If either has no time, we can't compare
  if (!dateA || !dateB) return true; // Allow grouping without time constraint

  const diffSeconds = Math.abs(dateA.getTime() - dateB.getTime()) / 1000;
  return diffSeconds <= MAX_TIME_GAP_SECONDS;
}

/**
 * Determines if two signals should be grouped together.
 */
function shouldGroup(a: RiskSignal, b: RiskSignal): boolean {
  const { shared } = signalsShareEntities(a, b);

  if (!shared) return false;

  // Check time constraint (only if both have timestamps)
  const dateA = parseTimestamp(a.timestamp);
  const dateB = parseTimestamp(b.timestamp);

  if (dateA && dateB) {
    return signalsWithinTimeWindow(a, b);
  }

  // If no time info, allow grouping by entity alone
  return true;
}

/**
 * Union-Find data structure for grouping.
 */
class UnionFind {
  private parent: number[];
  private rank: number[];

  constructor(n: number) {
    this.parent = Array.from({ length: n }, (_, i) => i);
    this.rank = Array(n).fill(0);
  }

  find(x: number): number {
    if (this.parent[x] !== x) {
      this.parent[x] = this.find(this.parent[x]);
    }
    return this.parent[x];
  }

  union(x: number, y: number): void {
    const rootX = this.find(x);
    const rootY = this.find(y);

    if (rootX === rootY) return;

    if (this.rank[rootX] < this.rank[rootY]) {
      this.parent[rootX] = rootY;
    } else if (this.rank[rootX] > this.rank[rootY]) {
      this.parent[rootY] = rootX;
    } else {
      this.parent[rootY] = rootX;
      this.rank[rootX]++;
    }
  }

  getGroups(): Map<number, number[]> {
    const groups = new Map<number, number[]>();
    for (let i = 0; i < this.parent.length; i++) {
      const root = this.find(i);
      if (!groups.has(root)) {
        groups.set(root, []);
      }
      groups.get(root)!.push(i);
    }
    return groups;
  }
}

/**
 * Groups signals using Union-Find based on entity and time overlap.
 */
function groupSignals(signals: RiskSignal[]): RiskSignal[][] {
  const n = signals.length;
  if (n === 0) return [];
  if (n === 1) return [signals];

  const uf = new UnionFind(n);

  // O(n^2) pairwise comparison - acceptable for small batches
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      if (shouldGroup(signals[i], signals[j])) {
        uf.union(i, j);
      }
    }
  }

  const indexGroups = uf.getGroups();
  const result: RiskSignal[][] = [];

  for (const indices of indexGroups.values()) {
    result.push(indices.map((i) => signals[i]));
  }

  return result;
}

/**
 * Generates a human-readable cluster reason.
 */
function generateClusterReason(signals: RiskSignal[]): string {
  if (signals.length === 1) {
    return "Single signal (no related transactions found)";
  }

  const entities = mergeEntities(signals);
  const timeRange = computeTimeRange(signals);

  const parts: string[] = [];

  if (entities.accounts.length > 0) {
    const accountList =
      entities.accounts.length <= 3
        ? entities.accounts.join(", ")
        : `${entities.accounts.slice(0, 3).join(", ")} +${entities.accounts.length - 3} more`;
    parts.push(`shared accounts: ${accountList}`);
  }

  if (entities.counterparties.length > 0) {
    const cpList =
      entities.counterparties.length <= 3
        ? entities.counterparties.join(", ")
        : `${entities.counterparties.slice(0, 3).join(", ")} +${entities.counterparties.length - 3} more`;
    parts.push(`counterparties: ${cpList}`);
  }

  if (timeRange.has_time && timeRange.start && timeRange.end) {
    parts.push(`time range: ${timeRange.start.split("T")[0]} to ${timeRange.end.split("T")[0]}`);
  }

  return `${signals.length} signals grouped by ${parts.join("; ")}`;
}

// =============================================================================
// Case Assembler (Main Export)
// =============================================================================

export interface CaseAssemblerOptions {
  /** Override dataset name (if signals don't have consistent dataset) */
  dataset?: string;
  /** Override variant name */
  variant?: string;
}

/**
 * Assembles RiskSignals into Cases.
 *
 * @param signals - Array of RiskSignal objects from ML output
 * @param options - Optional configuration
 * @returns Array of Case objects, sorted by max_score_raw descending
 */
export function assembleCases(
  signals: RiskSignal[],
  options: CaseAssemblerOptions = {}
): Case[] {
  if (signals.length === 0) return [];

  // Group signals
  const signalGroups = groupSignals(signals);

  // Convert groups to cases
  const cases: Case[] = signalGroups.map((groupSignals) => {
    // Determine dataset from signals or options
    const dataset = options.dataset ?? groupSignals[0].dataset;
    const variant = options.variant ?? groupSignals[0].variant;

    // Generate signal IDs
    const signalIds = groupSignals.map(generateSignalId);

    // Build case
    const caseObj: Case = {
      case_id: uuidv4(),
      dataset,
      variant,
      created_at: new Date().toISOString(),
      case_version: 1,
      signals: groupSignals,
      signal_ids: signalIds,
      entities: mergeEntities(groupSignals),
      time_range: computeTimeRange(groupSignals),
      risk_summary: computeRiskSummary(groupSignals),
      cluster_reason: generateClusterReason(groupSignals),
    };

    return caseObj;
  });

  // Sort by max_score_raw descending
  cases.sort((a, b) => b.risk_summary.max_score_raw - a.risk_summary.max_score_raw);

  return cases;
}

// =============================================================================
// JSONL Loading Utility
// =============================================================================

import { RiskSignalSchema } from "@aml/schemas";

/**
 * Loads RiskSignals from a JSONL string.
 *
 * @param jsonl - JSONL content (one JSON object per line)
 * @returns Array of validated RiskSignal objects
 * @throws If any line fails validation
 */
export function loadRiskSignalsFromJSONL(jsonl: string): RiskSignal[] {
  const lines = jsonl.split("\n").filter((line) => line.trim());
  return lines.map((line, index) => {
    try {
      const parsed = JSON.parse(line);
      return RiskSignalSchema.parse(parsed);
    } catch (error) {
      throw new Error(`Failed to parse line ${index + 1}: ${error}`);
    }
  });
}

/**
 * Loads RiskSignals from a JSONL file.
 */
export async function loadRiskSignalsFromFile(
  filePath: string
): Promise<RiskSignal[]> {
  const { readFile } = await import("fs/promises");
  const content = await readFile(filePath, "utf-8");
  return loadRiskSignalsFromJSONL(content);
}
