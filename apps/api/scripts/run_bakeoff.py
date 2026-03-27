#!/usr/bin/env python3
"""
OpenAI Bakeoff Evaluation Script

Drafts SARs for top 5 cases from each dataset using OpenAI with strict mode.
Stops on first failure. Records metrics and outputs eval artifacts.
"""

import json
import time
import subprocess
import sys
from datetime import datetime
from pathlib import Path

API_BASE = "http://localhost:3001"

# Top 5 cases per dataset (from previous query)
SAML_D_CASES = [
    "1d8f28d6-c924-4cfc-add3-8f699e3cbfe5",
    "f7e6d86c-987e-4099-976b-013c3d55c97e",
    "075ea2c4-3856-47b0-80ac-73b3b7b1331f",
    "b89a95c5-5ecf-4235-86af-f5555eb31e30",
    "3ffe8ba6-c624-4a85-adc3-b97ea7c4f1a9",
]

AMLWORLD_CASES = [
    "f085dca8-5868-4400-b3d9-f5635138875b",
    "92513d47-a810-44c7-83bc-2b4d463f872f",
    "2b33b5ba-602b-4522-a930-2f45c0987c8b",
    "17dcb176-9bdd-457a-8c6b-b31cbb0ebf52",
    "cf382014-2697-4ada-afa5-618a40e2f0a7",
]

def draft_sar(case_id: str) -> dict:
    """Call the draft-sar endpoint and return the response."""
    start = time.time()
    result = subprocess.run(
        ["curl", "-s", "-X", "POST", f"{API_BASE}/cases/{case_id}/draft-sar"],
        capture_output=True,
        text=True,
    )
    latency_ms = (time.time() - start) * 1000

    try:
        data = json.loads(result.stdout)
        data["_latency_ms"] = latency_ms
        return data
    except json.JSONDecodeError:
        return {"error": result.stdout, "_latency_ms": latency_ms}

def main():
    results = []
    failed = False

    all_cases = [("saml-d", c) for c in SAML_D_CASES] + [("amlworld", c) for c in AMLWORLD_CASES]

    print(f"Starting bakeoff: {len(all_cases)} cases")
    print(f"Strict mode: ON")
    print("-" * 60)

    for i, (dataset, case_id) in enumerate(all_cases, 1):
        print(f"\n[{i}/10] Drafting {dataset} case: {case_id[:8]}...")

        response = draft_sar(case_id)

        if "error" in response:
            print(f"  ERROR: {response['error']}")
            results.append({
                "dataset": dataset,
                "case_id": case_id,
                "error": response["error"],
                "latency_ms": response["_latency_ms"],
            })
            failed = True
            break

        draft = response.get("draft", {})
        verifier = response.get("verifier", {})
        usage = response.get("usage", {})

        record = {
            "dataset": dataset,
            "case_id": case_id,
            "draft_id": draft.get("draft_id"),
            "model": draft.get("model_id"),
            "verifier_pass": verifier.get("pass"),
            "verifier_score": verifier.get("score"),
            "issues_count": len(verifier.get("issues", [])),
            "issues": verifier.get("issues", []),
            "tokens_used": usage.get("total_tokens"),
            "latency_ms": response["_latency_ms"],
            "valid_refs": verifier.get("stats", {}).get("valid_refs"),
            "total_refs": verifier.get("stats", {}).get("total_refs_checked"),
        }
        results.append(record)

        status = "✓ PASS" if verifier.get("pass") else "✗ FAIL"
        print(f"  {status} | score: {verifier.get('score', 0):.2f} | issues: {record['issues_count']} | tokens: {record['tokens_used']} | {record['latency_ms']:.0f}ms")

        if not verifier.get("pass"):
            print(f"\n  STRICT FAILURE - stopping bakeoff")
            print(f"  Issues: {json.dumps(verifier.get('issues', []), indent=2)}")
            print(f"  Persisted files:")
            print(f"    - apps/api/data/cases/{case_id}/case.json")
            print(f"    - apps/api/data/cases/{case_id}/drafts/{draft.get('draft_id')}.json")
            print(f"    - apps/api/data/cases/{case_id}/verifier/{draft.get('draft_id')}.json")
            failed = True
            break

    print("\n" + "=" * 60)

    # Calculate aggregates
    passed = [r for r in results if r.get("verifier_pass")]
    total = len(results)
    pass_rate = len(passed) / total if total > 0 else 0

    avg_tokens = sum(r.get("tokens_used", 0) or 0 for r in results) / total if total > 0 else 0
    avg_latency = sum(r.get("latency_ms", 0) for r in results) / total if total > 0 else 0
    avg_issues = sum(r.get("issues_count", 0) for r in results) / total if total > 0 else 0

    # Per-dataset breakdown
    saml_d_results = [r for r in results if r.get("dataset") == "saml-d"]
    amlworld_results = [r for r in results if r.get("dataset") == "amlworld"]

    aggregates = {
        "pass_rate": pass_rate,
        "passed": len(passed),
        "failed": total - len(passed),
        "total": total,
        "avg_tokens_used": avg_tokens,
        "avg_latency_ms": avg_latency,
        "avg_issues_count": avg_issues,
        "by_dataset": {
            "saml-d": {
                "total": len(saml_d_results),
                "passed": len([r for r in saml_d_results if r.get("verifier_pass")]),
            },
            "amlworld": {
                "total": len(amlworld_results),
                "passed": len([r for r in amlworld_results if r.get("verifier_pass")]),
            },
        },
    }

    print(f"Pass rate: {pass_rate:.0%} ({len(passed)}/{total})")
    print(f"Avg tokens: {avg_tokens:.0f}")
    print(f"Avg latency: {avg_latency:.0f}ms")
    print(f"Avg issues: {avg_issues:.1f}")

    # Get git commit
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, cwd=Path(__file__).parent.parent.parent.parent
        ).stdout.strip()
    except:
        git_commit = "unknown"

    # Build full report
    report = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": git_commit,
        "node_version": "v22.11.0",
        "pnpm_version": "9.12.3",
        "llm_provider": "openai",
        "model": results[0].get("model") if results else "unknown",
        "token_cap": 1200,
        "strict_mode": True,
        "input_jsonl_paths": {
            "saml-d": "services/aml-ml/data/experiments/saml-d/gnn/graphsage/4058765e/risk_signals_top100.jsonl",
            "amlworld": "services/aml-ml/data/experiments/amlworld/LI-Small/gnn/gin/risk_signals_top100.jsonl",
        },
        "input_line_counts": {
            "saml-d": 100,
            "amlworld": 100,
        },
        "drafts": results,
        "aggregates": aggregates,
    }

    # Write JSON artifact
    eval_dir = Path(__file__).parent.parent / "data" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    json_path = eval_dir / "openai_bakeoff_2026-02-02.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote: {json_path}")

    # Write markdown artifact
    md_path = eval_dir / "openai_bakeoff_2026-02-02.md"
    with open(md_path, "w") as f:
        f.write("# OpenAI Bakeoff Evaluation Results\n\n")
        f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"**Git Commit:** `{git_commit}`\n")
        f.write(f"**Model:** {results[0].get('model') if results else 'unknown'}\n")
        f.write(f"**Strict Mode:** ON\n")
        f.write(f"**Token Cap:** 1200\n\n")

        f.write("## Summary\n\n")
        f.write(f"Evaluated {total} cases (5 SAML-D + 5 AMLworld) using OpenAI with strict verification mode. ")
        if pass_rate == 1.0:
            f.write(f"All {total} drafts passed verification with machine-checkable evidence grounding.\n\n")
        else:
            f.write(f"{len(passed)}/{total} drafts passed verification ({pass_rate:.0%}).\n\n")

        f.write("## Results Table\n\n")
        f.write("| # | Dataset | Case ID | Pass | Score | Issues | Tokens | Latency |\n")
        f.write("|---|---------|---------|------|-------|--------|--------|--------|\n")
        for i, r in enumerate(results, 1):
            case_short = r.get("case_id", "")[:8]
            pass_str = "✓" if r.get("verifier_pass") else "✗"
            score = r.get("verifier_score", 0) or 0
            issues = r.get("issues_count", 0)
            tokens = r.get("tokens_used", 0) or 0
            latency = r.get("latency_ms", 0)
            f.write(f"| {i} | {r.get('dataset')} | `{case_short}...` | {pass_str} | {score:.2f} | {issues} | {tokens} | {latency:.0f}ms |\n")

        f.write("\n## Aggregate Statistics\n\n")
        f.write(f"- **Pass Rate:** {pass_rate:.0%} ({len(passed)}/{total})\n")
        f.write(f"- **Avg Tokens:** {avg_tokens:.0f}\n")
        f.write(f"- **Avg Latency:** {avg_latency:.0f}ms ({avg_latency/1000:.1f}s)\n")
        f.write(f"- **Avg Issues:** {avg_issues:.1f}\n\n")

        f.write("### By Dataset\n\n")
        f.write(f"- **SAML-D:** {aggregates['by_dataset']['saml-d']['passed']}/{aggregates['by_dataset']['saml-d']['total']} passed\n")
        f.write(f"- **AMLworld:** {aggregates['by_dataset']['amlworld']['passed']}/{aggregates['by_dataset']['amlworld']['total']} passed\n")

    print(f"Wrote: {md_path}")

    return 0 if not failed else 1

if __name__ == "__main__":
    sys.exit(main())
