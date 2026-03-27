#!/usr/bin/env python3
"""Smoke test for the /v1/risk-signals endpoint.

Usage:
    # Start the server first:
    python main.py serve --port 4004

    # Run smoke test:
    python scripts/smoke_risk_signals.py

    # Or with different base URL:
    python scripts/smoke_risk_signals.py --base-url http://localhost:8080
"""

import argparse
import json
import sys
import time
from typing import Any, Dict

import httpx


def test_health(client: httpx.Client) -> bool:
    """Test health endpoint."""
    print("Testing /health...")
    try:
        resp = client.get("/health")
        resp.raise_for_status()
        data = resp.json()
        print(f"  OK: {data}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_list_models(client: httpx.Client, dataset: str = "amlsim") -> bool:
    """Test /v1/models endpoint."""
    print(f"Testing /v1/models?dataset={dataset}...")
    try:
        resp = client.get("/v1/models", params={"dataset": dataset})
        resp.raise_for_status()
        data = resp.json()
        print(f"  Available: {data['available']}")
        print(f"  Default: {data['default']}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_risk_signals_ranking(client: httpx.Client, dataset: str = "amlsim") -> bool:
    """Test ranking-only (no policy) risk signals."""
    print(f"Testing /v1/risk-signals (ranking only) on {dataset}...")
    try:
        resp = client.post(
            "/v1/risk-signals",
            json={
                "dataset": dataset,
                "split": "test",
                "limit": 10,
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        print(f"  Model version: {data['model_version']}")
        print(f"  Signals returned: {len(data['signals'])}")
        if data['batch_stats']:
            print(f"  Score range: [{data['batch_stats']['score_min']:.4f}, {data['batch_stats']['score_max']:.4f}]")
        if data['signals']:
            sig = data['signals'][0]
            print(f"  Top signal: {sig['subject_id']} (score={sig['score_raw']:.4f})")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_risk_signals_top_k(client: httpx.Client, dataset: str = "amlsim", k: int = 50) -> bool:
    """Test top-K alerting policy."""
    print(f"Testing /v1/risk-signals (top_k, k={k}) on {dataset}...")
    try:
        resp = client.post(
            "/v1/risk-signals",
            json={
                "dataset": dataset,
                "split": "test",
                "policy_type": "top_k",
                "policy_params": {"k": k},
                "limit": 10,
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        print(f"  Signals returned: {len(data['signals'])}")
        print(f"  Alerts: {data['batch_stats']['total_alerts']}")
        if data['signals']:
            sig = data['signals'][0]
            print(f"  Top signal: decision={sig.get('decision')}, score={sig['score_raw']:.4f}")
            if sig.get('alert_policy'):
                print(f"  Policy: {sig['alert_policy']}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def test_risk_signals_threshold(client: httpx.Client, dataset: str = "amlsim", threshold: float = 0.5) -> bool:
    """Test threshold alerting policy."""
    print(f"Testing /v1/risk-signals (threshold={threshold}) on {dataset}...")
    try:
        resp = client.post(
            "/v1/risk-signals",
            json={
                "dataset": dataset,
                "split": "test",
                "policy_type": "threshold",
                "policy_params": {"threshold": threshold},
                "limit": 20,
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        print(f"  Signals returned: {len(data['signals'])}")
        print(f"  Alerts: {data['batch_stats']['total_alerts']}")
        if data['signals']:
            scores = [s['score_raw'] for s in data['signals']]
            print(f"  All scores >= {threshold}: {all(s >= threshold for s in scores)}")
        return True
    except Exception as e:
        print(f"  FAILED: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Smoke test for /v1/risk-signals")
    parser.add_argument("--base-url", default="http://127.0.0.1:4004", help="Base URL of the API")
    parser.add_argument("--dataset", default="amlsim", help="Dataset to test")
    args = parser.parse_args()

    print(f"=" * 60)
    print(f"Smoke Test: AML-ML Risk Signals API")
    print(f"Base URL: {args.base_url}")
    print(f"Dataset: {args.dataset}")
    print(f"=" * 60)
    print()

    client = httpx.Client(base_url=args.base_url, timeout=30.0)

    results = []

    # Run tests
    results.append(("health", test_health(client)))
    results.append(("list_models", test_list_models(client, args.dataset)))
    results.append(("risk_signals_ranking", test_risk_signals_ranking(client, args.dataset)))
    results.append(("risk_signals_top_k", test_risk_signals_top_k(client, args.dataset)))
    results.append(("risk_signals_threshold", test_risk_signals_threshold(client, args.dataset)))

    # Summary
    print()
    print(f"=" * 60)
    print("SUMMARY")
    print(f"=" * 60)
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status}")
    print()
    print(f"Passed: {passed}/{total}")

    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
