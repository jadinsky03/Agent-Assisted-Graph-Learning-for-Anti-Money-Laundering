#!/usr/bin/env python3
"""Smoke test for offline inference JSONL output.

This script validates that:
1. The `infer` command runs successfully
2. The output JSONL is valid
3. Each line parses as a valid RiskSignal

Usage:
    python scripts/smoke_infer_jsonl.py --dataset amlworld --variant LI-Small
    python scripts/smoke_infer_jsonl.py --dataset amlsim
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def run_smoke_test(
    dataset: str,
    variant: str | None = None,
    model: str | None = None,
    limit: int = 10,
) -> int:
    """Run smoke test for infer command.

    Args:
        dataset: Dataset to test
        variant: AMLWorld variant (optional)
        model: Model type (optional)
        limit: Number of signals to generate

    Returns:
        0 on success, 1 on failure
    """
    print(f"\n{'='*60}")
    print(f"SMOKE TEST: Offline Inference JSONL")
    print(f"{'='*60}")
    print(f"Dataset: {dataset}")
    print(f"Variant: {variant or 'default'}")
    print(f"Model: {model or 'auto'}")
    print(f"Limit: {limit}")

    # Create temp file for output
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        output_path = Path(f.name)

    try:
        # Build command
        cmd = [
            sys.executable, "main.py", "infer",
            "--dataset", dataset,
            "--limit", str(limit),
            "--out", str(output_path),
        ]
        if variant:
            cmd.extend(["--variant", variant])
        if model:
            cmd.extend(["--model", model])

        print(f"\n[1/3] Running infer command...")
        print(f"      Command: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,
        )

        if result.returncode != 0:
            print(f"\n[FAIL] Infer command failed!")
            print(f"STDOUT:\n{result.stdout}")
            print(f"STDERR:\n{result.stderr}")
            return 1

        print(f"      [OK] Command completed successfully")

        # Check output file exists
        print(f"\n[2/3] Checking output file...")
        if not output_path.exists():
            print(f"      [FAIL] Output file not found: {output_path}")
            return 1

        file_size = output_path.stat().st_size
        print(f"      File: {output_path}")
        print(f"      Size: {file_size:,} bytes")

        if file_size == 0:
            print(f"      [FAIL] Output file is empty")
            return 1

        print(f"      [OK] Output file exists")

        # Validate JSONL
        print(f"\n[3/3] Validating JSONL...")

        # Import here to avoid import errors if running from wrong directory
        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        from aml_ml.schemas.risk_signal import RiskSignal

        valid_count = 0
        errors = []

        with open(output_path) as f:
            for i, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    signal = RiskSignal.model_validate(data)
                    valid_count += 1

                    # Print first signal as example
                    if valid_count == 1:
                        print(f"\n      Example signal (line 1):")
                        print(f"        subject_id: {signal.subject_id}")
                        print(f"        model_name: {signal.model_name}")
                        print(f"        score_raw: {signal.score_raw:.4f}")
                        print(f"        decision: {signal.decision or 'None (ranking only)'}")

                except json.JSONDecodeError as e:
                    errors.append(f"Line {i}: JSON error: {e}")
                except Exception as e:
                    errors.append(f"Line {i}: Validation error: {e}")

                if len(errors) >= 5:
                    break

        if errors:
            print(f"\n      [FAIL] Validation errors:")
            for err in errors:
                print(f"        - {err}")
            return 1

        print(f"\n      Valid signals: {valid_count}")
        print(f"      [OK] All signals valid")

        # Print summary
        print(f"\n{'='*60}")
        print(f"SMOKE TEST PASSED")
        print(f"{'='*60}")
        print(f"Output: {output_path}")

        # Show sample JSONL line
        print(f"\nSample JSONL line:")
        with open(output_path) as f:
            first_line = f.readline().strip()
            # Pretty print (truncated)
            data = json.loads(first_line)
            pretty = json.dumps(data, indent=2)
            if len(pretty) > 500:
                pretty = pretty[:500] + "\n  ... (truncated)"
            print(pretty)

        return 0

    finally:
        # Cleanup
        if output_path.exists():
            output_path.unlink()


def main():
    parser = argparse.ArgumentParser(description="Smoke test for offline inference")
    parser.add_argument(
        "--dataset",
        type=str,
        default="amlworld",
        help="Dataset to test (default: amlworld)",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="LI-Small",
        help="AMLWorld variant (default: LI-Small)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model type (default: auto)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of signals to generate (default: 10)",
    )

    args = parser.parse_args()

    # Only pass variant for amlworld
    variant = args.variant if args.dataset == "amlworld" else None

    sys.exit(run_smoke_test(
        dataset=args.dataset,
        variant=variant,
        model=args.model,
        limit=args.limit,
    ))


if __name__ == "__main__":
    main()
