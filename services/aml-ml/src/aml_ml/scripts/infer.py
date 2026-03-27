"""Offline inference script for generating RiskSignal JSONL.

Scores edges from processed graph artifacts and writes RiskSignal objects
to a JSONL file for downstream consumption by agents or demos.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from ..inference import score_split_with_policy, get_registry
from ..utils import get_logger, setup_logging

logger = get_logger(__name__)


def run_infer(
    dataset: str,
    variant: Optional[str] = None,
    model_type: Optional[str] = None,
    run_id: Optional[str] = None,
    split: Literal["test", "val", "train"] = "test",
    output: Optional[Path] = None,
    limit: int = 1000,
    policy_type: Optional[Literal["top_k", "top_quantile", "threshold"]] = None,
    k: Optional[int] = None,
    q: Optional[float] = None,
    threshold: Optional[float] = None,
    batch_size: int = 8192,
    device: Optional[str] = None,
    seed: Optional[int] = None,
) -> int:
    """Run offline inference and write RiskSignal JSONL.

    Args:
        dataset: Dataset name (amlsim, amlworld, saml-d)
        variant: AMLWorld variant (e.g., LI-Small)
        model_type: Model to use (default: best available)
        run_id: Specific run ID to load checkpoint from (optional)
        split: Which split to score (test, val, train)
        output: Output path for JSONL (default: auto-generated)
        limit: Maximum number of signals to write
        policy_type: Alerting policy (top_k, top_quantile, threshold)
        k: For top_k policy
        q: For top_quantile policy (e.g., 0.001 for top 0.1%)
        threshold: For threshold policy
        batch_size: Batch size for scoring
        device: Device to use (cuda, mps, cpu)
        seed: Random seed (for reproducibility if any sampling)

    Returns:
        0 on success, 1 on error
    """
    setup_logging()

    # Validate policy parameters
    if policy_type == "top_k" and k is None:
        logger.error("--k is required for top_k policy")
        return 1
    if policy_type == "top_quantile" and q is None:
        logger.error("--q is required for top_quantile policy")
        return 1
    if policy_type == "threshold" and threshold is None:
        logger.error("--threshold is required for threshold policy")
        return 1

    # Set seed if provided
    if seed is not None:
        import random
        import numpy as np
        import torch
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # Determine output path
    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_label = f"{dataset}_{variant}" if variant else dataset
        policy_label = f"_{policy_type}" if policy_type else ""
        run_label = f"_{run_id}" if run_id else ""
        output = Path(f"risk_signals_{dataset_label}_{split}{policy_label}{run_label}_{timestamp}.jsonl")

    output = Path(output)

    # Initialize registry with device override
    registry = get_registry()
    if device:
        registry.device = device

    logger.info(f"Starting inference: {dataset}/{variant or 'default'} split={split}")
    logger.info(f"Model: {model_type or 'auto'}, Run ID: {run_id or 'auto'}")
    logger.info(f"Policy: {policy_type or 'ranking-only'}")
    logger.info(f"Output: {output}")

    try:
        # Score and generate signals
        signals = score_split_with_policy(
            dataset=dataset,
            split=split,
            model_type=model_type,
            variant=variant,
            run_id=run_id,
            policy_type=policy_type,
            k=k,
            q=q,
            threshold=threshold,
            limit=limit,
            registry=registry,
        )

        # Write JSONL
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w") as f:
            for signal in signals:
                line = signal.model_dump_json(exclude_none=True)
                f.write(line + "\n")

        logger.info(f"Wrote {len(signals)} signals to {output}")

        # Print summary
        if signals:
            scores = [s.score_raw for s in signals]
            alerts = sum(1 for s in signals if s.decision == "alert")
            print(f"\nInference Summary:")
            print(f"  Dataset: {dataset}/{variant or 'default'}")
            print(f"  Split: {split}")
            print(f"  Model: {signals[0].model_name}")
            print(f"  Signals: {len(signals)}")
            print(f"  Alerts: {alerts}")
            print(f"  Score range: [{min(scores):.4f}, {max(scores):.4f}]")
            print(f"  Score mean: {sum(scores)/len(scores):.4f}")
            print(f"  Output: {output}")
        else:
            print("\nNo signals generated.")

        return 0

    except FileNotFoundError as e:
        logger.error(f"Artifact not found: {e}")
        return 1
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


def validate_jsonl(path: Path, max_errors: int = 10) -> int:
    """Validate a RiskSignal JSONL file.

    Args:
        path: Path to JSONL file
        max_errors: Stop after this many errors

    Returns:
        0 if valid, 1 if errors found
    """
    from ..schemas.risk_signal import RiskSignal

    if not path.exists():
        print(f"Error: File not found: {path}")
        return 1

    errors = 0
    valid = 0

    with open(path) as f:
        for i, line in enumerate(f, start= 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                signal = RiskSignal.model_validate(data)
                valid += 1
            except json.JSONDecodeError as e:
                print(f"Line {i}: JSON parse error: {e}")
                errors += 1
            except Exception as e:
                print(f"Line {i}: Validation error: {e}")
                errors += 1

            if errors >= max_errors:
                print(f"Stopped after {max_errors} errors")
                break

    print(f"\nValidation complete: {valid} valid, {errors} errors")
    return 0 if errors == 0 else 1
