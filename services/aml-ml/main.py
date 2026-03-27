#!/usr/bin/env python3
"""
AML-ML: Anti-Money Laundering Machine Learning Service

Thin CLI entrypoint. For full usage, see:
    python -m aml_ml --help

Or after installation:
    aml-ml --help

Quick commands:
    # Prepare datasets
    python main.py prepare --dataset saml-d

    # Train a model
    python main.py train --dataset saml-d --model random_forest

    # Start the API server
    python main.py serve --port 4004

    # Summarize experiments
    python main.py summarize
"""

import sys
from pathlib import Path

# Add src to path for direct execution
sys.path.insert(0, str(Path(__file__).parent / "src"))

if __name__ == "__main__":
    from aml_ml.cli import main
    sys.exit(main())
