"""Path utilities for consistent directory resolution across the monorepo.

These functions find the monorepo root by walking upward from the current
working directory, then derive standard data paths from there. This allows
the CLI to work identically whether invoked from:
- The monorepo root: /path/to/co-investigator-aml/
- The aml-ml service: /path/to/co-investigator-aml/services/aml-ml/
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional


class RepoRootNotFoundError(Exception):
    """Raised when the monorepo root cannot be found."""

    pass


@lru_cache(maxsize=1)
def get_repo_root() -> Path:
    """Find the monorepo root by walking upward from cwd.

    Looks for either:
    - pnpm-workspace.yaml (pnpm monorepo marker), or
    - package.json + pnpm-lock.yaml together

    Returns:
        Path to the monorepo root directory.

    Raises:
        RepoRootNotFoundError: If no monorepo root is found.
    """
    current = Path.cwd().resolve()

    # Walk upward through parent directories
    for directory in [current] + list(current.parents):
        # Check for pnpm-workspace.yaml (primary marker)
        if (directory / "pnpm-workspace.yaml").exists():
            return directory

        # Check for package.json + pnpm-lock.yaml together
        if (directory / "package.json").exists() and (directory / "pnpm-lock.yaml").exists():
            return directory

    raise RepoRootNotFoundError(
        f"Could not find monorepo root from {current}. "
        "Looking for pnpm-workspace.yaml or (package.json + pnpm-lock.yaml). "
        "Make sure you're running from within the co-investigator-aml repository."
    )


def get_repo_root_or_none() -> Optional[Path]:
    """Find the monorepo root, returning None if not found.

    Use this for graceful fallback when running outside the repo.

    Returns:
        Path to the monorepo root, or None if not found.
    """
    try:
        return get_repo_root()
    except RepoRootNotFoundError:
        return None


def get_data_root() -> Path:
    """Get the root data directory.

    Returns:
        Path to <repo_root>/data/
    """
    return get_repo_root() / "data"


def get_datasets_root() -> Path:
    """Get the datasets directory.

    Returns:
        Path to <repo_root>/data/datasets/
    """
    return get_data_root() / "datasets"


def get_experiments_root() -> Path:
    """Get the experiments output directory.

    Returns:
        Path to <repo_root>/data/experiments/
    """
    return get_data_root() / "experiments"


def get_models_root() -> Path:
    """Get the models directory.

    Returns:
        Path to <repo_root>/data/models/
    """
    return get_data_root() / "models"


def get_checkpoints_root() -> Path:
    """Get the model checkpoints directory.

    Returns:
        Path to <repo_root>/data/models/checkpoints/
    """
    return get_models_root() / "checkpoints"


def get_exported_models_root() -> Path:
    """Get the exported models directory.

    Returns:
        Path to <repo_root>/data/models/exported/
    """
    return get_models_root() / "exported"


def ensure_data_dirs() -> None:
    """Create standard data directories if they don't exist."""
    dirs = [
        get_data_root(),
        get_datasets_root(),
        get_experiments_root(),
        get_models_root(),
        get_checkpoints_root(),
        get_exported_models_root(),
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def print_paths() -> None:
    """Print all resolved paths for debugging."""
    try:
        repo_root = get_repo_root()
        checkpoints_root = get_checkpoints_root()

        print("=" * 60)
        print("AML-ML Resolved Paths")
        print("=" * 60)
        print()
        print(f"repo_root:        {repo_root}")
        print(f"data_root:        {get_data_root()}")
        print(f"datasets_root:    {get_datasets_root()}")
        print(f"experiments_root: {get_experiments_root()}")
        print(f"models_root:      {get_models_root()}")
        print(f"checkpoints_root: {checkpoints_root}")
        print(f"exported_root:    {get_exported_models_root()}")
        print()
        print("=" * 60)
        print("Shell Commands to Verify Checkpoints")
        print("=" * 60)
        print()
        print("# List all checkpoint directories:")
        print(f"ls -la \"{checkpoints_root}\"")
        print()
        print("# List SAML-D GraphSAGE checkpoints:")
        print(f"ls -la \"{checkpoints_root}/saml-d/graphsage/\"")
        print()
        print("# List a specific run (e.g., run_id=4058765e):")
        print(f"ls -la \"{checkpoints_root}/saml-d/graphsage/4058765e/\"")
        print()
        print("# View run configuration:")
        print(f"cat \"{checkpoints_root}/saml-d/graphsage/4058765e/run_config.json\"")
        print()

    except RepoRootNotFoundError as e:
        print(f"Error: {e}")
        print()
        print("Make sure you're running from within the co-investigator-aml repository.")
        print("The monorepo root is found by looking for pnpm-workspace.yaml.")
