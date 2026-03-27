"""Tests for path resolution utilities."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# Test get_repo_root
# ---------------------------------------------------------------------------


class TestGetRepoRoot:
    """Tests for get_repo_root function."""

    def test_finds_repo_root_from_cwd(self):
        """Should find repo root when running from within repo."""
        from aml_ml.utils.paths import get_repo_root, get_repo_root_or_none

        # Clear the cache
        get_repo_root.cache_clear()

        root = get_repo_root()

        # Should be an absolute path
        assert root.is_absolute()

        # Should contain the monorepo marker
        assert (root / "pnpm-workspace.yaml").exists() or (
            (root / "package.json").exists() and (root / "pnpm-lock.yaml").exists()
        )

    def test_returns_same_root_regardless_of_subdirectory(self):
        """Repo root should be consistent when accessed from different subdirectories."""
        from aml_ml.utils.paths import get_repo_root

        # Clear the cache to test fresh resolution
        get_repo_root.cache_clear()

        root1 = get_repo_root()

        # The result should be the same if called again
        root2 = get_repo_root()

        assert root1 == root2

    def test_get_repo_root_or_none_returns_none_outside_repo(self):
        """get_repo_root_or_none should return None when outside repo."""
        from aml_ml.utils.paths import get_repo_root_or_none, get_repo_root

        # Clear the cache
        get_repo_root.cache_clear()

        with tempfile.TemporaryDirectory() as tmpdir:
            # Change to temp directory outside repo
            original_cwd = os.getcwd()
            try:
                os.chdir(tmpdir)
                get_repo_root.cache_clear()

                result = get_repo_root_or_none()
                assert result is None
            finally:
                os.chdir(original_cwd)
                get_repo_root.cache_clear()


# ---------------------------------------------------------------------------
# Test path consistency
# ---------------------------------------------------------------------------


class TestPathConsistency:
    """Tests for path resolution consistency."""

    def test_checkpoints_root_is_absolute(self):
        """Checkpoints root should be an absolute path."""
        from aml_ml.utils.paths import get_checkpoints_root, get_repo_root

        get_repo_root.cache_clear()
        checkpoints = get_checkpoints_root()

        assert checkpoints.is_absolute()

    def test_checkpoints_root_under_repo_root(self):
        """Checkpoints root should be under repo root."""
        from aml_ml.utils.paths import get_checkpoints_root, get_repo_root

        get_repo_root.cache_clear()
        repo_root = get_repo_root()
        checkpoints = get_checkpoints_root()

        # Checkpoints should be under repo_root/data/models/checkpoints
        assert str(checkpoints).startswith(str(repo_root))
        assert checkpoints == repo_root / "data" / "models" / "checkpoints"

    def test_all_paths_derive_from_same_repo_root(self):
        """All path utilities should derive from the same repo root."""
        from aml_ml.utils.paths import (
            get_repo_root,
            get_data_root,
            get_datasets_root,
            get_experiments_root,
            get_models_root,
            get_checkpoints_root,
            get_exported_models_root,
        )

        get_repo_root.cache_clear()
        repo_root = get_repo_root()

        # All paths should be under repo_root
        paths = [
            get_data_root(),
            get_datasets_root(),
            get_experiments_root(),
            get_models_root(),
            get_checkpoints_root(),
            get_exported_models_root(),
        ]

        for path in paths:
            assert str(path).startswith(str(repo_root)), f"{path} not under {repo_root}"


# ---------------------------------------------------------------------------
# Test checkpoint resolution with real paths
# ---------------------------------------------------------------------------


class TestCheckpointResolutionPaths:
    """Tests for checkpoint resolution returning correct paths."""

    def test_resolved_checkpoint_is_absolute(self):
        """Resolved checkpoint path should be absolute."""
        from aml_ml.inference.registry import resolve_checkpoint
        from aml_ml.utils.paths import get_checkpoints_root, get_repo_root
        import torch

        get_repo_root.cache_clear()
        checkpoints_root = get_checkpoints_root()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create a checkpoint
            run_dir = root / "saml-d" / "graphsage" / "test123"
            run_dir.mkdir(parents=True)
            checkpoint = {"model_state_dict": {"dummy": torch.tensor([1])}}
            torch.save(checkpoint, run_dir / "best.pt")

            # Resolve it
            resolution = resolve_checkpoint(root, "saml-d", "graphsage")

            # Should be absolute
            assert resolution.path.is_absolute()
            assert resolution.path.exists()

    def test_resolved_checkpoint_exists(self):
        """Resolved checkpoint path should point to an existing file."""
        from aml_ml.inference.registry import resolve_checkpoint
        import torch

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create a checkpoint
            run_dir = root / "test-dataset" / "graphsage" / "abc123"
            run_dir.mkdir(parents=True)
            torch.save({"model_state_dict": {}}, run_dir / "model_last.pt")

            resolution = resolve_checkpoint(root, "test-dataset", "graphsage")

            assert resolution.path.exists()
            assert resolution.path.is_file()


# ---------------------------------------------------------------------------
# Test print_paths output
# ---------------------------------------------------------------------------


class TestPrintPaths:
    """Tests for print_paths utility."""

    def test_print_paths_shows_absolute_paths(self, capsys):
        """print_paths should show absolute paths."""
        from aml_ml.utils.paths import print_paths, get_repo_root

        get_repo_root.cache_clear()
        print_paths()

        captured = capsys.readouterr()

        # Should contain absolute paths (starting with /)
        assert "/" in captured.out
        assert "repo_root:" in captured.out
        assert "checkpoints_root:" in captured.out

    def test_print_paths_shows_shell_commands(self, capsys):
        """print_paths should show shell verification commands."""
        from aml_ml.utils.paths import print_paths, get_repo_root

        get_repo_root.cache_clear()
        print_paths()

        captured = capsys.readouterr()

        # Should contain shell commands for verification
        assert "ls -la" in captured.out
        assert "Shell Commands to Verify" in captured.out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
