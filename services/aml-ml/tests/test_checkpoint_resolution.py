"""Tests for checkpoint resolution logic in registry.py."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from aml_ml.inference.registry import (
    resolve_checkpoint,
    CheckpointResolution,
    _find_checkpoint_in_dir,
    _get_run_dirs_by_mtime,
    _list_run_dirs,
)


# ---------------------------------------------------------------------------
# Helper to create mock checkpoint files
# ---------------------------------------------------------------------------


def create_checkpoint(path: Path, **extra_fields):
    """Create a minimal mock checkpoint file."""
    checkpoint = {
        "model_state_dict": {"dummy": torch.tensor([1, 2, 3])},
        "model_type": "graphsage",
        "hidden_dim": 128,
        "num_layers": 2,
        "node_in_dim": 10,
        "edge_in_dim": 5,
        **extra_fields,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return path


# ---------------------------------------------------------------------------
# Tests for resolve_checkpoint
# ---------------------------------------------------------------------------


class TestResolveCheckpoint:
    """Tests for the resolve_checkpoint function."""

    def test_explicit_run_id_with_best_pt(self):
        """Explicit run_id should find best.pt in that run directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create run directory with best.pt
            run_dir = root / "saml-d" / "graphsage" / "abc12345"
            create_checkpoint(run_dir / "best.pt")

            result = resolve_checkpoint(
                root, "saml-d", "graphsage", run_id="abc12345"
            )

            assert result.path == run_dir / "best.pt"
            assert result.run_id == "abc12345"
            assert result.resolution_method == "run_id_explicit"
            assert result.checkpoint_type == "best"

    def test_explicit_run_id_with_model_last_pt(self):
        """Explicit run_id should fallback to model_last.pt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create run directory with only model_last.pt
            run_dir = root / "saml-d" / "graphsage" / "abc12345"
            create_checkpoint(run_dir / "model_last.pt")

            result = resolve_checkpoint(
                root, "saml-d", "graphsage", run_id="abc12345"
            )

            assert result.path == run_dir / "model_last.pt"
            assert result.run_id == "abc12345"
            assert result.resolution_method == "run_id_explicit"
            assert result.checkpoint_type == "last"

    def test_explicit_run_id_not_found_raises(self):
        """Explicit run_id that doesn't exist should raise FileNotFoundError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create run directory structure but no matching run_id
            (root / "saml-d" / "graphsage").mkdir(parents=True)

            with pytest.raises(FileNotFoundError, match="Run directory not found"):
                resolve_checkpoint(
                    root, "saml-d", "graphsage", run_id="nonexistent"
                )

    def test_legacy_alias_preferred_over_run_dirs(self):
        """Legacy flat alias should be used when present (for backward compat)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create both legacy alias and run directory
            legacy_path = root / "saml-d" / "graphsage_best.pt"
            create_checkpoint(legacy_path)

            run_dir = root / "saml-d" / "graphsage" / "abc12345"
            create_checkpoint(run_dir / "best.pt")

            result = resolve_checkpoint(root, "saml-d", "graphsage")

            assert result.path == legacy_path
            assert result.run_id is None
            assert result.resolution_method == "legacy_alias"
            assert result.checkpoint_type == "best"

    def test_newest_run_dir_selected(self):
        """Without legacy alias, newest run directory should be selected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create two run directories with different mtimes
            old_run = root / "saml-d" / "graphsage" / "old_run"
            create_checkpoint(old_run / "best.pt")

            import time
            time.sleep(0.01)  # Ensure different mtimes

            new_run = root / "saml-d" / "graphsage" / "new_run"
            create_checkpoint(new_run / "best.pt")

            result = resolve_checkpoint(root, "saml-d", "graphsage")

            assert result.path == new_run / "best.pt"
            assert result.run_id == "new_run"
            assert result.resolution_method == "run_id_latest"

    def test_best_pt_preferred_over_model_last_pt(self):
        """Within a run directory, best.pt should be preferred over model_last.pt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            run_dir = root / "saml-d" / "graphsage" / "abc12345"
            create_checkpoint(run_dir / "model_last.pt")
            create_checkpoint(run_dir / "best.pt")

            result = resolve_checkpoint(root, "saml-d", "graphsage")

            assert result.path == run_dir / "best.pt"
            assert result.checkpoint_type == "best"

    def test_fallback_to_model_last_pt(self):
        """Should fallback to model_last.pt when no best.pt exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            run_dir = root / "saml-d" / "graphsage" / "abc12345"
            create_checkpoint(run_dir / "model_last.pt")

            result = resolve_checkpoint(root, "saml-d", "graphsage")

            assert result.path == run_dir / "model_last.pt"
            assert result.resolution_method == "run_id_fallback"
            assert result.checkpoint_type == "last"

    def test_no_checkpoint_found_raises(self):
        """Should raise FileNotFoundError when no checkpoint exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create empty directory structure
            (root / "saml-d" / "graphsage").mkdir(parents=True)

            with pytest.raises(FileNotFoundError, match="GNN checkpoint not found"):
                resolve_checkpoint(root, "saml-d", "graphsage")

    def test_amlworld_variant_path(self):
        """AMLWorld with variant should use variant in path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # Create checkpoint with variant path
            ckpt_path = root / "amlworld" / "HI-Small" / "graphsage_best.pt"
            create_checkpoint(ckpt_path)

            result = resolve_checkpoint(
                root, "amlworld", "graphsage", variant="HI-Small"
            )

            assert result.path == ckpt_path


# ---------------------------------------------------------------------------
# Tests for helper functions
# ---------------------------------------------------------------------------


class TestFindCheckpointInDir:
    """Tests for _find_checkpoint_in_dir helper."""

    def test_finds_best_pt(self):
        """Should find best.pt when present."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            create_checkpoint(run_dir / "best.pt")

            result = _find_checkpoint_in_dir(run_dir)
            assert result == run_dir / "best.pt"

    def test_finds_model_last_pt(self):
        """Should find model_last.pt when best.pt absent."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            create_checkpoint(run_dir / "model_last.pt")

            result = _find_checkpoint_in_dir(run_dir)
            assert result == run_dir / "model_last.pt"

    def test_prefers_best_over_last(self):
        """Should prefer best.pt over model_last.pt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            create_checkpoint(run_dir / "model_last.pt")
            create_checkpoint(run_dir / "best.pt")

            result = _find_checkpoint_in_dir(run_dir)
            assert result == run_dir / "best.pt"

    def test_empty_dir_returns_none(self):
        """Should return None for empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)

            result = _find_checkpoint_in_dir(run_dir)
            assert result is None


class TestGetRunDirsByMtime:
    """Tests for _get_run_dirs_by_mtime helper."""

    def test_sorts_by_newest_first(self):
        """Should return directories sorted by mtime, newest first."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir)

            # Create directories with different mtimes
            old_dir = runs_dir / "old_run"
            old_dir.mkdir()
            create_checkpoint(old_dir / "best.pt")

            import time
            time.sleep(0.01)

            new_dir = runs_dir / "new_run"
            new_dir.mkdir()
            create_checkpoint(new_dir / "best.pt")

            result = _get_run_dirs_by_mtime(runs_dir)

            assert len(result) == 2
            assert result[0][0] == new_dir
            assert result[1][0] == old_dir

    def test_ignores_files(self):
        """Should only return directories, not files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir)

            # Create a directory
            run_dir = runs_dir / "run1"
            run_dir.mkdir()
            create_checkpoint(run_dir / "best.pt")

            # Create a file (not a directory)
            (runs_dir / "some_file.txt").write_text("not a directory")

            result = _get_run_dirs_by_mtime(runs_dir)

            assert len(result) == 1
            assert result[0][0] == run_dir

    def test_ignores_hidden_dirs(self):
        """Should ignore directories starting with underscore."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir)

            # Create a normal run directory
            run_dir = runs_dir / "run1"
            run_dir.mkdir()
            create_checkpoint(run_dir / "best.pt")

            # Create a hidden directory (starts with _)
            hidden_dir = runs_dir / "_hidden"
            hidden_dir.mkdir()
            create_checkpoint(hidden_dir / "best.pt")

            result = _get_run_dirs_by_mtime(runs_dir)

            assert len(result) == 1
            assert result[0][0] == run_dir


class TestListRunDirs:
    """Tests for _list_run_dirs helper."""

    def test_lists_run_directories(self):
        """Should list all run directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir)

            (runs_dir / "run1").mkdir()
            (runs_dir / "run2").mkdir()
            (runs_dir / "run3").mkdir()

            result = _list_run_dirs(runs_dir)

            assert set(result) == {"run1", "run2", "run3"}

    def test_empty_dir_returns_empty_list(self):
        """Should return empty list for empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runs_dir = Path(tmpdir)

            result = _list_run_dirs(runs_dir)

            assert result == []

    def test_nonexistent_dir_returns_empty_list(self):
        """Should return empty list for nonexistent directory."""
        result = _list_run_dirs(Path("/nonexistent/path"))
        assert result == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
