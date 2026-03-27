"""Tests for safe resume checkpoint compatibility checking."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from aml_ml.train.minibatch_trainer import (
    build_run_config,
    check_checkpoint_compatible,
    compute_run_id,
    move_checkpoint_aside,
)


class TestBuildRunConfig:
    """Tests for build_run_config function."""

    def test_build_run_config_contains_all_fields(self):
        """run_config should contain all shape and training fields."""
        config = build_run_config(
            model_type="graphsage",
            node_in_dim=16,
            edge_in_dim=8,
            hidden_dim=64,
            num_layers=2,
            dropout=0.3,
            neighbor_sampling=True,
            num_neighbors=[15, 10],
            learning_rate=0.001,
            seed=42,
            edge_batch_size=4096,
            accum_steps=1,
        )

        assert config["model_type"] == "graphsage"
        assert config["node_in_dim"] == 16
        assert config["edge_in_dim"] == 8
        assert config["hidden_dim"] == 64
        assert config["num_layers"] == 2
        assert config["dropout"] == 0.3
        assert config["neighbor_sampling"] is True
        assert config["num_neighbors"] == [15, 10]
        assert config["learning_rate"] == 0.001
        assert config["seed"] == 42
        assert config["edge_batch_size"] == 4096
        assert config["accum_steps"] == 1


class TestComputeRunId:
    """Tests for compute_run_id function."""

    def test_run_id_deterministic(self):
        """Same config should always produce the same run_id."""
        config = {
            "hidden_dim": 64,
            "num_layers": 2,
            "dropout": 0.3,
            "neighbor_sampling": True,
            "num_neighbors": [15, 10],
            "learning_rate": 0.001,
            "seed": 42,
            "edge_batch_size": 4096,
            "accum_steps": 1,
        }

        id1 = compute_run_id(config)
        id2 = compute_run_id(config)

        assert id1 == id2
        assert len(id1) == 8  # 8-char hex hash

    def test_run_id_differs_for_different_hidden_dim(self):
        """Different hidden_dim should produce different run_id."""
        config1 = {
            "hidden_dim": 64,
            "num_layers": 2,
            "dropout": 0.3,
            "neighbor_sampling": True,
            "num_neighbors": [15, 10],
            "learning_rate": 0.001,
            "seed": 42,
            "edge_batch_size": 4096,
            "accum_steps": 1,
        }
        config2 = {**config1, "hidden_dim": 128}

        assert compute_run_id(config1) != compute_run_id(config2)

    def test_run_id_differs_for_different_seed(self):
        """Different seed should produce different run_id."""
        config1 = {
            "hidden_dim": 64,
            "num_layers": 2,
            "dropout": 0.3,
            "neighbor_sampling": True,
            "num_neighbors": [15, 10],
            "learning_rate": 0.001,
            "seed": 42,
            "edge_batch_size": 4096,
            "accum_steps": 1,
        }
        config2 = {**config1, "seed": 123}

        assert compute_run_id(config1) != compute_run_id(config2)


class TestCheckCheckpointCompatible:
    """Tests for check_checkpoint_compatible function."""

    def test_compatible_when_shape_fields_match(self):
        """Checkpoint should be compatible when shape-relevant fields match."""
        checkpoint = {
            "run_config": {
                "model_type": "graphsage",
                "hidden_dim": 64,
                "num_layers": 2,
                "node_in_dim": 16,
                "edge_in_dim": 8,
            }
        }
        current_config = {
            "model_type": "graphsage",
            "hidden_dim": 64,
            "num_layers": 2,
            "node_in_dim": 16,
            "edge_in_dim": 8,
            "dropout": 0.5,  # Non-shape field can differ
        }

        is_compatible, reason = check_checkpoint_compatible(checkpoint, current_config)

        assert is_compatible is True
        assert reason == "compatible"

    def test_incompatible_when_hidden_dim_differs(self):
        """Checkpoint should be incompatible when hidden_dim differs."""
        checkpoint = {
            "run_config": {
                "model_type": "graphsage",
                "hidden_dim": 128,  # Old value
                "num_layers": 2,
                "node_in_dim": 16,
                "edge_in_dim": 8,
            }
        }
        current_config = {
            "model_type": "graphsage",
            "hidden_dim": 64,  # New value
            "num_layers": 2,
            "node_in_dim": 16,
            "edge_in_dim": 8,
        }

        is_compatible, reason = check_checkpoint_compatible(checkpoint, current_config)

        assert is_compatible is False
        assert "hidden_dim" in reason
        assert "128" in reason
        assert "64" in reason

    def test_incompatible_when_num_layers_differs(self):
        """Checkpoint should be incompatible when num_layers differs."""
        checkpoint = {
            "run_config": {
                "model_type": "graphsage",
                "hidden_dim": 64,
                "num_layers": 3,  # Old value
                "node_in_dim": 16,
                "edge_in_dim": 8,
            }
        }
        current_config = {
            "model_type": "graphsage",
            "hidden_dim": 64,
            "num_layers": 2,  # New value
            "node_in_dim": 16,
            "edge_in_dim": 8,
        }

        is_compatible, reason = check_checkpoint_compatible(checkpoint, current_config)

        assert is_compatible is False
        assert "num_layers" in reason

    def test_incompatible_legacy_checkpoint_no_run_config(self):
        """Legacy checkpoint without run_config should be marked incompatible."""
        checkpoint = {
            "model_state_dict": {},
            "optimizer_state_dict": {},
            # No run_config!
        }
        current_config = {
            "model_type": "graphsage",
            "hidden_dim": 64,
            "num_layers": 2,
            "node_in_dim": 16,
            "edge_in_dim": 8,
        }

        is_compatible, reason = check_checkpoint_compatible(checkpoint, current_config)

        assert is_compatible is False
        assert "legacy checkpoint" in reason.lower()

    def test_compatible_allows_config_key(self):
        """Checkpoint with 'config' instead of 'run_config' should work."""
        checkpoint = {
            "config": {  # Old key name
                "model_type": "graphsage",
                "hidden_dim": 64,
                "num_layers": 2,
                "node_in_dim": 16,
                "edge_in_dim": 8,
            }
        }
        current_config = {
            "model_type": "graphsage",
            "hidden_dim": 64,
            "num_layers": 2,
            "node_in_dim": 16,
            "edge_in_dim": 8,
        }

        is_compatible, reason = check_checkpoint_compatible(checkpoint, current_config)

        assert is_compatible is True


class TestMoveCheckpointAside:
    """Tests for move_checkpoint_aside function."""

    def test_moves_file_to_old_checkpoints(self):
        """Checkpoint should be moved to _old_checkpoints sibling dir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            ckpt_path = tmpdir / "model_last.pt"
            torch.save({"epoch": 5}, ckpt_path)

            new_path = move_checkpoint_aside(ckpt_path)

            assert not ckpt_path.exists()
            assert new_path.exists()
            assert new_path.parent.name == "_old_checkpoints"
            assert new_path.name == "model_last.pt"

            # Verify content preserved
            data = torch.load(new_path, weights_only=False)
            assert data["epoch"] == 5

    def test_handles_duplicate_names(self):
        """Should create unique names when file already exists in _old_checkpoints."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # Create first checkpoint and move it
            ckpt1 = tmpdir / "model.pt"
            torch.save({"version": 1}, ckpt1)
            path1 = move_checkpoint_aside(ckpt1)

            # Create second checkpoint with same name and move it
            ckpt2 = tmpdir / "model.pt"
            torch.save({"version": 2}, ckpt2)
            path2 = move_checkpoint_aside(ckpt2)

            # Both should exist with different names
            assert path1.exists()
            assert path2.exists()
            assert path1 != path2
            assert path2.name == "model_1.pt"
