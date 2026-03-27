"""Tests for the new training features: timing profiler, budgeted training, OOM prevention."""

import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch_geometric.data import Data


# ---------------------------------------------------------------------------
# Test Timing Profiler
# ---------------------------------------------------------------------------

class TestTimingProfiler:
    """Tests for TimingProfiler class."""

    def test_profiler_disabled_by_default(self):
        """Profiler should not accumulate when disabled."""
        from aml_ml.train.memory_utils import TimingProfiler

        profiler = TimingProfiler(enabled=False)
        profiler.start_epoch()

        with profiler.time("cpu_sampling"):
            pass

        timings = profiler.finalize_epoch(0)
        assert timings.cpu_sampling_time == 0.0

    def test_profiler_accumulates_time(self):
        """Profiler should accumulate time when enabled."""
        from aml_ml.train.memory_utils import TimingProfiler
        import time

        profiler = TimingProfiler(enabled=True)
        profiler.start_epoch()

        with profiler.time("cpu_sampling"):
            time.sleep(0.1)

        timings = profiler.finalize_epoch(0)
        assert timings.cpu_sampling_time >= 0.1

    def test_profiler_counts_batches(self):
        """Profiler should count train and val batches."""
        from aml_ml.train.memory_utils import TimingProfiler

        profiler = TimingProfiler(enabled=True)
        profiler.start_epoch()

        for _ in range(5):
            profiler.count_train_batch()
        for _ in range(3):
            profiler.count_val_batch()

        timings = profiler.finalize_epoch(0)
        assert timings.train_batches_processed == 5
        assert timings.val_batches_processed == 3


# ---------------------------------------------------------------------------
# Test Budgeted Training (steps-per-epoch)
# ---------------------------------------------------------------------------

class TestBudgetedTraining:
    """Tests for budgeted training with steps-per-epoch."""

    @pytest.fixture
    def dummy_data(self):
        """Create a minimal dummy graph for testing."""
        num_nodes = 100
        num_edges = 500

        # Create random graph
        edge_index = torch.randint(0, num_nodes, (2, num_edges))
        x = torch.randn(num_nodes, 10)
        edge_attr = torch.randn(num_edges, 5)
        edge_y = torch.randint(0, 2, (num_edges,)).float()

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_y=edge_y,
        )
        return data

    @pytest.fixture
    def dummy_model(self):
        """Create a minimal dummy model."""
        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(10, 32)
                self.edge_mlp = nn.Linear(32 * 2 + 5, 1)

            def encode(self, x, edge_index):
                return self.encoder(x)

            def forward(self, x, edge_index):
                return self.encode(x, edge_index)

        return DummyModel()

    def test_steps_per_epoch_limits_batches(self, dummy_data, dummy_model):
        """steps_per_epoch should cap the number of training batches."""
        from aml_ml.train.minibatch_trainer import MiniBatchEdgeTrainer, TrainingConfig

        # Create trainer
        trainer = MiniBatchEdgeTrainer(
            model=dummy_model,
            device="cpu",
            learning_rate=1e-3,
            num_neighbors=[5, 5],
        )

        # Create masks
        train_mask = torch.ones(500, dtype=torch.bool)

        # Track number of batches processed by patching _forward_backward_step
        batch_count = [0]
        original_forward_backward = trainer._forward_backward_step

        def counting_forward_backward(*args, **kwargs):
            batch_count[0] += 1
            # Return a dummy loss
            return torch.tensor(0.5)

        # Monkey-patch the method (not the model's edge_mlp)
        trainer._forward_backward_step = counting_forward_backward

        # Run one epoch with steps_per_epoch=2
        loss, should_stop, reason = trainer.train_epoch(
            dummy_data,
            train_mask,
            batch_size=100,
            accum_steps=1,
            steps_per_epoch=2,  # Limit to 2 batches
        )

        # Should have processed at most 2 batches
        assert batch_count[0] == 2


# ---------------------------------------------------------------------------
# Test Checkpoint Save-Every
# ---------------------------------------------------------------------------

class TestCheckpointSaveEvery:
    """Tests for intra-epoch checkpoint saving."""

    def test_save_every_creates_checkpoint(self):
        """save_every should write last.pt during epoch."""
        from aml_ml.train.minibatch_trainer import atomic_save

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "model_last.pt"

            # Save a dummy checkpoint
            checkpoint = {
                "epoch": 0,
                "model_state_dict": {"dummy": torch.tensor([1, 2, 3])},
                "optimizer_state_dict": {},
                "history": {},
                "best_epoch": 0,
                "best_val_pr_auc": 0.5,
                "patience_counter": 0,
                "intra_epoch_step": 50,
            }
            atomic_save(checkpoint, checkpoint_path)

            # Verify checkpoint was saved
            assert checkpoint_path.exists()

            # Load and verify
            loaded = torch.load(checkpoint_path, weights_only=False)
            assert loaded["intra_epoch_step"] == 50
            assert loaded["epoch"] == 0


# ---------------------------------------------------------------------------
# Test OOM Handler
# ---------------------------------------------------------------------------

class TestOOMHandler:
    """Tests for OOM detection and retry suggestion."""

    def test_is_oom_error_detects_mps_oom(self):
        """is_oom_error should detect MPS OOM errors."""
        from aml_ml.train.memory_utils import is_oom_error

        mps_error = RuntimeError("MPS backend out of memory")
        assert is_oom_error(mps_error) is True

    def test_is_oom_error_detects_cuda_oom(self):
        """is_oom_error should detect CUDA OOM errors."""
        from aml_ml.train.memory_utils import is_oom_error

        cuda_error = RuntimeError("CUDA out of memory")
        assert is_oom_error(cuda_error) is True

    def test_is_oom_error_ignores_other_errors(self):
        """is_oom_error should return False for non-OOM errors."""
        from aml_ml.train.memory_utils import is_oom_error

        other_error = RuntimeError("Some other error")
        assert is_oom_error(other_error) is False

    def test_compute_downshifted_settings(self):
        """compute_downshifted_settings should reduce batch size and neighbors."""
        from aml_ml.train.memory_utils import (
            compute_downshifted_settings,
            OOMRetryConfig,
        )

        config = OOMRetryConfig(
            enabled=True,
            reduce_batch_size_factor=0.5,
            reduce_neighbors=True,
            increase_accum_factor=2,
        )

        new_settings = compute_downshifted_settings(
            current_batch_size=8192,
            current_num_neighbors=[15, 10],
            current_accum_steps=1,
            config=config,
        )

        assert new_settings["batch_size"] == 4096
        assert new_settings["num_neighbors"] == [7, 5]  # halved, min 5
        assert new_settings["accum_steps"] == 2

    def test_build_retry_command(self):
        """build_retry_command should generate valid command."""
        from aml_ml.train.memory_utils import build_retry_command

        original_args = {
            "hidden_dim": 128,
            "num_layers": 2,
            "epochs": 100,
        }
        new_settings = {
            "batch_size": 4096,
            "num_neighbors": [5, 5],
            "accum_steps": 2,
        }

        cmd = build_retry_command(original_args, new_settings, "saml-d")

        assert "--batch-size 4096" in cmd
        assert "--num-neighbors 5,5" in cmd
        assert "--accum-steps 2" in cmd
        assert "--neighbor-sampling" in cmd
        assert "--resume" in cmd


# ---------------------------------------------------------------------------
# Test OOM Guard
# ---------------------------------------------------------------------------

class TestOOMGuard:
    """Tests for proactive OOM guard."""

    def test_oom_guard_disabled_by_default(self):
        """OOM guard should not check when disabled."""
        from aml_ml.train.memory_utils import OOMGuard, OOMGuardConfig

        guard = OOMGuard(OOMGuardConfig(enabled=False))
        assert guard.should_check(100) is False

    def test_oom_guard_checks_at_interval(self):
        """OOM guard should check at configured interval."""
        from aml_ml.train.memory_utils import OOMGuard, OOMGuardConfig

        guard = OOMGuard(OOMGuardConfig(enabled=True, check_interval=50))

        assert guard.should_check(0) is False  # step 0 skipped
        assert guard.should_check(25) is False
        assert guard.should_check(50) is True
        assert guard.should_check(100) is True

    def test_oom_guard_check_returns_safe(self):
        """OOM guard check should return False when memory is OK."""
        from aml_ml.train.memory_utils import OOMGuard, OOMGuardConfig

        # Set thresholds very high so we're always safe
        guard = OOMGuard(OOMGuardConfig(
            enabled=True,
            mps_threshold_mb=1_000_000,  # 1TB
            rss_threshold_mb=1_000_000,  # 1TB
        ))

        should_stop, reason = guard.check()
        assert should_stop is False
        assert reason == ""


# ---------------------------------------------------------------------------
# Test Presets
# ---------------------------------------------------------------------------

class TestPresets:
    """Tests for training presets."""

    def test_fast_safe_mps_samld_preset_exists(self):
        """fast_safe_mps_samld preset should exist."""
        from aml_ml.train.memory_utils import get_preset, list_presets

        assert "fast_safe_mps_samld" in list_presets()

        preset = get_preset("fast_safe_mps_samld")
        assert preset is not None
        assert preset.neighbor_sampling is True
        assert preset.oom_guard_enabled is True
        assert preset.save_every > 0

    def test_preset_has_sensible_defaults(self):
        """Preset should have sensible default values."""
        from aml_ml.train.memory_utils import get_preset

        preset = get_preset("fast_safe_mps_samld")

        # Check sensible values
        assert preset.batch_size >= 1024
        assert preset.batch_size <= 32768
        assert preset.steps_per_epoch >= 100
        assert preset.steps_per_epoch <= 1000
        assert preset.num_neighbors == [10, 5]


# ---------------------------------------------------------------------------
# Test Memory Utilities
# ---------------------------------------------------------------------------

class TestMemoryUtils:
    """Tests for memory monitoring utilities."""

    def test_get_process_rss_mb(self):
        """get_process_rss_mb should return a positive value."""
        from aml_ml.train.memory_utils import get_process_rss_mb

        rss = get_process_rss_mb()
        # Should return some positive value (we're running a process)
        assert rss >= 0

    def test_memory_snapshot_capture(self):
        """MemorySnapshot.capture() should work."""
        from aml_ml.train.memory_utils import MemorySnapshot

        snap = MemorySnapshot.capture()
        assert snap.process_rss_mb >= 0
        assert snap.timestamp > 0

    def test_cleanup_memory_does_not_crash(self):
        """cleanup_memory should not crash on any device."""
        from aml_ml.train.memory_utils import cleanup_memory

        # Should not raise
        cleanup_memory("cpu", empty_cache=True)
        cleanup_memory("mps", empty_cache=True)
        cleanup_memory("cuda", empty_cache=True)


# ---------------------------------------------------------------------------
# Test Atomic Save
# ---------------------------------------------------------------------------

class TestAtomicSave:
    """Tests for atomic checkpoint saving."""

    def test_atomic_save_creates_file(self):
        """atomic_save should create a checkpoint file."""
        from aml_ml.train.minibatch_trainer import atomic_save

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.pt"
            atomic_save({"key": "value"}, path)
            assert path.exists()

    def test_atomic_save_overwrites_existing(self):
        """atomic_save should overwrite existing files."""
        from aml_ml.train.minibatch_trainer import atomic_save

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.pt"

            atomic_save({"version": 1}, path)
            atomic_save({"version": 2}, path)

            loaded = torch.load(path, weights_only=False)
            assert loaded["version"] == 2

    def test_atomic_save_creates_parent_dirs(self):
        """atomic_save should create parent directories."""
        from aml_ml.train.minibatch_trainer import atomic_save

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "nested" / "dirs" / "test.pt"
            atomic_save({"key": "value"}, path)
            assert path.exists()


# ---------------------------------------------------------------------------
# Test TrainingConfig
# ---------------------------------------------------------------------------

class TestTrainingConfig:
    """Tests for TrainingConfig dataclass."""

    def test_default_config(self):
        """TrainingConfig should have sensible defaults."""
        from aml_ml.train.minibatch_trainer import TrainingConfig

        config = TrainingConfig()

        assert config.profile_timing is False
        assert config.steps_per_epoch is None
        assert config.oom_guard is False
        assert config.full_val_every == 1

    def test_config_with_values(self):
        """TrainingConfig should accept custom values."""
        from aml_ml.train.minibatch_trainer import TrainingConfig

        config = TrainingConfig(
            profile_timing=True,
            steps_per_epoch=100,
            val_subsample_edges=50000,
            full_val_every=5,
            oom_guard=True,
            save_every=25,
        )

        assert config.profile_timing is True
        assert config.steps_per_epoch == 100
        assert config.val_subsample_edges == 50000
        assert config.full_val_every == 5
        assert config.oom_guard is True
        assert config.save_every == 25


# ---------------------------------------------------------------------------
# Test Best Checkpoint Saving
# ---------------------------------------------------------------------------

class TestBestCheckpointSaving:
    """Tests for best.pt checkpoint saving on validation improvement."""

    def test_save_best_checkpoint_creates_files(self):
        """_save_best_checkpoint should create best.pt and legacy alias."""
        from aml_ml.train.minibatch_trainer import MiniBatchEdgeTrainer

        with tempfile.TemporaryDirectory() as tmpdir:
            # Set up directory structure: <tmpdir>/saml-d/graphsage/<run_id>
            checkpoint_dir = Path(tmpdir) / "saml-d" / "graphsage" / "test123"
            checkpoint_dir.mkdir(parents=True)

            # Create a minimal trainer with a dummy model
            class DummyModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.fc = nn.Linear(10, 1)

                def encode(self, x, edge_index):
                    return x

            model = DummyModel()
            trainer = MiniBatchEdgeTrainer(
                model=model,
                device="cpu",
                learning_rate=1e-3,
                num_neighbors=[5, 5],
            )

            # Call _save_best_checkpoint
            run_config = {
                "model_type": "graphsage",
                "hidden_dim": 128,
                "num_layers": 2,
                "node_in_dim": 10,
                "edge_in_dim": 5,
            }
            trainer._save_best_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model_name="model",
                epoch=5,
                best_val_pr_auc=0.85,
                run_config=run_config,
            )

            # Verify files created
            assert (checkpoint_dir / "best.pt").exists()

            # Verify legacy alias created (one level up from run_id)
            legacy_dir = checkpoint_dir.parent.parent  # saml-d/
            assert (legacy_dir / "graphsage_best.pt").exists()
            assert (legacy_dir / "graphsage_best.json").exists()

            # Verify metadata content
            import json
            with open(legacy_dir / "graphsage_best.json") as f:
                metadata = json.load(f)
            assert metadata["run_id"] == "test123"
            assert metadata["metric_value"] == 0.85
            assert metadata["epoch"] == 5
            assert metadata["model_type"] == "graphsage"

    def test_best_checkpoint_contains_model_state(self):
        """best.pt should contain model state dict."""
        from aml_ml.train.minibatch_trainer import MiniBatchEdgeTrainer

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "dataset" / "model" / "run1"
            checkpoint_dir.mkdir(parents=True)

            class DummyModel(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.fc = nn.Linear(10, 1)

                def encode(self, x, edge_index):
                    return x

            model = DummyModel()
            trainer = MiniBatchEdgeTrainer(
                model=model,
                device="cpu",
                learning_rate=1e-3,
                num_neighbors=[5, 5],
            )

            run_config = {"model_type": "test"}
            trainer._save_best_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model_name="model",
                epoch=1,
                best_val_pr_auc=0.5,
                run_config=run_config,
            )

            # Load and verify
            checkpoint = torch.load(checkpoint_dir / "best.pt", weights_only=False)
            assert "model_state_dict" in checkpoint
            assert "best_epoch" in checkpoint
            assert "best_val_pr_auc" in checkpoint
            assert checkpoint["best_val_pr_auc"] == 0.5


# ---------------------------------------------------------------------------
# Test Score Representation (Logit vs Prob)
# ---------------------------------------------------------------------------

class TestScoreRepresentation:
    """Tests for logit-based scoring in inference."""

    def test_scored_edge_has_logit_and_prob(self):
        """ScoredEdge should store both logit and prob."""
        from aml_ml.inference.scorer import ScoredEdge

        edge = ScoredEdge(
            edge_idx=0,
            logit=2.5,
            prob=0.924,  # sigmoid(2.5) ≈ 0.924
            src_node_idx=1,
            dst_node_idx=2,
            timestamp=0.0,
            edge_features=[1.0, 2.0],
        )

        assert edge.logit == 2.5
        assert edge.prob == 0.924
        # score property should return logit for backward compatibility
        assert edge.score == edge.logit

    def test_risk_signal_has_score_prob(self):
        """RiskSignal schema should accept score_prob field."""
        from aml_ml.schemas.risk_signal import RiskSignal

        signal = RiskSignal(
            dataset="test",
            task="edge_classification",
            subject_type="edge",
            subject_id="edge:0",
            timestamp="2026-01-01T00:00:00",
            model_name="graphsage",
            model_version="v1",
            score_raw=2.5,  # logit
            score_prob=0.924,  # probability
        )

        assert signal.score_raw == 2.5
        assert signal.score_prob == 0.924


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
