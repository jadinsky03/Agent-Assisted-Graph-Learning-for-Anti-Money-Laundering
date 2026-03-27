"""Memory utilities for OOM prevention and monitoring.

Provides:
- Memory monitoring for MPS and system RAM
- OOM guard that triggers checkpoints before crash
- Automatic OOM retry with downshifted settings
- Memory cleanup helpers
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Memory monitoring
# ---------------------------------------------------------------------------

def get_mps_memory_mb() -> Tuple[float, float]:
    """Get MPS memory usage (allocated, driver_allocated) in MB.

    Returns (0.0, 0.0) if not on MPS or API unavailable.
    """
    if not torch.backends.mps.is_available():
        return 0.0, 0.0

    try:
        # current_allocated_memory() returns bytes
        allocated = torch.mps.current_allocated_memory() / (1024 * 1024)
    except (AttributeError, RuntimeError):
        allocated = 0.0

    try:
        # driver_allocated_memory() returns bytes (total MPS allocation)
        driver = torch.mps.driver_allocated_memory() / (1024 * 1024)
    except (AttributeError, RuntimeError):
        driver = 0.0

    return allocated, driver


def get_process_rss_mb() -> float:
    """Get process resident set size (RSS) in MB.

    Uses stdlib resource module on macOS/Linux.
    Falls back to psutil if available.
    """
    try:
        import resource
        # getrusage returns bytes on macOS, kilobytes on Linux
        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss_kb = usage.ru_maxrss
        if sys.platform == "darwin":
            # macOS returns bytes
            return rss_kb / (1024 * 1024)
        else:
            # Linux returns kilobytes
            return rss_kb / 1024
    except ImportError:
        pass

    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        return 0.0


@dataclass
class MemorySnapshot:
    """Snapshot of memory usage."""
    mps_allocated_mb: float = 0.0
    mps_driver_mb: float = 0.0
    process_rss_mb: float = 0.0
    timestamp: float = field(default_factory=time.time)

    @classmethod
    def capture(cls) -> "MemorySnapshot":
        """Capture current memory state."""
        mps_alloc, mps_driver = get_mps_memory_mb()
        return cls(
            mps_allocated_mb=mps_alloc,
            mps_driver_mb=mps_driver,
            process_rss_mb=get_process_rss_mb(),
        )

    def log(self, prefix: str = "") -> None:
        """Log memory snapshot."""
        parts = []
        if self.mps_allocated_mb > 0:
            parts.append(f"MPS: {self.mps_allocated_mb:.0f}MB")
        if self.mps_driver_mb > 0:
            parts.append(f"MPS_driver: {self.mps_driver_mb:.0f}MB")
        if self.process_rss_mb > 0:
            parts.append(f"RSS: {self.process_rss_mb:.0f}MB")

        if parts:
            logger.info(f"{prefix}Memory: {', '.join(parts)}")


# ---------------------------------------------------------------------------
# OOM Guard
# ---------------------------------------------------------------------------

@dataclass
class OOMGuardConfig:
    """Configuration for OOM guard."""
    enabled: bool = False
    mps_threshold_mb: float = 12000.0  # ~12GB for 16GB M1
    rss_threshold_mb: float = 24000.0  # ~24GB for 32GB system
    check_interval: int = 50  # Check every N batches

    @classmethod
    def default_for_mps(cls, system_ram_gb: float = 16.0) -> "OOMGuardConfig":
        """Create sensible defaults based on system RAM."""
        # Reserve ~25% for system on unified memory
        mps_limit = system_ram_gb * 1024 * 0.75
        rss_limit = system_ram_gb * 1024 * 0.85
        return cls(
            enabled=True,
            mps_threshold_mb=mps_limit,
            rss_threshold_mb=rss_limit,
        )


class OOMGuard:
    """Monitor memory and trigger safe checkpoint before OOM.

    Usage:
        guard = OOMGuard(config)
        for step, batch in enumerate(loader):
            if guard.should_check(step):
                should_stop, reason = guard.check()
                if should_stop:
                    save_checkpoint(...)
                    break
    """

    def __init__(self, config: OOMGuardConfig):
        self.config = config
        self.peak_mps_mb = 0.0
        self.peak_rss_mb = 0.0
        self._last_check_time = 0.0

    def should_check(self, step: int) -> bool:
        """Return True if we should check memory this step."""
        if not self.config.enabled:
            return False
        return step > 0 and step % self.config.check_interval == 0

    def check(self) -> Tuple[bool, str]:
        """Check memory and return (should_stop, reason).

        Returns:
            (True, reason) if memory exceeds thresholds
            (False, "") otherwise
        """
        snap = MemorySnapshot.capture()

        # Track peaks
        self.peak_mps_mb = max(self.peak_mps_mb, snap.mps_driver_mb)
        self.peak_rss_mb = max(self.peak_rss_mb, snap.process_rss_mb)

        # Check thresholds
        if snap.mps_driver_mb > self.config.mps_threshold_mb:
            return True, (
                f"MPS memory ({snap.mps_driver_mb:.0f}MB) exceeded threshold "
                f"({self.config.mps_threshold_mb:.0f}MB)"
            )

        if snap.process_rss_mb > self.config.rss_threshold_mb:
            return True, (
                f"Process RSS ({snap.process_rss_mb:.0f}MB) exceeded threshold "
                f"({self.config.rss_threshold_mb:.0f}MB)"
            )

        return False, ""

    def log_peak_usage(self) -> None:
        """Log peak memory usage at end of training."""
        parts = []
        if self.peak_mps_mb > 0:
            parts.append(f"MPS peak: {self.peak_mps_mb:.0f}MB")
        if self.peak_rss_mb > 0:
            parts.append(f"RSS peak: {self.peak_rss_mb:.0f}MB")
        if parts:
            logger.info(f"  {', '.join(parts)}")


# ---------------------------------------------------------------------------
# Memory cleanup
# ---------------------------------------------------------------------------

def cleanup_memory(device: str, empty_cache: bool = True) -> None:
    """Clean up GPU memory.

    Args:
        device: Device string ('mps', 'cuda', 'cpu')
        empty_cache: Whether to call empty_cache()
    """
    if not empty_cache:
        return

    if device == "mps":
        try:
            torch.mps.empty_cache()
        except (AttributeError, RuntimeError):
            pass
    elif device == "cuda":
        torch.cuda.empty_cache()


def detach_and_cpu(tensor: torch.Tensor) -> float:
    """Safely extract scalar value from tensor to avoid memory leaks.

    Args:
        tensor: A scalar tensor (0-dim or 1-element)

    Returns:
        Python float value
    """
    return tensor.detach().cpu().item()


# ---------------------------------------------------------------------------
# OOM retry configuration
# ---------------------------------------------------------------------------

@dataclass
class OOMRetryConfig:
    """Settings for automatic OOM retry with downshifted parameters."""
    enabled: bool = False
    max_retries: int = 1  # Never infinite loop
    reduce_batch_size_factor: float = 0.5  # Halve batch size
    reduce_neighbors: bool = True  # Try reducing neighbors
    fallback_neighbors: List[int] = field(default_factory=lambda: [5, 5])
    increase_accum_factor: int = 2  # Double accum steps to preserve effective batch


def compute_downshifted_settings(
    current_batch_size: int,
    current_num_neighbors: List[int],
    current_accum_steps: int,
    config: OOMRetryConfig,
) -> Dict[str, Any]:
    """Compute safer settings after OOM.

    Returns dict with keys: batch_size, num_neighbors, accum_steps
    """
    new_batch = max(512, int(current_batch_size * config.reduce_batch_size_factor))

    # Reduce neighbors
    new_neighbors = current_num_neighbors
    if config.reduce_neighbors:
        # Try halving each neighbor count, minimum 5
        new_neighbors = [max(5, n // 2) for n in current_num_neighbors]
        # Or use fallback if already minimal
        if new_neighbors == current_num_neighbors:
            new_neighbors = config.fallback_neighbors

    # Increase accumulation to preserve effective batch size
    new_accum = current_accum_steps * config.increase_accum_factor

    return {
        "batch_size": new_batch,
        "num_neighbors": new_neighbors,
        "accum_steps": new_accum,
    }


def build_retry_command(
    original_args: Dict[str, Any],
    new_settings: Dict[str, Any],
    dataset: str,
    variant: Optional[str] = None,
) -> str:
    """Build command line for retrying with downshifted settings."""
    parts = ["python main.py train-gnn"]
    parts.append(f"--dataset {dataset}")
    if variant:
        parts.append(f"--variant {variant}")

    parts.append(f"--batch-size {new_settings['batch_size']}")
    parts.append(f"--num-neighbors {','.join(map(str, new_settings['num_neighbors']))}")
    parts.append(f"--accum-steps {new_settings['accum_steps']}")
    parts.append("--neighbor-sampling")
    parts.append("--resume")

    # Preserve other settings
    for key in ["hidden_dim", "num_layers", "dropout", "lr", "epochs", "patience", "seed"]:
        if key in original_args and original_args[key] is not None:
            cli_key = key.replace("_", "-")
            parts.append(f"--{cli_key} {original_args[key]}")

    return " \\\n  ".join(parts)


def is_oom_error(error: Exception) -> bool:
    """Check if an exception indicates OOM."""
    error_str = str(error).lower()
    oom_indicators = [
        "out of memory",
        "mps backend out of memory",
        "cuda out of memory",
        "cannot allocate memory",
        "memory allocation failed",
    ]
    return any(indicator in error_str for indicator in oom_indicators)


# ---------------------------------------------------------------------------
# Timing profiler
# ---------------------------------------------------------------------------

@dataclass
class EpochTimings:
    """Aggregated timing for one epoch."""
    cpu_sampling_time: float = 0.0
    host_to_device_time: float = 0.0
    forward_backward_time: float = 0.0
    optimizer_step_time: float = 0.0
    validation_time: float = 0.0
    train_batches_processed: int = 0
    val_batches_processed: int = 0
    epoch_total_time: float = 0.0

    def log(self, epoch: int) -> None:
        """Log timing breakdown."""
        logger.info(f"  [Timing] Epoch {epoch}:")
        logger.info(f"    CPU sampling:     {self.cpu_sampling_time:.2f}s")
        logger.info(f"    Host->Device:     {self.host_to_device_time:.2f}s")
        logger.info(f"    Forward/Backward: {self.forward_backward_time:.2f}s")
        logger.info(f"    Optimizer step:   {self.optimizer_step_time:.2f}s")
        logger.info(f"    Validation:       {self.validation_time:.2f}s")
        logger.info(f"    Total:            {self.epoch_total_time:.2f}s")
        logger.info(f"    Train batches:    {self.train_batches_processed}")
        logger.info(f"    Val batches:      {self.val_batches_processed}")


class TimingProfiler:
    """Simple timing profiler for training loop.

    Usage:
        profiler = TimingProfiler(enabled=True)

        # In training loop:
        with profiler.time("cpu_sampling"):
            batch = next(loader_iter)
        with profiler.time("host_to_device"):
            batch = batch.to(device)
        ...

        # End of epoch:
        timings = profiler.finalize_epoch(epoch)
        timings.log(epoch)
    """

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._accumulators: Dict[str, float] = {}
        self._current_start: Optional[float] = None
        self._current_name: Optional[str] = None
        self._train_batches = 0
        self._val_batches = 0
        self._epoch_start: Optional[float] = None

    def start_epoch(self) -> None:
        """Reset accumulators at epoch start."""
        self._accumulators = {
            "cpu_sampling": 0.0,
            "host_to_device": 0.0,
            "forward_backward": 0.0,
            "optimizer_step": 0.0,
            "validation": 0.0,
        }
        self._train_batches = 0
        self._val_batches = 0
        self._epoch_start = time.time()

    def time(self, name: str) -> "TimingContext":
        """Return context manager for timing a section."""
        return TimingContext(self, name)

    def _start(self, name: str) -> None:
        if not self.enabled:
            return
        self._current_name = name
        self._current_start = time.time()

    def _stop(self) -> None:
        if not self.enabled or self._current_start is None:
            return
        elapsed = time.time() - self._current_start
        if self._current_name in self._accumulators:
            self._accumulators[self._current_name] += elapsed
        self._current_start = None
        self._current_name = None

    def count_train_batch(self) -> None:
        """Increment train batch counter."""
        self._train_batches += 1

    def count_val_batch(self) -> None:
        """Increment validation batch counter."""
        self._val_batches += 1

    def finalize_epoch(self, epoch: int) -> EpochTimings:
        """Create EpochTimings from accumulated data."""
        epoch_total = time.time() - self._epoch_start if self._epoch_start else 0.0

        return EpochTimings(
            cpu_sampling_time=self._accumulators.get("cpu_sampling", 0.0),
            host_to_device_time=self._accumulators.get("host_to_device", 0.0),
            forward_backward_time=self._accumulators.get("forward_backward", 0.0),
            optimizer_step_time=self._accumulators.get("optimizer_step", 0.0),
            validation_time=self._accumulators.get("validation", 0.0),
            train_batches_processed=self._train_batches,
            val_batches_processed=self._val_batches,
            epoch_total_time=epoch_total,
        )


class TimingContext:
    """Context manager for timing a code section."""

    def __init__(self, profiler: TimingProfiler, name: str):
        self._profiler = profiler
        self._name = name

    def __enter__(self) -> "TimingContext":
        self._profiler._start(self._name)
        return self

    def __exit__(self, *args) -> None:
        self._profiler._stop()


# ---------------------------------------------------------------------------
# Preset configurations
# ---------------------------------------------------------------------------

@dataclass
class TrainingPreset:
    """Preset training configuration."""
    name: str
    description: str

    # Neighbor sampling
    neighbor_sampling: bool = True
    num_neighbors: List[int] = field(default_factory=lambda: [10, 5])

    # Batching
    batch_size: int = 8192
    accum_steps: int = 1

    # Budgeting
    steps_per_epoch: Optional[int] = 300
    val_steps: Optional[int] = None
    max_train_minutes: Optional[float] = None

    # Validation
    val_subsample_edges: Optional[int] = 200_000
    full_val_every: int = 5

    # Checkpointing
    save_every: int = 50

    # Memory
    empty_cache_every: int = 200
    oom_guard_enabled: bool = True
    oom_guard_mps_threshold_mb: float = 12000.0

    # Resume
    resume: bool = True


# Fast + safe preset for SAML-D on M1 Macs
FAST_SAFE_MPS_SAMLD = TrainingPreset(
    name="fast_safe_mps_samld",
    description="Fast and safe training for SAML-D on M1 Macs with MPS",
    neighbor_sampling=True,
    num_neighbors=[10, 5],  # Conservative for memory
    batch_size=8192,  # Safe for MPS
    accum_steps=1,
    steps_per_epoch=300,  # ~5-8 min/epoch
    val_steps=None,  # Use val_subsample_edges instead
    max_train_minutes=None,
    val_subsample_edges=200_000,  # Fast validation
    full_val_every=5,  # Full val every 5 epochs
    save_every=50,  # Checkpoint every 50 batches
    empty_cache_every=200,  # Clear MPS cache periodically
    oom_guard_enabled=True,
    oom_guard_mps_threshold_mb=12000.0,  # 12GB threshold
    resume=True,
)


PRESETS = {
    "fast_safe_mps_samld": FAST_SAFE_MPS_SAMLD,
}


def get_preset(name: str) -> Optional[TrainingPreset]:
    """Get a preset by name."""
    return PRESETS.get(name)


def list_presets() -> List[str]:
    """List available preset names."""
    return list(PRESETS.keys())
