"""Configuration management."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DataConfig:
    """Data loading configuration."""

    dataset: str = "saml-d"
    data_root: Path = field(default_factory=lambda: Path("data/datasets"))
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class ModelConfig:
    """Model configuration."""

    model_type: str = "random_forest"  # random_forest, xgboost, lightgbm, gnn
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    # sklearn-specific
    n_estimators: int = 100
    max_depth: Optional[int] = None


@dataclass
class TrainConfig:
    """Training configuration."""

    epochs: int = 100
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10
    checkpoint_dir: Path = field(default_factory=lambda: Path("data/models/checkpoints"))
    export_dir: Path = field(default_factory=lambda: Path("data/models/exported"))


@dataclass
class Config:
    """Main configuration container."""

    experiment_name: str = "default"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "experiment_name": self.experiment_name,
            "seed": self.seed,
            "data": {
                "dataset": self.data.dataset,
                "data_root": str(self.data.data_root),
                "train_ratio": self.data.train_ratio,
                "val_ratio": self.data.val_ratio,
                "test_ratio": self.data.test_ratio,
            },
            "model": {
                "model_type": self.model.model_type,
                "hidden_dim": self.model.hidden_dim,
                "num_layers": self.model.num_layers,
                "dropout": self.model.dropout,
                "n_estimators": self.model.n_estimators,
                "max_depth": self.model.max_depth,
            },
            "train": {
                "epochs": self.train.epochs,
                "batch_size": self.train.batch_size,
                "learning_rate": self.train.learning_rate,
                "weight_decay": self.train.weight_decay,
                "early_stopping_patience": self.train.early_stopping_patience,
                "checkpoint_dir": str(self.train.checkpoint_dir),
                "export_dir": str(self.train.export_dir),
            },
        }

    def save(self, path: Path) -> None:
        """Save config to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Config:
        """Create config from dictionary."""
        data_cfg = DataConfig(
            dataset=d.get("data", {}).get("dataset", "saml-d"),
            data_root=Path(d.get("data", {}).get("data_root", "data/datasets")),
            train_ratio=d.get("data", {}).get("train_ratio", 0.7),
            val_ratio=d.get("data", {}).get("val_ratio", 0.15),
            test_ratio=d.get("data", {}).get("test_ratio", 0.15),
        )
        model_cfg = ModelConfig(
            model_type=d.get("model", {}).get("model_type", "random_forest"),
            hidden_dim=d.get("model", {}).get("hidden_dim", 128),
            num_layers=d.get("model", {}).get("num_layers", 2),
            dropout=d.get("model", {}).get("dropout", 0.1),
            n_estimators=d.get("model", {}).get("n_estimators", 100),
            max_depth=d.get("model", {}).get("max_depth"),
        )
        train_cfg = TrainConfig(
            epochs=d.get("train", {}).get("epochs", 100),
            batch_size=d.get("train", {}).get("batch_size", 256),
            learning_rate=d.get("train", {}).get("learning_rate", 1e-3),
            weight_decay=d.get("train", {}).get("weight_decay", 1e-5),
            early_stopping_patience=d.get("train", {}).get("early_stopping_patience", 10),
            checkpoint_dir=Path(d.get("train", {}).get("checkpoint_dir", "data/models/checkpoints")),
            export_dir=Path(d.get("train", {}).get("export_dir", "data/models/exported")),
        )
        return cls(
            experiment_name=d.get("experiment_name", "default"),
            seed=d.get("seed", 42),
            data=data_cfg,
            model=model_cfg,
            train=train_cfg,
        )


def load_config(path: Path) -> Config:
    """Load config from JSON file."""
    with open(path) as f:
        return Config.from_dict(json.load(f))
