"""ML models for AML detection."""

from .tabular import (
    RandomForestModel,
    create_tabular_model,
)

# GNN models require torch, imported conditionally
try:
    from .gnn import GNNModel, SAGEConvModel
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

__all__ = [
    "RandomForestModel",
    "create_tabular_model",
]

if _HAS_TORCH:
    __all__.extend(["GNNModel", "SAGEConvModel"])
