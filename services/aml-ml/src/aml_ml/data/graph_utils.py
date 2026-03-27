"""Graph utilities for PyTorch Geometric Data objects.

Functions for diagnosing, sanitizing, and handling graph metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..utils import get_logger

logger = get_logger(__name__)

try:
    import torch
    from torch import Tensor
    from torch_geometric.data import Data
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    torch = None
    Tensor = None
    Data = None


# Attributes that are critical for training and MUST NOT be removed
CRITICAL_TENSOR_ATTRS = frozenset({
    "x",           # Node features
    "edge_index",  # Edge connectivity
    "edge_attr",   # Edge features
    "edge_y",      # Edge labels
    "edge_ts",     # Edge timestamps
    "y",           # Node labels (optional)
})

# Attributes that are metadata and can be safely removed for neighbor sampling
METADATA_ATTRS = frozenset({
    "node_id_map",  # Dict[str, int]: account_id -> node index
    "node_ids",     # List[str]: original account IDs
})


def diagnose_data_attributes(data: Data) -> Dict[str, Dict[str, Any]]:
    """Diagnose all attributes in a PyG Data object.

    Returns a dict with info about each attribute:
    {
        "attr_name": {
            "type": "tensor" | "list" | "dict" | "other",
            "python_type": str(type(value)),
            "shape": [...] (for tensors),
            "length": int (for lists/dicts),
            "is_indexable": bool,  # Safe for LinkNeighborLoader
        }
    }
    """
    result = {}

    for key in data.keys():
        value = data[key]
        info = {
            "python_type": str(type(value).__name__),
            "is_indexable": False,
        }

        if isinstance(value, Tensor):
            info["type"] = "tensor"
            info["shape"] = list(value.shape)
            info["dtype"] = str(value.dtype)
            info["is_indexable"] = True
        elif isinstance(value, list):
            info["type"] = "list"
            info["length"] = len(value)
            info["is_indexable"] = False
        elif isinstance(value, dict):
            info["type"] = "dict"
            info["length"] = len(value)
            info["is_indexable"] = False
        elif value is None:
            info["type"] = "none"
            info["is_indexable"] = True  # None is fine
        else:
            info["type"] = "other"
            info["is_indexable"] = False

        result[key] = info

    return result


def log_non_tensor_attributes(data: Data, context: str = "") -> List[str]:
    """Log non-tensor attributes in a PyG Data object.

    Returns list of non-indexable attribute names.
    """
    diagnosis = diagnose_data_attributes(data)
    non_indexable = []

    for key, info in diagnosis.items():
        if not info["is_indexable"]:
            non_indexable.append(key)

    if non_indexable:
        prefix = f"[{context}] " if context else ""
        logger.warning(
            f"{prefix}Non-tensor attributes detected in Data object: "
            f"{non_indexable}"
        )
        for key in non_indexable:
            info = diagnosis[key]
            logger.warning(
                f"  {key}: type={info['type']}, python_type={info['python_type']}"
            )

    return non_indexable


def sanitize_for_neighbor_sampling(
    data: Data,
    *,
    remove_attrs: Optional[Set[str]] = None,
    keep_attrs: Optional[Set[str]] = None,
    log_removed: bool = True,
) -> Tuple[Data, Dict[str, Any]]:
    """Remove non-indexable attributes from a PyG Data object.

    LinkNeighborLoader requires all Data attributes to support index_select
    (i.e., be Tensors or None). This function removes Python lists, dicts,
    and other non-tensor objects.

    Args:
        data: PyG Data object (modified in place for efficiency on large graphs).
        remove_attrs: Explicit set of attributes to remove. If None, removes
            all non-indexable attributes.
        keep_attrs: Attributes to keep even if non-indexable (e.g., for custom
            handling). Default keeps CRITICAL_TENSOR_ATTRS.
        log_removed: Whether to log removed attributes.

    Returns:
        Tuple of (sanitized_data, removed_attrs_dict) where removed_attrs_dict
        maps attribute names to their original values (for potential recovery).

    Raises:
        ValueError: If a critical tensor attribute is missing or non-tensor.
    """
    if keep_attrs is None:
        keep_attrs = CRITICAL_TENSOR_ATTRS

    # First, validate critical attributes exist and are tensors
    for attr in CRITICAL_TENSOR_ATTRS:
        if attr == "y":
            continue  # Node labels are optional
        value = getattr(data, attr, None)
        if value is None:
            if attr in ("edge_y", "edge_ts"):
                continue  # These are optional for some use cases
            raise ValueError(
                f"Critical training attribute '{attr}' is missing from Data object"
            )
        if not isinstance(value, Tensor):
            raise ValueError(
                f"Critical training attribute '{attr}' must be a Tensor, "
                f"got {type(value).__name__}"
            )

    # Find non-indexable attributes
    diagnosis = diagnose_data_attributes(data)
    removed = {}

    for key, info in diagnosis.items():
        if key in keep_attrs:
            continue

        should_remove = False

        if remove_attrs is not None:
            should_remove = key in remove_attrs
        else:
            should_remove = not info["is_indexable"]

        if should_remove:
            value = getattr(data, key, None)
            if value is not None:
                removed[key] = value
                delattr(data, key)

    if log_removed and removed:
        logger.info(
            f"Sanitized Data for neighbor sampling: removed {list(removed.keys())}"
        )
        for key, value in removed.items():
            type_name = type(value).__name__
            if isinstance(value, (list, dict)):
                logger.info(f"  {key}: {type_name} with {len(value)} items")
            else:
                logger.info(f"  {key}: {type_name}")

    return data, removed


def validate_data_for_neighbor_sampling(data: Data) -> None:
    """Validate that a Data object is safe for LinkNeighborLoader.

    Raises ValueError with clear instructions if any non-indexable attributes
    are found.
    """
    diagnosis = diagnose_data_attributes(data)
    non_indexable = [
        key for key, info in diagnosis.items()
        if not info["is_indexable"]
    ]

    if non_indexable:
        raise ValueError(
            f"Data object contains non-indexable attributes that are incompatible "
            f"with LinkNeighborLoader: {non_indexable}\n"
            f"These are typically metadata (node_id_map, node_ids) that should be "
            f"stored in a separate sidecar file.\n"
            f"Call sanitize_for_neighbor_sampling(data) before creating the loader, "
            f"or re-run 'python main.py build-graph' to generate a metadata sidecar."
        )


# ---------------------------------------------------------------------------
# Metadata sidecar file handling
# ---------------------------------------------------------------------------

METADATA_FILENAME = "graph_metadata.json"


def save_graph_metadata(
    metadata: Dict[str, Any],
    output_dir: Path,
    filename: str = METADATA_FILENAME,
) -> Path:
    """Save graph metadata to a JSON sidecar file.

    Args:
        metadata: Dict containing metadata like node_id_map, node_ids.
        output_dir: Directory to save the file.
        filename: Filename for the metadata file.

    Returns:
        Path to the saved file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    with open(output_path, "w") as f:
        json.dump(metadata, f)

    logger.info(f"Graph metadata saved to {output_path}")
    return output_path


def load_graph_metadata(
    graph_dir: Path,
    filename: str = METADATA_FILENAME,
) -> Optional[Dict[str, Any]]:
    """Load graph metadata from sidecar file.

    Args:
        graph_dir: Directory containing the metadata file.
        filename: Filename of the metadata file.

    Returns:
        Metadata dict, or None if file doesn't exist.
    """
    metadata_path = Path(graph_dir) / filename

    if not metadata_path.exists():
        return None

    with open(metadata_path, "r") as f:
        return json.load(f)


def get_node_id_map(
    data: Data,
    graph_dir: Optional[Path] = None,
) -> Optional[Dict[str, int]]:
    """Get node_id_map from Data object or sidecar file.

    Tries in order:
    1. data.node_id_map (if present)
    2. Sidecar file in graph_dir (if provided)

    Args:
        data: PyG Data object.
        graph_dir: Directory to look for sidecar file.

    Returns:
        node_id_map dict, or None if not available.
    """
    # Try Data object first
    if hasattr(data, "node_id_map") and data.node_id_map is not None:
        return data.node_id_map

    # Try sidecar file
    if graph_dir is not None:
        metadata = load_graph_metadata(graph_dir)
        if metadata is not None and "node_id_map" in metadata:
            return metadata["node_id_map"]

    return None


def get_node_ids(
    data: Data,
    graph_dir: Optional[Path] = None,
) -> Optional[List[str]]:
    """Get node_ids list from Data object or sidecar file.

    Tries in order:
    1. data.node_ids (if present)
    2. Sidecar file in graph_dir (if provided)

    Args:
        data: PyG Data object.
        graph_dir: Directory to look for sidecar file.

    Returns:
        node_ids list, or None if not available.
    """
    # Try Data object first
    if hasattr(data, "node_ids") and data.node_ids is not None:
        return data.node_ids

    # Try sidecar file
    if graph_dir is not None:
        metadata = load_graph_metadata(graph_dir)
        if metadata is not None and "node_ids" in metadata:
            return metadata["node_ids"]

    return None
