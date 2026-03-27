"""Tests for graph_utils module."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader

from aml_ml.data.graph_utils import (
    diagnose_data_attributes,
    log_non_tensor_attributes,
    sanitize_for_neighbor_sampling,
    validate_data_for_neighbor_sampling,
)


class TestDiagnoseDataAttributes:
    """Tests for diagnose_data_attributes function."""

    def test_identifies_tensor_attrs(self):
        """Should correctly identify tensor attributes."""
        data = Data(
            x=torch.randn(10, 5),
            edge_index=torch.randint(0, 10, (2, 20)),
        )

        result = diagnose_data_attributes(data)

        assert result["x"]["type"] == "tensor"
        assert result["x"]["is_indexable"] is True
        assert result["edge_index"]["type"] == "tensor"
        assert result["edge_index"]["is_indexable"] is True

    def test_identifies_list_attrs(self):
        """Should correctly identify list attributes."""
        data = Data(
            x=torch.randn(10, 5),
            edge_index=torch.randint(0, 10, (2, 20)),
        )
        data.node_ids = ["a", "b", "c"]

        result = diagnose_data_attributes(data)

        assert result["node_ids"]["type"] == "list"
        assert result["node_ids"]["is_indexable"] is False
        assert result["node_ids"]["length"] == 3

    def test_identifies_dict_attrs(self):
        """Should correctly identify dict attributes."""
        data = Data(
            x=torch.randn(10, 5),
            edge_index=torch.randint(0, 10, (2, 20)),
        )
        data.node_id_map = {"a": 0, "b": 1}

        result = diagnose_data_attributes(data)

        assert result["node_id_map"]["type"] == "dict"
        assert result["node_id_map"]["is_indexable"] is False


class TestSanitizeForNeighborSampling:
    """Tests for sanitize_for_neighbor_sampling function."""

    def test_removes_list_attributes(self):
        """Should remove list attributes."""
        data = Data(
            x=torch.randn(10, 5),
            edge_index=torch.randint(0, 10, (2, 20)),
            edge_attr=torch.randn(20, 3),
            edge_y=torch.zeros(20, dtype=torch.long),
        )
        data.node_ids = ["a", "b", "c"]

        sanitized, removed = sanitize_for_neighbor_sampling(data, log_removed=False)

        assert "node_ids" in removed
        assert removed["node_ids"] == ["a", "b", "c"]
        assert not hasattr(sanitized, "node_ids")

    def test_removes_dict_attributes(self):
        """Should remove dict attributes."""
        data = Data(
            x=torch.randn(10, 5),
            edge_index=torch.randint(0, 10, (2, 20)),
            edge_attr=torch.randn(20, 3),
            edge_y=torch.zeros(20, dtype=torch.long),
        )
        data.node_id_map = {"a": 0, "b": 1}

        sanitized, removed = sanitize_for_neighbor_sampling(data, log_removed=False)

        assert "node_id_map" in removed
        assert not hasattr(sanitized, "node_id_map")

    def test_preserves_critical_tensors(self):
        """Should preserve critical tensor attributes."""
        data = Data(
            x=torch.randn(10, 5),
            edge_index=torch.randint(0, 10, (2, 20)),
            edge_attr=torch.randn(20, 3),
            edge_y=torch.zeros(20, dtype=torch.long),
            edge_ts=torch.arange(20, dtype=torch.float64),
        )
        data.node_ids = ["a", "b", "c"]

        sanitized, _ = sanitize_for_neighbor_sampling(data, log_removed=False)

        assert hasattr(sanitized, "x")
        assert hasattr(sanitized, "edge_index")
        assert hasattr(sanitized, "edge_attr")
        assert hasattr(sanitized, "edge_y")
        assert hasattr(sanitized, "edge_ts")

    def test_loader_works_after_sanitization(self):
        """After sanitization, LinkNeighborLoader should work without errors."""
        # Create a minimal valid graph
        num_nodes = 10
        num_edges = 20

        data = Data(
            x=torch.randn(num_nodes, 5),
            edge_index=torch.randint(0, num_nodes, (2, num_edges)),
            edge_attr=torch.randn(num_edges, 3),
            edge_y=torch.zeros(num_edges, dtype=torch.long),
        )
        # Add non-tensor attributes that would break the loader
        data.node_ids = [f"node_{i}" for i in range(num_nodes)]
        data.node_id_map = {f"node_{i}": i for i in range(num_nodes)}

        # Sanitize
        sanitized, removed = sanitize_for_neighbor_sampling(data, log_removed=False)

        assert "node_ids" in removed
        assert "node_id_map" in removed

        # Now try creating a LinkNeighborLoader - should NOT raise
        try:
            loader = LinkNeighborLoader(
                sanitized,
                num_neighbors=[5, 5],
                edge_label_index=sanitized.edge_index[:, :5],
                edge_label=torch.zeros(5),
                batch_size=2,
                shuffle=False,
            )
            # Try to iterate one batch
            batch = next(iter(loader))
            assert batch is not None
        except ValueError as e:
            pytest.fail(f"LinkNeighborLoader raised error after sanitization: {e}")


class TestValidateDataForNeighborSampling:
    """Tests for validate_data_for_neighbor_sampling function."""

    def test_raises_on_non_tensor_attrs(self):
        """Should raise ValueError when non-tensor attributes are present."""
        data = Data(
            x=torch.randn(10, 5),
            edge_index=torch.randint(0, 10, (2, 20)),
        )
        data.node_ids = ["a", "b", "c"]

        with pytest.raises(ValueError) as exc_info:
            validate_data_for_neighbor_sampling(data)

        assert "node_ids" in str(exc_info.value)
        assert "non-indexable" in str(exc_info.value).lower()

    def test_passes_on_clean_data(self):
        """Should pass when all attributes are tensors."""
        data = Data(
            x=torch.randn(10, 5),
            edge_index=torch.randint(0, 10, (2, 20)),
            edge_attr=torch.randn(20, 3),
            edge_y=torch.zeros(20, dtype=torch.long),
        )

        # Should not raise
        validate_data_for_neighbor_sampling(data)
