"""Test that core modules import correctly without errors."""

import pytest


class TestDataImports:
    """Test aml_ml.data module imports."""

    def test_load_dataset_importable(self):
        """load_dataset should be importable from aml_ml.data."""
        from aml_ml.data import load_dataset
        assert callable(load_dataset)

    def test_load_processed_importable(self):
        """load_processed should be importable from aml_ml.data."""
        from aml_ml.data import load_processed
        assert callable(load_processed)

    def test_schema_imports(self):
        """Schema definitions should be importable from aml_ml.data."""
        from aml_ml.data import (
            TRANSACTION_SCHEMA,
            ACCOUNT_SCHEMA,
            LABEL_SCHEMA,
            DatasetInfo,
            validate_transaction_df,
            validate_account_df,
        )
        assert TRANSACTION_SCHEMA is not None
        assert ACCOUNT_SCHEMA is not None
        assert LABEL_SCHEMA is not None

    def test_split_imports(self):
        """Split functions should be importable from aml_ml.data."""
        from aml_ml.data import (
            create_train_val_test_split,
            create_temporal_split,
        )
        assert callable(create_train_val_test_split)
        assert callable(create_temporal_split)

    def test_data_module_all_exports(self):
        """All items in __all__ should be importable."""
        import aml_ml.data as data_module
        for name in data_module.__all__:
            assert hasattr(data_module, name), f"Missing export: {name}"


class TestTrainImports:
    """Test aml_ml.train module imports."""

    def test_trainer_imports(self):
        """Trainer functions should be importable from aml_ml.train."""
        from aml_ml.train import (
            train_tabular_model,
            evaluate_model,
        )
        assert callable(train_tabular_model)
        assert callable(evaluate_model)

    def test_split_imports(self):
        """Split functions should be importable from aml_ml.train."""
        from aml_ml.train import (
            create_splits,
            create_temporal_split,
            create_stratified_split,
            SplitInfo,
            save_split_info,
            load_split_info,
            prepare_splits,
        )
        assert callable(create_splits)

    def test_baseline_imports(self):
        """Baseline training functions should be importable from aml_ml.train."""
        from aml_ml.train import (
            get_baseline_models,
            get_gradient_boosting_model,
            train_and_evaluate,
            train_gradient_boosting,
            run_tabular_baselines,
            ModelMetrics,
            save_metrics,
        )
        assert callable(get_baseline_models)
        assert callable(get_gradient_boosting_model)
        assert callable(train_gradient_boosting)

    def test_train_module_all_exports(self):
        """All items in __all__ should be importable."""
        import aml_ml.train as train_module
        for name in train_module.__all__:
            assert hasattr(train_module, name), f"Missing export: {name}"


class TestUtilsImports:
    """Test aml_ml.utils module imports."""

    def test_config_imports(self):
        """Config classes should be importable from aml_ml.utils."""
        from aml_ml.utils import (
            Config,
            DataConfig,
            ModelConfig,
            TrainConfig,
            load_config,
        )
        assert Config is not None

    def test_logging_imports(self):
        """Logging utilities should be importable from aml_ml.utils."""
        from aml_ml.utils import get_logger, setup_logging
        assert callable(get_logger)
        assert callable(setup_logging)

    def test_metrics_imports(self):
        """Metrics utilities should be importable from aml_ml.utils."""
        from aml_ml.utils import (
            ClassificationMetrics,
            compute_classification_metrics,
            compute_roc_auc,
            compute_pr_auc,
        )
        assert callable(compute_classification_metrics)

    def test_paths_imports(self):
        """Path utilities should be importable from aml_ml.utils."""
        from aml_ml.utils import (
            RepoRootNotFoundError,
            get_repo_root,
            get_repo_root_or_none,
            get_data_root,
            get_datasets_root,
            get_experiments_root,
            get_models_root,
            get_checkpoints_root,
            get_exported_models_root,
            ensure_data_dirs,
            print_paths,
        )
        assert callable(get_repo_root)
        assert callable(get_datasets_root)

    def test_paths_resolve_consistently(self):
        """Path functions should return consistent paths within the repo."""
        from aml_ml.utils import (
            get_repo_root,
            get_data_root,
            get_datasets_root,
            get_experiments_root,
            get_models_root,
        )
        repo_root = get_repo_root()
        assert get_data_root() == repo_root / "data"
        assert get_datasets_root() == repo_root / "data" / "datasets"
        assert get_experiments_root() == repo_root / "data" / "experiments"
        assert get_models_root() == repo_root / "data" / "models"


class TestModelsImports:
    """Test aml_ml.models module imports."""

    def test_tabular_model_imports(self):
        """Tabular model classes should be importable."""
        from aml_ml.models.tabular import (
            BaseTabularModel,
            RandomForestModel,
            create_tabular_model,
        )
        assert BaseTabularModel is not None
        assert callable(create_tabular_model)


class TestFeaturesImports:
    """Test aml_ml.features module imports."""

    def test_tabular_features_imports(self):
        """Tabular feature extractor should be importable."""
        from aml_ml.features import (
            TabularFeatureExtractor,
            FeatureConfig,
        )
        assert TabularFeatureExtractor is not None

    def test_graph_features_imports(self):
        """Graph feature functions should be importable."""
        from aml_ml.features import (
            build_transaction_graph,
            compute_graph_features,
            GraphFeatureExtractor,
        )
        assert callable(build_transaction_graph)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
