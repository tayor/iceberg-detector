"""Tests for hyperparameter optimization module."""

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from iceberg_detector.models.hyperparameter_optimization import (
    HyperparameterOptimizer,
    optimize_model_hyperparameters,
)


@pytest.fixture
def sample_data():
    """Create sample training data."""
    np.random.seed(42)

    # Generate synthetic features
    n_samples = 200
    n_features = 10

    features = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feature_{i}" for i in range(n_features)],
    )

    # Generate synthetic labels with some pattern
    labels = pd.Series(
        (features["feature_0"] + features["feature_1"] > 0).astype(int), name="label"
    )

    return features, labels


@pytest.fixture
def optimizer():
    """Create hyperparameter optimizer instance."""
    return HyperparameterOptimizer(
        optimization_method="random_search",
        n_trials=5,  # Small number for fast tests
        scoring_metric="accuracy",
    )


class TestHyperparameterOptimizer:
    """Test cases for HyperparameterOptimizer class."""

    def test_init(self):
        """Test optimizer initialization."""
        optimizer = HyperparameterOptimizer(
            optimization_method="grid_search",
            n_trials=10,
            cv_folds=3,
            scoring_metric="f1",
            random_state=42,
        )

        assert optimizer.optimization_method == "grid_search"
        assert optimizer.n_trials == 10
        assert optimizer.cv_folds == 3
        assert optimizer.scoring_metric == "f1"
        assert optimizer.random_state == 42
        assert optimizer.optimization_results == []
        assert optimizer.best_params_history == {}

    def test_init_with_unavailable_method(self):
        """Test initialization with unavailable optimization method."""
        # Mock optuna/scikit-optimize as unavailable
        with patch(
            "iceberg_detector.models.hyperparameter_optimization.OPTUNA_AVAILABLE",
            False,
        ):
            optimizer = HyperparameterOptimizer(optimization_method="optuna")
            assert optimizer.optimization_method == "random_search"

    def test_get_default_rf_param_space(self, optimizer):
        """Test default Random Forest parameter space."""
        param_space = optimizer._get_default_rf_param_space()

        expected_keys = {
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "confidence_threshold",
        }
        assert set(param_space.keys()) == expected_keys

        # Check parameter types and ranges
        assert isinstance(param_space["n_estimators"], list)
        assert isinstance(param_space["max_depth"], list)
        assert None in param_space["max_depth"]  # Should include None option
        assert all(0.0 <= t <= 1.0 for t in param_space["confidence_threshold"])

    def test_get_default_lstm_param_space(self, optimizer):
        """Test default LSTM parameter space."""
        param_space = optimizer._get_default_lstm_param_space()

        expected_keys = {
            "hidden_dim",
            "num_layers",
            "dropout",
            "use_attention",
            "bidirectional",
            "confidence_threshold",
            "sequence_length",
        }
        assert set(param_space.keys()) == expected_keys

        # Check parameter types and ranges
        assert isinstance(param_space["hidden_dim"], list)
        assert isinstance(param_space["use_attention"], list)
        assert all(isinstance(x, bool) for x in param_space["use_attention"])
        assert all(0.0 <= d <= 1.0 for d in param_space["dropout"])

    @patch(
        "iceberg_detector.models.hyperparameter_optimization.RandomForestDetector"
    )
    def test_evaluate_rf_params(self, mock_rf_class, optimizer, sample_data):
        """Test Random Forest parameter evaluation."""
        features, labels = sample_data

        # Mock detector and training results
        mock_detector = Mock()
        mock_detector.train.return_value = {
            "cv_mean_f1": 0.75,
            "test_accuracy": 0.80,
            "auc_score": 0.85,
        }
        mock_rf_class.return_value = mock_detector

        params = {"n_estimators": 100, "max_depth": 10}

        # Test different scoring metrics
        optimizer.scoring_metric = "f1"
        score = optimizer._evaluate_rf_params(params, features, labels, 0.2)
        assert score == 0.75

        optimizer.scoring_metric = "accuracy"
        score = optimizer._evaluate_rf_params(params, features, labels, 0.2)
        assert score == 0.80

        optimizer.scoring_metric = "roc_auc"
        score = optimizer._evaluate_rf_params(params, features, labels, 0.2)
        assert score == 0.85

    @patch(
        "iceberg_detector.models.hyperparameter_optimization.RandomForestDetector"
    )
    def test_evaluate_rf_params_error_handling(
        self, mock_rf_class, optimizer, sample_data
    ):
        """Test Random Forest parameter evaluation error handling."""
        features, labels = sample_data

        # Mock detector to raise exception
        mock_rf_class.side_effect = Exception("Training failed")

        params = {"n_estimators": 100, "max_depth": 10}
        score = optimizer._evaluate_rf_params(params, features, labels, 0.2)
        assert score == 0.0

    @patch("iceberg_detector.models.hyperparameter_optimization.LSTMDetector")
    def test_evaluate_lstm_params(self, mock_lstm_class, optimizer, sample_data):
        """Test LSTM parameter evaluation."""
        features, labels = sample_data

        # Mock detector and training results
        mock_detector = Mock()
        mock_detector.train.return_value = {
            "accuracy": 0.80,
            "auc_score": 0.85,
            "classification_report": {"1": {"f1-score": 0.75}},
        }
        mock_lstm_class.return_value = mock_detector

        params = {"hidden_dim": 64, "num_layers": 2}
        training_config = {"num_epochs": 10, "batch_size": 32}

        # Test different scoring metrics
        optimizer.scoring_metric = "accuracy"
        score = optimizer._evaluate_lstm_params(
            params, features, labels, training_config, 0.2
        )
        assert score == 0.80

        optimizer.scoring_metric = "f1"
        score = optimizer._evaluate_lstm_params(
            params, features, labels, training_config, 0.2
        )
        assert score == 0.75

    @patch(
        "iceberg_detector.models.hyperparameter_optimization.RandomForestDetector"
    )
    def test_grid_search_rf(self, mock_rf_class, optimizer, sample_data):
        """Test grid search for Random Forest."""
        features, labels = sample_data

        # Mock detector to return different scores
        scores = [0.6, 0.8, 0.7, 0.9, 0.5]
        mock_detectors = []
        for score in scores:
            mock_detector = Mock()
            mock_detector.train.return_value = {"test_accuracy": score}
            mock_detectors.append(mock_detector)

        mock_rf_class.side_effect = mock_detectors

        param_space = {
            "n_estimators": [50, 100],
            "max_depth": [5, 10],
            "confidence_threshold": [0.7],
        }

        best_params, results = optimizer._grid_search_rf(
            features, labels, param_space, 0.2
        )

        # Should find the best score (0.9)
        assert results["best_score"] == 0.9
        assert len(results["trial_results"]) == 4  # 2x2x1 = 4 combinations
        assert "params" in results["trial_results"][0]
        assert "score" in results["trial_results"][0]

    @patch(
        "iceberg_detector.models.hyperparameter_optimization.RandomForestDetector"
    )
    def test_random_search_rf(self, mock_rf_class, optimizer, sample_data):
        """Test random search for Random Forest."""
        features, labels = sample_data

        # Mock detector to return incrementally better scores
        mock_detectors = []
        for i in range(optimizer.n_trials):
            mock_detector = Mock()
            mock_detector.train.return_value = {"test_accuracy": 0.5 + i * 0.1}
            mock_detectors.append(mock_detector)

        mock_rf_class.side_effect = mock_detectors

        param_space = optimizer._get_default_rf_param_space()
        best_params, results = optimizer._random_search_rf(
            features, labels, param_space, 0.2
        )

        # Should complete all trials
        assert results["n_trials"] == optimizer.n_trials
        assert len(results["trial_results"]) == optimizer.n_trials
        assert results["best_score"] == 0.5 + (optimizer.n_trials - 1) * 0.1

    @patch(
        "iceberg_detector.models.hyperparameter_optimization.RandomForestDetector"
    )
    def test_optimize_random_forest(self, mock_rf_class, optimizer, sample_data):
        """Test complete Random Forest optimization."""
        features, labels = sample_data

        # Mock detector
        mock_detector = Mock()
        mock_detector.train.return_value = {
            "test_accuracy": 0.85,
            "cv_mean_f1": 0.80,
            "auc_score": 0.90,
        }
        mock_rf_class.return_value = mock_detector

        best_params, results = optimizer.optimize_random_forest(features, labels)

        # Check results structure
        assert isinstance(best_params, dict)
        assert isinstance(results, dict)
        assert "model_type" in results
        assert results["model_type"] == "random_forest"
        assert "best_params" in results
        assert "best_score" in results
        assert "optimization_time_ms" in results
        assert "timestamp" in results

        # Check that results are stored
        assert len(optimizer.optimization_results) == 1
        assert "random_forest" in optimizer.best_params_history

    @patch("iceberg_detector.models.hyperparameter_optimization.LSTMDetector")
    def test_optimize_lstm(self, mock_lstm_class, optimizer, sample_data):
        """Test complete LSTM optimization."""
        features, labels = sample_data

        # Mock detector
        mock_detector = Mock()
        mock_detector.train.return_value = {
            "accuracy": 0.85,
            "auc_score": 0.90,
            "classification_report": {"1": {"f1-score": 0.82}},
        }
        mock_lstm_class.return_value = mock_detector

        best_params, results = optimizer.optimize_lstm(features, labels)

        # Check results structure
        assert isinstance(best_params, dict)
        assert isinstance(results, dict)
        assert results["model_type"] == "lstm"
        assert "best_params" in results
        assert "best_score" in results
        assert "training_config" in results

        # Check that results are stored
        assert len(optimizer.optimization_results) == 1
        assert "lstm" in optimizer.best_params_history

    def test_get_optimization_summary_empty(self, optimizer):
        """Test optimization summary when no results exist."""
        summary = optimizer.get_optimization_summary()
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 0

    def test_get_optimization_summary_with_results(self, optimizer):
        """Test optimization summary with results."""
        # Add mock results
        optimizer.optimization_results = [
            {
                "model_type": "random_forest",
                "method": "random_search",
                "best_score": 0.85,
                "n_trials_completed": 50,
                "optimization_time_ms": 1000,
                "timestamp": pd.Timestamp.now(),
                "best_params": {"n_estimators": 100},
            }
        ]

        summary = optimizer.get_optimization_summary()
        assert len(summary) == 1
        assert summary.iloc[0]["model_type"] == "random_forest"
        assert summary.iloc[0]["best_score"] == 0.85

    def test_save_optimization_results(self, optimizer):
        """Test saving optimization results."""
        # Add mock results
        optimizer.optimization_results = [
            {
                "model_type": "random_forest",
                "method": "random_search",
                "best_score": 0.85,
                "n_trials_completed": 50,
                "optimization_time_ms": 1000,
                "timestamp": pd.Timestamp.now(),
                "best_params": {"n_estimators": 100},
                "param_space": {"n_estimators": [50, 100]},
                "trial_results": [],
            }
        ]
        optimizer.best_params_history = {"random_forest": {"n_estimators": 100}}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            output_path = Path(f.name)

        try:
            optimizer.save_optimization_results(output_path)

            # Check that file was created and contains expected data
            assert output_path.exists()

            with open(output_path) as f:
                data = json.load(f)

            assert "optimization_summary" in data
            assert "best_parameters" in data
            assert "optimization_results" in data
            assert data["best_parameters"]["random_forest"]["n_estimators"] == 100

        finally:
            if output_path.exists():
                output_path.unlink()

    def test_get_best_params(self, optimizer):
        """Test getting best parameters for a model type."""
        optimizer.best_params_history = {
            "random_forest": {"n_estimators": 100},
            "lstm": {"hidden_dim": 64},
        }

        rf_params = optimizer.get_best_params("random_forest")
        assert rf_params == {"n_estimators": 100}

        lstm_params = optimizer.get_best_params("lstm")
        assert lstm_params == {"hidden_dim": 64}

        unknown_params = optimizer.get_best_params("unknown")
        assert unknown_params is None


@patch("iceberg_detector.models.hyperparameter_optimization.RandomForestDetector")
def test_optimize_model_hyperparameters_rf(mock_rf_class, sample_data):
    """Test convenience function for Random Forest optimization."""
    features, labels = sample_data

    # Mock detector
    mock_detector = Mock()
    mock_detector.train.return_value = {"test_accuracy": 0.85, "cv_mean_f1": 0.80}
    mock_rf_class.return_value = mock_detector

    best_params, results = optimize_model_hyperparameters(
        features=features,
        labels=labels,
        model_type="random_forest",
        n_trials=5,
        save_results=False,
    )

    assert isinstance(best_params, dict)
    assert isinstance(results, dict)
    assert results["model_type"] == "random_forest"


@patch("iceberg_detector.models.hyperparameter_optimization.LSTMDetector")
def test_optimize_model_hyperparameters_lstm(mock_lstm_class, sample_data):
    """Test convenience function for LSTM optimization."""
    features, labels = sample_data

    # Mock detector
    mock_detector = Mock()
    mock_detector.train.return_value = {"accuracy": 0.85, "auc_score": 0.90}
    mock_lstm_class.return_value = mock_detector

    best_params, results = optimize_model_hyperparameters(
        features=features,
        labels=labels,
        model_type="lstm",
        n_trials=5,
        save_results=False,
    )

    assert isinstance(best_params, dict)
    assert isinstance(results, dict)
    assert results["model_type"] == "lstm"


def test_optimize_model_hyperparameters_invalid_model():
    """Test convenience function with invalid model type."""
    features = pd.DataFrame({"a": [1, 2, 3]})
    labels = pd.Series([0, 1, 0])

    with pytest.raises(ValueError, match="Unknown model type"):
        optimize_model_hyperparameters(
            features=features,
            labels=labels,
            model_type="invalid_model",
            save_results=False,
        )


def test_hyperparameter_optimizer_invalid_method():
    """Test optimizer with invalid optimization method."""
    with pytest.raises(ValueError, match="Unknown optimization method"):
        optimizer = HyperparameterOptimizer(optimization_method="invalid_method")
        features = pd.DataFrame({"a": [1, 2, 3]})
        labels = pd.Series([0, 1, 0])
        optimizer.optimize_random_forest(features, labels)


@pytest.mark.parametrize("method", ["grid_search", "random_search"])
def test_optimization_methods(method, sample_data):
    """Test different optimization methods."""
    features, labels = sample_data

    with patch(
        "iceberg_detector.models.hyperparameter_optimization.RandomForestDetector"
    ) as mock_rf:
        mock_detector = Mock()
        mock_detector.train.return_value = {"test_accuracy": 0.8}
        mock_rf.return_value = mock_detector

        optimizer = HyperparameterOptimizer(optimization_method=method, n_trials=3)

        best_params, results = optimizer.optimize_random_forest(features, labels)

        assert isinstance(best_params, dict)
        assert results["method"] == method
        assert results["n_trials"] >= 1


class TestIntegration:
    """Integration tests for hyperparameter optimization."""

    @pytest.mark.slow
    def test_end_to_end_rf_optimization(self, sample_data):
        """Test end-to-end Random Forest optimization (integration test)."""
        features, labels = sample_data

        # Use a small parameter space for speed
        param_space = {
            "n_estimators": [10, 20],
            "max_depth": [3, 5],
            "confidence_threshold": [0.7],
        }

        optimizer = HyperparameterOptimizer(
            optimization_method="grid_search", n_trials=10
        )

        best_params, results = optimizer.optimize_random_forest(
            features=features, labels=labels, param_space=param_space
        )

        # Check that optimization completed successfully
        assert isinstance(best_params, dict)
        assert "n_estimators" in best_params
        assert "max_depth" in best_params
        assert results["best_score"] > 0.0
        assert len(optimizer.optimization_results) == 1

    def test_parameter_space_validation(self):
        """Test that parameter spaces contain reasonable values."""
        optimizer = HyperparameterOptimizer()

        # Test Random Forest parameter space
        rf_space = optimizer._get_default_rf_param_space()
        assert all(n > 0 for n in rf_space["n_estimators"])
        assert all(s > 0 for s in rf_space["min_samples_split"])
        assert all(l > 0 for l in rf_space["min_samples_leaf"])

        # Test LSTM parameter space
        lstm_space = optimizer._get_default_lstm_param_space()
        assert all(h > 0 for h in lstm_space["hidden_dim"])
        assert all(l > 0 for l in lstm_space["num_layers"])
        assert all(0 <= d <= 1 for d in lstm_space["dropout"])
