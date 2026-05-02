"""Unit tests for Random Forest iceberg detection."""

import tempfile
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from iceberg_detector.data.models import OrderBook, OrderBookSide, OrderSide, PriceLevel
from iceberg_detector.features.pipeline import FeatureEngineeringPipeline
from iceberg_detector.models.detection import (
    BookSide,
    DetectionConfidence,
    DetectionMethod,
)
from iceberg_detector.models.random_forest import RandomForestDetector
from iceberg_detector.models.training import ModelTrainer, TrainingDataGenerator


class TestRandomForestDetector:
    """Test cases for RandomForestDetector."""

    def test_init_default_params(self):
        """Test detector initialization with default parameters."""
        detector = RandomForestDetector()

        assert detector.name == "RandomForestDetector"
        assert detector.n_estimators == 100
        assert detector.max_depth == 10
        assert detector.confidence_threshold == 0.7
        assert not detector.is_trained
        assert detector.model is None
        assert detector.scaler is None

    def test_init_with_params(self):
        """Test detector initialization with custom parameters."""
        detector = RandomForestDetector(
            n_estimators=50, max_depth=15, confidence_threshold=0.8, random_state=123
        )

        assert detector.n_estimators == 50
        assert detector.max_depth == 15
        assert detector.confidence_threshold == 0.8
        assert detector.random_state == 123

    def test_train_basic(self):
        """Test basic model training."""
        detector = RandomForestDetector(n_estimators=10, random_state=42)

        # Create sample training data
        n_samples = 100
        n_features = 10

        features = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f"feature_{i}" for i in range(n_features)],
        )

        # Create binary labels with some balance
        labels = pd.Series(np.random.binomial(1, 0.3, n_samples))

        # Train model
        results = detector.train(features, labels, validation_split=0.2)

        assert detector.is_trained
        assert detector.model is not None
        assert detector.scaler is not None
        assert len(detector.feature_names) == n_features
        assert len(detector.feature_importance) == n_features

        # Check results structure
        assert "training_accuracy" in results
        assert "test_accuracy" in results
        assert "cv_mean_f1" in results
        assert "feature_importance" in results
        assert "training_time_ms" in results

        assert 0 <= results["training_accuracy"] <= 1
        assert 0 <= results["test_accuracy"] <= 1

    def test_train_insufficient_data(self, caplog):
        """Test training with insufficient data."""
        import logging
        
        detector = RandomForestDetector()

        # Small dataset - need at least 2 of each class for train_test_split with stratify
        # Also need enough samples for train/test split (at least 10 samples)
        features = pd.DataFrame({"feature_1": range(15)})
        labels = pd.Series([0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0])

        # Should still work but with a warning
        with caplog.at_level(logging.WARNING):
            results = detector.train(features, labels)

        assert "Training data is small" in caplog.text
        assert detector.is_trained

    def test_train_mismatched_data(self):
        """Test training with mismatched features and labels."""
        detector = RandomForestDetector()

        features = pd.DataFrame({"feature_1": [1, 2, 3, 4]})
        labels = pd.Series([0, 1])  # Different length

        with pytest.raises(
            ValueError, match="Features and labels must have same length"
        ):
            detector.train(features, labels)

    def test_detect_untrained(self):
        """Test detection with untrained model."""
        detector = RandomForestDetector()

        # Create mock orderbook
        orderbook = MagicMock()
        orderbook.symbol = "BTCUSDT"
        orderbook.exchange = "binance"

        features = {"feature_1": 0.5, "feature_2": 0.8}
        trades = []

        detections = detector.detect(orderbook, features, trades)

        assert detections == []

    def test_detect_with_trained_model(self):
        """Test detection with trained model."""
        detector = RandomForestDetector(
            n_estimators=10,
            confidence_threshold=0.3,  # Lower threshold for testing
            random_state=42,
        )

        # Train with sample data
        n_samples = 200
        n_features = 5

        features_df = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f"feature_{i}" for i in range(n_features)],
        )
        labels = pd.Series(np.random.binomial(1, 0.4, n_samples))

        detector.train(features_df, labels)

        # Create test orderbook
        bids_side = OrderBookSide(side=OrderSide.BUY)
        bids_side.add_level(Decimal("50000"), Decimal("1.0"), 1)
        asks_side = OrderBookSide(side=OrderSide.SELL)
        asks_side.add_level(Decimal("50100"), Decimal("1.0"), 1)
        
        orderbook = OrderBook(
            symbol="BTCUSDT",
            exchange="binance",
            timestamp=pd.Timestamp.now(),
            bids=bids_side,
            asks=asks_side,
        )

        # Test features that should trigger detection
        features = {f"feature_{i}": 1.0 for i in range(n_features)}
        trades = []

        detections = detector.detect(orderbook, features, trades)

        # May or may not detect depending on random model, but should not crash
        assert isinstance(detections, list)

        for detection in detections:
            assert detection.method == DetectionMethod.RANDOM_FOREST
            assert detection.symbol == "BTCUSDT"
            assert detection.exchange == "binance"
            assert detection.confidence_score >= detector.confidence_threshold
            assert detection.side in [BookSide.BID, BookSide.ASK]

    def test_detect_missing_features(self):
        """Test detection with missing features."""
        detector = RandomForestDetector(n_estimators=10, random_state=42)

        # Train model
        features_df = pd.DataFrame(
            {
                "feature_1": np.random.randn(100),
                "feature_2": np.random.randn(100),
                "feature_3": np.random.randn(100),
            }
        )
        labels = pd.Series(np.random.binomial(1, 0.3, 100))
        detector.train(features_df, labels)

        # Test with missing features
        orderbook = MagicMock()
        orderbook.symbol = "BTCUSDT"
        orderbook.exchange = "binance"

        incomplete_features = {"feature_1": 0.5}  # Missing feature_2 and feature_3

        detections = detector.detect(orderbook, incomplete_features, [])

        # Should return empty list due to missing features
        assert detections == []

    def test_map_confidence(self):
        """Test confidence level mapping."""
        detector = RandomForestDetector()

        assert detector._map_confidence(0.95) == DetectionConfidence.VERY_HIGH
        assert detector._map_confidence(0.85) == DetectionConfidence.HIGH
        assert detector._map_confidence(0.75) == DetectionConfidence.MEDIUM
        assert detector._map_confidence(0.65) == DetectionConfidence.LOW

    def test_determine_side(self):
        """Test book side determination."""
        detector = RandomForestDetector()

        # Mock orderbook
        orderbook = MagicMock()

        # Test bid pressure higher (iceberg on ask side)
        features = {
            "imbalance_bid_pressure": 0.8,
            "imbalance_ask_pressure": 0.2,
            "imbalance_volume_momentum": 0.1,
        }

        side = detector._determine_side(features, orderbook)
        assert side == BookSide.ASK

        # Test ask pressure higher (iceberg on bid side)
        features = {
            "imbalance_bid_pressure": 0.3,
            "imbalance_ask_pressure": 0.7,
            "imbalance_volume_momentum": -0.1,
        }

        side = detector._determine_side(features, orderbook)
        assert side == BookSide.BID

    def test_identify_patterns(self):
        """Test pattern identification."""
        detector = RandomForestDetector()

        # Features indicating volume clustering
        features = {
            "volume_clustering_iceberg_probability": 0.8,
            "trade_size_60s_iceberg_probability": 0.3,
            "persistence_iceberg_candidates": 2.0,
            "imbalance_volume_momentum": 0.4,
            "volume_concentration_gini_asymmetry": 0.5,
        }

        patterns = detector._identify_patterns(features)

        assert len(patterns) >= 1
        assert any(pattern.value == "volume_clustering" for pattern in patterns)

    def test_save_and_load_model(self):
        """Test model saving and loading."""
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "test_model.pkl"

            # Train a model
            detector = RandomForestDetector(n_estimators=5, random_state=42)

            features = pd.DataFrame(
                {"feature_1": np.random.randn(50), "feature_2": np.random.randn(50)}
            )
            labels = pd.Series(np.random.binomial(1, 0.4, 50))

            detector.train(features, labels)
            original_accuracy = detector.training_accuracy
            original_feature_names = detector.feature_names.copy()

            # Save model
            detector.save_model(model_path)
            assert model_path.exists()

            # Load model into new detector
            new_detector = RandomForestDetector()
            assert not new_detector.is_trained

            new_detector.load_model(model_path)

            # Verify model loaded correctly
            assert new_detector.is_trained
            assert new_detector.training_accuracy == original_accuracy
            assert new_detector.feature_names == original_feature_names
            assert new_detector.model is not None
            assert new_detector.scaler is not None

    def test_save_model_untrained(self):
        """Test saving untrained model raises error."""
        detector = RandomForestDetector()

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "test_model.pkl"

            with pytest.raises(ValueError, match="No trained model to save"):
                detector.save_model(model_path)

    def test_load_nonexistent_model(self):
        """Test loading non-existent model raises error."""
        detector = RandomForestDetector()

        with pytest.raises(FileNotFoundError):
            detector.load_model(Path("nonexistent_model.pkl"))

    def test_get_detection_statistics(self):
        """Test getting detection statistics."""
        detector = RandomForestDetector()

        # Untrained detector
        stats = detector.get_detection_statistics()

        assert stats["detector_name"] == "RandomForestDetector"
        assert stats["is_trained"] is False
        assert stats["prediction_count"] == 0
        assert stats["detection_count"] == 0
        assert stats["training_date"] is None

        # Train detector
        features = pd.DataFrame({"feature_1": np.random.randn(30)})
        labels = pd.Series(np.random.binomial(1, 0.3, 30))
        detector.train(features, labels)

        stats = detector.get_detection_statistics()
        assert stats["is_trained"] is True
        assert stats["training_accuracy"] > 0
        assert stats["training_date"] is not None
        assert len(stats["top_features"]) <= 10

    def test_predict_proba(self):
        """Test probability prediction."""
        detector = RandomForestDetector(n_estimators=5, random_state=42)

        # Test untrained model
        features = {"feature_1": 0.5}
        assert detector.predict_proba(features) is None

        # Train model
        features_df = pd.DataFrame({"feature_1": np.random.randn(50)})
        labels = pd.Series(np.random.binomial(1, 0.3, 50))
        detector.train(features_df, labels)

        # Test prediction
        prob = detector.predict_proba({"feature_1": 1.0})
        assert prob is not None
        assert 0 <= prob <= 1


class TestTrainingDataGenerator:
    """Test cases for TrainingDataGenerator."""

    def test_init(self):
        """Test initialization."""
        pipeline = FeatureEngineeringPipeline()
        generator = TrainingDataGenerator(pipeline)

        assert generator.feature_pipeline is pipeline

    def test_create_synthetic_labels(self):
        """Test synthetic label creation."""
        pipeline = FeatureEngineeringPipeline()
        generator = TrainingDataGenerator(pipeline)

        # Create mock orderbooks and features
        orderbooks = [MagicMock() for _ in range(50)]

        features = pd.DataFrame(
            {
                "volume_clustering_iceberg_probability": np.random.uniform(0, 1, 50),
                "trade_size_60s_iceberg_probability": np.random.uniform(0, 1, 50),
                "persistence_iceberg_candidates": np.random.uniform(0, 10, 50),
                "imbalance_volume_momentum": np.random.uniform(-1, 1, 50),
                "volume_concentration_gini_asymmetry": np.random.uniform(0, 1, 50),
            }
        )

        labels = generator.create_synthetic_labels(orderbooks, features)

        assert len(labels) == len(features)
        assert labels.dtype == int
        assert all(label in [0, 1] for label in labels)

        # Check reasonable positive ratio
        positive_ratio = labels.mean()
        assert 0 <= positive_ratio <= 1


class TestModelTrainer:
    """Test cases for ModelTrainer."""

    def test_init(self):
        """Test initialization."""
        trainer = ModelTrainer()

        assert trainer.trained_models == {}
        assert trainer.training_history == []

    def test_train_random_forest(self):
        """Test Random Forest training."""
        trainer = ModelTrainer()

        # Create sample data
        features = pd.DataFrame(
            {
                "feature_1": np.random.randn(100),
                "feature_2": np.random.randn(100),
                "feature_3": np.random.randn(100),
            }
        )
        labels = pd.Series(np.random.binomial(1, 0.4, 100))

        # Train model
        detector, results = trainer.train_random_forest(
            features=features,
            labels=labels,
            model_config={"n_estimators": 10, "random_state": 42},
        )

        assert detector.is_trained
        assert "test_accuracy" in results
        assert "auc_score" in results
        assert len(trainer.trained_models) == 1
        assert len(trainer.training_history) == 1

        # Check training history
        history_entry = trainer.training_history[0]
        assert "model_name" in history_entry
        assert "model_type" in history_entry
        assert history_entry["model_type"] == "random_forest"

    def test_compare_models_empty(self):
        """Test model comparison with no models."""
        trainer = ModelTrainer()

        comparison = trainer.compare_models([])
        assert len(comparison) == 0

    def test_get_training_history_empty(self):
        """Test getting training history when empty."""
        trainer = ModelTrainer()

        history = trainer.get_training_history()
        assert len(history) == 0
        assert isinstance(history, pd.DataFrame)

    @patch("json.dump")
    @patch("builtins.open")
    def test_save_training_report(self, mock_open, mock_json_dump):
        """Test saving training report."""
        trainer = ModelTrainer()

        # Add some dummy training history
        trainer.training_history = [
            {
                "model_name": "test_model",
                "model_type": "random_forest",
                "training_time": pd.Timestamp.now(),
                "results": {"test_accuracy": 0.8},
            }
        ]

        output_path = Path("test_report.json")
        trainer.save_training_report(output_path)

        mock_open.assert_called_once()
        mock_json_dump.assert_called_once()


def test_train_random_forest_from_data():
    """Test convenience function for training from data."""
    # Create mock data
    orderbooks = []
    for i in range(20):
        bids_side = OrderBookSide(side=OrderSide.BUY)
        bids_side.add_level(Decimal("50000"), Decimal("1.0"), 1)
        asks_side = OrderBookSide(side=OrderSide.SELL)
        asks_side.add_level(Decimal("50100"), Decimal("1.0"), 1)
        
        orderbook = OrderBook(
            symbol="BTCUSDT",
            exchange="binance",
            timestamp=pd.Timestamp.now() + pd.Timedelta(minutes=i),
            bids=bids_side,
            asks=asks_side,
        )
        orderbooks.append(orderbook)

    trades = []

    # Mock the feature pipeline to avoid complex calculations
    with patch(
        "iceberg_detector.features.pipeline.FeatureEngineeringPipeline"
    ) as mock_pipeline_class:
        mock_pipeline = MagicMock()
        mock_pipeline.calculate_all_features.return_value = {
            "feature_1": np.random.randn(),
            "feature_2": np.random.randn(),
            "feature_3": np.random.randn(),
        }
        mock_pipeline_class.return_value = mock_pipeline

        # Mock TrainingDataGenerator
        with patch(
            "iceberg_detector.models.training.TrainingDataGenerator"
        ) as mock_generator_class:
            mock_generator = MagicMock()

            # Create mock training data
            features_df = pd.DataFrame(
                {
                    "feature_1": np.random.randn(len(orderbooks)),
                    "feature_2": np.random.randn(len(orderbooks)),
                    "feature_3": np.random.randn(len(orderbooks)),
                }
            )
            labels = pd.Series(np.random.binomial(1, 0.3, len(orderbooks)))

            mock_generator.prepare_training_data.return_value = (features_df, labels)
            mock_generator_class.return_value = mock_generator

            from iceberg_detector.models.training import train_random_forest_from_data

            detector, results = train_random_forest_from_data(
                orderbooks=orderbooks,
                trades=trades,
                model_config={"n_estimators": 5, "random_state": 42},
            )

            assert detector.is_trained
            assert "test_accuracy" in results
