"""Tests for LSTM-based iceberg detection model.

This module provides comprehensive testing for the LSTM detector including
model architecture, forward pass, training convergence, and detection logic.
"""

import tempfile
import warnings
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch

from iceberg_detector.data.models import (
    OrderBook,
    OrderBookSide,
    OrderSide,
    PriceLevel,
    Trade,
    TradeType,
)
from iceberg_detector.models.detection import DetectionConfidence, DetectionMethod
from iceberg_detector.models.lstm import (
    AttentionLayer,
    LSTMDetector,
    LSTMIcebergModel,
    SequenceDataset,
    collate_sequences,
)


def _cuda_available() -> bool:
    """Check CUDA availability without surfacing environment warnings in collection."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.cuda.is_available()


@pytest.fixture
def sample_features():
    """Sample feature dictionary for testing."""
    return {
        "volume_clustering_iceberg_probability": 0.75,
        "trade_size_60s_iceberg_probability": 0.65,
        "persistence_iceberg_candidates": 3.0,
        "imbalance_volume_momentum": 0.4,
        "imbalance_bid_pressure": 0.6,
        "imbalance_ask_pressure": 0.3,
        "volume_concentration_gini_asymmetry": 0.5,
        "imbalance_order_arrival_rate": 12.5,
    }


@pytest.fixture
def sample_orderbook():
    """Sample order book for testing."""
    bids = OrderBookSide(
        side=OrderSide.BUY,
        levels=[
            PriceLevel(
                price=Decimal("50000"), size=Decimal("1.0"), order_count=1
            ),
            PriceLevel(
                price=Decimal("49999"), size=Decimal("2.0"), order_count=1
            ),
        ],
    )
    asks = OrderBookSide(
        side=OrderSide.SELL,
        levels=[
            PriceLevel(
                price=Decimal("50001"), size=Decimal("1.5"), order_count=1
            ),
            PriceLevel(
                price=Decimal("50002"), size=Decimal("2.5"), order_count=1
            ),
        ],
    )

    return OrderBook(
        symbol="BTC-USDT",
        exchange="binance",
        timestamp=datetime.now(UTC),
        bids=bids,
        asks=asks,
    )


@pytest.fixture
def sample_trades():
    """Sample trade history for testing."""
    return [
        Trade(
            trade_id="trade-1",
            symbol="BTC-USDT",
            price=Decimal("50000.5"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
            exchange="binance",
        )
    ]


@pytest.fixture
def training_data():
    """Sample training data."""
    features = pd.DataFrame(
        {
            "volume_clustering_iceberg_probability": np.random.uniform(0, 1, 60),
            "trade_size_60s_iceberg_probability": np.random.uniform(0, 1, 60),
            "persistence_iceberg_candidates": np.random.uniform(0, 10, 60),
            "imbalance_volume_momentum": np.random.uniform(-1, 1, 60),
            "imbalance_bid_pressure": np.random.uniform(0, 1, 60),
            "imbalance_ask_pressure": np.random.uniform(0, 1, 60),
            "volume_concentration_gini_asymmetry": np.random.uniform(0, 1, 60),
            "imbalance_order_arrival_rate": np.random.uniform(0, 50, 60),
        }
    )

    # Create synthetic labels based on features
    labels = (
        features["volume_clustering_iceberg_probability"] * 0.4
        + features["trade_size_60s_iceberg_probability"] * 0.4
        + features["persistence_iceberg_candidates"] / 10 * 0.2
    ) > 0.6
    labels = labels.astype(int)

    return features, pd.Series(labels)


class TestAttentionLayer:
    """Test attention mechanism."""

    def test_attention_forward(self):
        """Test attention layer forward pass."""
        hidden_dim = 32
        batch_size = 2
        seq_len = 10

        attention = AttentionLayer(hidden_dim)
        lstm_output = torch.randn(batch_size, seq_len, hidden_dim)
        lengths = torch.tensor([8, 6])

        weighted_output, attention_weights = attention(lstm_output, lengths)

        assert weighted_output.shape == (batch_size, hidden_dim)
        assert attention_weights.shape == (batch_size, seq_len)

        # Check attention weights sum to 1 for valid positions
        for i, length in enumerate(lengths):
            valid_weights = attention_weights[i, :length]
            assert torch.isclose(valid_weights.sum(), torch.tensor(1.0), atol=1e-6)

    def test_attention_masking(self):
        """Test that attention properly masks padded positions."""
        hidden_dim = 16
        attention = AttentionLayer(hidden_dim)

        lstm_output = torch.randn(1, 5, hidden_dim)
        lengths = torch.tensor([3])  # Only first 3 positions are valid

        _, attention_weights = attention(lstm_output, lengths)

        # Padded positions (3, 4) should have very low attention
        assert attention_weights[0, 3] < 1e-6
        assert attention_weights[0, 4] < 1e-6


class TestLSTMIcebergModel:
    """Test LSTM model architecture."""

    def test_model_initialization(self):
        """Test model initialization with different configurations."""
        input_dim = 8

        # Test default configuration
        model = LSTMIcebergModel(input_dim=input_dim)
        assert model.input_dim == input_dim
        assert model.hidden_dim == 64
        assert model.num_layers == 2
        assert model.use_attention is True
        assert model.bidirectional is True

        # Test custom configuration
        model = LSTMIcebergModel(
            input_dim=input_dim,
            hidden_dim=32,
            num_layers=1,
            dropout=0.1,
            use_attention=False,
            bidirectional=False,
        )
        assert model.hidden_dim == 32
        assert model.num_layers == 1
        assert model.dropout == 0.1
        assert model.use_attention is False
        assert model.bidirectional is False

    def test_model_forward_with_attention(self):
        """Test forward pass with attention mechanism."""
        input_dim = 8
        batch_size = 2
        seq_len = 10

        model = LSTMIcebergModel(input_dim=input_dim, use_attention=True)

        x = torch.randn(batch_size, seq_len, input_dim)
        lengths = torch.tensor([8, 6])

        predictions, attention_weights = model(x, lengths)

        assert predictions.shape == (batch_size,)
        assert attention_weights is not None
        assert attention_weights.shape == (batch_size, lengths.max().item())
        assert torch.all((predictions >= 0) & (predictions <= 1))

    def test_model_forward_without_attention(self):
        """Test forward pass without attention mechanism."""
        input_dim = 8
        batch_size = 2
        seq_len = 10

        model = LSTMIcebergModel(
            input_dim=input_dim, use_attention=False, bidirectional=False
        )

        x = torch.randn(batch_size, seq_len, input_dim)
        lengths = torch.tensor([8, 6])

        predictions, attention_weights = model(x, lengths)

        assert predictions.shape == (batch_size,)
        assert attention_weights is None
        assert torch.all((predictions >= 0) & (predictions <= 1))

    def test_model_different_sequence_lengths(self):
        """Test model with various sequence lengths."""
        input_dim = 4
        model = LSTMIcebergModel(input_dim=input_dim, hidden_dim=16)

        # Test different sequence lengths
        for seq_len in [1, 5, 15, 25]:
            batch_size = 3
            x = torch.randn(batch_size, seq_len, input_dim)
            lengths = torch.tensor([seq_len, max(1, seq_len - 2), max(1, seq_len - 4)])

            predictions, _ = model(x, lengths)
            assert predictions.shape == (batch_size,)


class TestSequenceDataset:
    """Test sequence dataset functionality."""

    def test_dataset_creation(self):
        """Test dataset creation and access."""
        sequences = [
            np.random.randn(10, 5),
            np.random.randn(8, 5),
            np.random.randn(12, 5),
        ]
        labels = [0, 1, 1]

        dataset = SequenceDataset(sequences, labels)

        assert len(dataset) == 3

        seq, length, label = dataset[0]
        assert seq.shape == (10, 5)
        assert length.item() == 10
        assert label.item() == 0

    def test_collate_sequences(self):
        """Test sequence collation for variable lengths."""
        sequences = [torch.randn(10, 4), torch.randn(6, 4), torch.randn(8, 4)]
        lengths = [torch.tensor(10), torch.tensor(6), torch.tensor(8)]
        labels = [torch.tensor(0.0), torch.tensor(1.0), torch.tensor(1.0)]

        batch = list(zip(sequences, lengths, labels, strict=False))

        padded_sequences, batch_lengths, batch_labels = collate_sequences(batch)

        # Should be sorted by length (descending)
        assert padded_sequences.shape == (3, 10, 4)
        assert batch_lengths.tolist() == [10, 8, 6]
        assert batch_labels.shape == (3,)


class TestLSTMDetector:
    """Test LSTM detector functionality."""

    def test_detector_initialization(self):
        """Test detector initialization."""
        detector = LSTMDetector()

        assert detector.name == "LSTMDetector"
        assert detector.hidden_dim == 64
        assert detector.num_layers == 2
        assert detector.dropout == 0.2
        assert detector.use_attention is True
        assert detector.bidirectional is True
        assert detector.confidence_threshold == 0.7
        assert detector.sequence_length == 20
        assert not detector.is_trained

    def test_detector_custom_config(self):
        """Test detector with custom configuration."""
        detector = LSTMDetector(
            hidden_dim=32,
            num_layers=1,
            dropout=0.1,
            use_attention=False,
            bidirectional=False,
            confidence_threshold=0.8,
            sequence_length=15,
            device="cpu",
        )

        assert detector.hidden_dim == 32
        assert detector.num_layers == 1
        assert detector.dropout == 0.1
        assert detector.use_attention is False
        assert detector.bidirectional is False
        assert detector.confidence_threshold == 0.8
        assert detector.sequence_length == 15
        assert detector.device == torch.device("cpu")

    def test_sequence_preparation(self, training_data):
        """Test sequence preparation from features."""
        features, labels = training_data
        detector = LSTMDetector(sequence_length=10)

        sequences, sequence_labels = detector.prepare_sequences(features, labels, 10)

        assert len(sequences) > 0
        assert len(sequences) == len(sequence_labels)
        assert all(isinstance(seq, np.ndarray) for seq in sequences)
        assert all(isinstance(label, int) for label in sequence_labels)

    def test_training_small_dataset(self, training_data):
        """Test training with small dataset."""
        features, labels = training_data
        detector = LSTMDetector(hidden_dim=16, num_layers=1, sequence_length=5)

        # Train with minimal epochs for testing
        results = detector.train(
            features=features, labels=labels, num_epochs=2, batch_size=16, patience=2
        )

        assert detector.is_trained
        assert "training_samples" in results
        assert "validation_samples" in results
        assert "epochs_trained" in results
        assert "final_val_accuracy" in results
        assert results["epochs_trained"] <= 2

    def test_detection_untrained(
        self, sample_orderbook, sample_features, sample_trades
    ):
        """Test detection with untrained model."""
        detector = LSTMDetector()

        detections = detector.detect(sample_orderbook, sample_features, sample_trades)

        assert detections == []

    def test_detection_with_trained_model(
        self, training_data, sample_orderbook, sample_features, sample_trades
    ):
        """Test detection with trained model."""
        features, labels = training_data
        detector = LSTMDetector(hidden_dim=16, num_layers=1, sequence_length=5)

        # Quick training
        detector.train(features=features, labels=labels, num_epochs=1, batch_size=16)

        # Add some features to buffer to create sequence
        for _ in range(6):
            detector.feature_buffer.append(sample_features.copy())

        detections = detector.detect(sample_orderbook, sample_features, sample_trades)

        # Detection may or may not occur depending on confidence threshold
        assert isinstance(detections, list)

        for detection in detections:
            assert detection.method == DetectionMethod.LSTM
            assert detection.symbol == sample_orderbook.symbol
            assert detection.exchange == sample_orderbook.exchange

    def test_feature_buffer_management(self, sample_features):
        """Test feature buffer size management."""
        detector = LSTMDetector(sequence_length=5)
        detector.is_trained = True
        detector.feature_names = list(sample_features.keys())
        detector.scaler = MagicMock()
        detector.scaler.transform.side_effect = lambda values: np.asarray(values)
        detector.model = MagicMock()
        detector.model.eval.return_value = None
        detector.model.return_value = (torch.tensor([0.0]), None)

        # Add more features than sequence length
        for i in range(10):
            modified_features = sample_features.copy()
            modified_features["test_feature"] = i
            detector.feature_buffer.append(modified_features)

        detector.detect(MagicMock(symbol="BTC-USDT", exchange="binance"), sample_features, [])

        # Buffer should be limited to sequence_length once detect manages it
        assert len(detector.feature_buffer) == 5
        assert detector.feature_buffer[0]["test_feature"] == 6
        assert detector.feature_buffer[-2]["test_feature"] == 9
        assert "test_feature" not in detector.feature_buffer[-1]

    def test_predict_proba(self, training_data):
        """Test probability prediction."""
        features, labels = training_data
        detector = LSTMDetector(hidden_dim=16, num_layers=1, sequence_length=5)

        # Train model
        detector.train(features=features, labels=labels, num_epochs=1, batch_size=16)

        # Create feature sequence
        feature_sequence = []
        for i in range(5):
            feature_dict = {col: features.iloc[i][col] for col in features.columns}
            feature_sequence.append(feature_dict)

        probability = detector.predict_proba(feature_sequence)

        assert probability is not None
        assert 0 <= probability <= 1

    def test_model_save_and_load(self, training_data):
        """Test model saving and loading."""
        features, labels = training_data

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "test_model.pkl"

            # Train and save model
            detector1 = LSTMDetector(hidden_dim=16, num_layers=1, sequence_length=5)
            detector1.train(
                features=features, labels=labels, num_epochs=1, batch_size=16
            )
            detector1.save_model(model_path)

            assert model_path.exists()

            # Load model in new detector
            detector2 = LSTMDetector(model_path=model_path)

            assert detector2.is_trained
            assert detector2.feature_names == detector1.feature_names
            assert detector2.hidden_dim == detector1.hidden_dim
            assert detector2.num_layers == detector1.num_layers

    def test_statistics_tracking(
        self, training_data, sample_orderbook, sample_features, sample_trades
    ):
        """Test statistics tracking."""
        features, labels = training_data
        detector = LSTMDetector(hidden_dim=16, num_layers=1, sequence_length=5)
        detector.train(features=features, labels=labels, num_epochs=1, batch_size=16)

        # Make some predictions
        for _ in range(3):
            detector.feature_buffer.append(sample_features.copy())
            detector.detect(sample_orderbook, sample_features, sample_trades)

        stats = detector.get_detection_statistics()

        assert stats["detector_name"] == "LSTMDetector"
        assert stats["is_trained"] is True
        assert stats["prediction_count"] >= 1  # At least one prediction made
        assert "avg_prediction_time_ms" in stats
        assert stats["device"] == str(detector.device)
        assert stats["sequence_length"] == detector.sequence_length

    def test_reset_statistics(self):
        """Test statistics reset."""
        detector = LSTMDetector()
        detector.prediction_count = 10
        detector.total_prediction_time_ms = 100.0
        detector.detection_count = 5
        detector.feature_buffer = [{"test": 1}, {"test": 2}]

        detector.reset_statistics()

        assert detector.prediction_count == 0
        assert detector.total_prediction_time_ms == 0.0
        assert detector.detection_count == 0
        assert len(detector.feature_buffer) == 0

    @patch("torch.cuda.is_available")
    def test_device_auto_detection(self, mock_cuda_available):
        """Test automatic device detection."""
        mock_cuda_available.return_value = True
        detector = LSTMDetector()
        assert detector.device.type == "cuda"

        mock_cuda_available.return_value = False
        detector = LSTMDetector()
        assert detector.device.type == "cpu"

    def test_missing_features_handling(self, sample_orderbook, sample_trades):
        """Test handling of missing features."""
        detector = LSTMDetector()
        detector.feature_names = ["feature1", "feature2", "feature3"]

        # Features missing some expected features
        incomplete_features = {"feature1": 0.5, "feature2": 0.3}

        detections = detector.detect(
            sample_orderbook, incomplete_features, sample_trades
        )
        assert detections == []

    def test_pattern_identification(self, sample_features):
        """Test pattern identification logic."""
        detector = LSTMDetector()

        # Test with strong signals
        strong_features = sample_features.copy()
        strong_features["volume_clustering_iceberg_probability"] = 0.8
        strong_features["trade_size_60s_iceberg_probability"] = 0.7
        strong_features["persistence_iceberg_candidates"] = 8.0

        patterns = detector._identify_patterns(strong_features)

        assert len(patterns) > 0
        from iceberg_detector.models.detection import IcebergPattern

        assert IcebergPattern.VOLUME_CLUSTERING in patterns
        assert IcebergPattern.CONSISTENT_SIZE in patterns

    def test_confidence_mapping(self):
        """Test confidence level mapping."""
        detector = LSTMDetector()

        assert detector._map_confidence(0.95) == DetectionConfidence.VERY_HIGH
        assert detector._map_confidence(0.85) == DetectionConfidence.HIGH
        assert detector._map_confidence(0.75) == DetectionConfidence.MEDIUM
        assert detector._map_confidence(0.65) == DetectionConfidence.LOW


@pytest.mark.slow
class TestLSTMTrainingConvergence:
    """Test LSTM training convergence with larger datasets."""

    def test_training_convergence(self):
        """Test that training converges and improves accuracy."""
        # Create larger synthetic dataset
        n_samples = 500
        n_features = 8

        features = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f"feature_{i}" for i in range(n_features)],
        )

        # Create meaningful labels based on feature combinations
        labels = ((features["feature_0"] + features["feature_1"]) > 0).astype(int)

        detector = LSTMDetector(
            hidden_dim=32, num_layers=2, sequence_length=10, dropout=0.1
        )

        results = detector.train(
            features=features, labels=labels, num_epochs=20, batch_size=32, patience=10
        )

        assert detector.is_trained
        assert results["final_val_accuracy"] > 0.5  # Should be better than random

        # Check that training improved over time
        history = results["training_history"]
        initial_val_acc = history[0]["val_accuracy"]
        final_val_acc = history[-1]["val_accuracy"]

        # Allow for some variability in small test datasets
        assert final_val_acc >= initial_val_acc - 0.1


@pytest.mark.gpu
class TestLSTMGPUSupport:
    """Test GPU support (only runs if GPU available)."""

    @pytest.mark.skipif(not _cuda_available(), reason="GPU not available")
    def test_gpu_training(self, training_data):
        """Test training on GPU."""
        features, labels = training_data

        detector = LSTMDetector(
            hidden_dim=16, num_layers=1, sequence_length=5, device="cuda"
        )

        assert detector.device.type == "cuda"

        results = detector.train(
            features=features, labels=labels, num_epochs=3, batch_size=16
        )

        assert detector.is_trained
        assert detector.model.lstm.weight_ih_l0.is_cuda

    @pytest.mark.skipif(not _cuda_available(), reason="GPU not available")
    def test_gpu_inference(
        self, training_data, sample_orderbook, sample_features, sample_trades
    ):
        """Test inference on GPU."""
        features, labels = training_data

        detector = LSTMDetector(
            hidden_dim=16, num_layers=1, sequence_length=5, device="cuda"
        )

        detector.train(features=features, labels=labels, num_epochs=3, batch_size=16)

        # Add features to buffer
        for _ in range(6):
            detector.feature_buffer.append(sample_features.copy())

        detections = detector.detect(sample_orderbook, sample_features, sample_trades)

        # Should work without errors on GPU
        assert isinstance(detections, list)


if __name__ == "__main__":
    pytest.main([__file__])
