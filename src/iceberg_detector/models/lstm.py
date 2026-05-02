"""LSTM-based sequential detector for iceberg order detection.

This module implements an LSTM neural network using PyTorch for detecting
iceberg orders based on temporal patterns in order book and trade sequences.
"""

import logging
import pickle
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset

from ..data.models import OrderBook, Trade
from .detection import (
    BaseDetector,
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    IcebergPattern,
)

logger = logging.getLogger(__name__)


class AttentionLayer(nn.Module):
    """Attention mechanism for LSTM interpretability."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(
        self, lstm_output: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply attention to LSTM output.

        Args:
            lstm_output: LSTM output [batch_size, seq_len, hidden_dim]
            lengths: Sequence lengths [batch_size]

        Returns:
            Tuple of (weighted_output, attention_weights)
        """
        # Calculate attention scores
        attention_scores = self.attention(lstm_output)  # [batch_size, seq_len, 1]
        attention_scores = attention_scores.squeeze(-1)  # [batch_size, seq_len]

        # Create mask for variable lengths
        batch_size, max_len = attention_scores.shape
        mask = torch.arange(max_len).expand(batch_size, max_len) < lengths.unsqueeze(1)
        mask = mask.to(attention_scores.device)

        # Apply mask (set padded positions to very negative values)
        attention_scores = attention_scores.masked_fill(~mask, -1e9)

        # Apply softmax to get attention weights
        attention_weights = torch.softmax(
            attention_scores, dim=1
        )  # [batch_size, seq_len]

        # Apply attention to LSTM output
        weighted_output = torch.bmm(
            attention_weights.unsqueeze(1),  # [batch_size, 1, seq_len]
            lstm_output,  # [batch_size, seq_len, hidden_dim]
        ).squeeze(
            1
        )  # [batch_size, hidden_dim]

        return weighted_output, attention_weights


class LSTMIcebergModel(nn.Module):
    """LSTM neural network for iceberg detection."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_attention: bool = True,
        bidirectional: bool = True,
    ):
        """Initialize LSTM model.

        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension size
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            use_attention: Whether to use attention mechanism
            bidirectional: Whether to use bidirectional LSTM
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_attention = use_attention
        self.bidirectional = bidirectional

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True,
        )

        # Calculate effective hidden dimension
        effective_hidden_dim = hidden_dim * (2 if bidirectional else 1)

        # Attention layer
        if use_attention:
            self.attention = AttentionLayer(effective_hidden_dim)

        # Classification layers
        self.dropout_layer = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(effective_hidden_dim, effective_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(effective_hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass through the network.

        Args:
            x: Input sequences [batch_size, seq_len, input_dim]
            lengths: Sequence lengths [batch_size]

        Returns:
            Tuple of (predictions, attention_weights)
        """
        batch_size, seq_len, _ = x.shape

        # Pack sequences for efficient processing
        packed_input = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        # LSTM forward pass
        packed_output, (hidden, cell) = self.lstm(packed_input)

        # Unpack sequences
        lstm_output, _ = pad_packed_sequence(packed_output, batch_first=True)

        attention_weights = None

        if self.use_attention:
            # Apply attention mechanism
            sequence_representation, attention_weights = self.attention(
                lstm_output, lengths
            )
        else:
            # Use final hidden state (sum bidirectional states if applicable)
            if self.bidirectional:
                # Combine forward and backward final hidden states
                sequence_representation = torch.cat([hidden[-2], hidden[-1]], dim=1)
            else:
                sequence_representation = hidden[-1]

        # Apply dropout and classification
        output = self.dropout_layer(sequence_representation)
        predictions = self.classifier(output).squeeze(-1)

        return predictions, attention_weights


class SequenceDataset(Dataset):
    """Dataset for sequence data with variable lengths."""

    def __init__(self, sequences: list[np.ndarray], labels: list[int]):
        """Initialize dataset.

        Args:
            sequences: List of feature sequences
            labels: List of binary labels
        """
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get item from dataset.

        Returns:
            Tuple of (sequence, length, label)
        """
        sequence_array = np.asarray(self.sequences[idx], dtype=np.float32).copy()
        sequence = torch.from_numpy(sequence_array)
        length = torch.tensor(len(self.sequences[idx]), dtype=torch.long)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        return sequence, length, label


def collate_sequences(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate function for variable length sequences.

    Args:
        batch: List of (sequence, length, label) tuples

    Returns:
        Tuple of (padded_sequences, lengths, labels)
    """
    sequences, lengths, labels = zip(*batch, strict=False)

    # Sort by length (descending) for efficient packing
    sorted_batch = sorted(
        zip(sequences, lengths, labels, strict=False), key=lambda x: x[1], reverse=True
    )
    sequences, lengths, labels = zip(*sorted_batch, strict=False)

    # Pad sequences
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0.0)
    lengths = torch.stack(lengths)
    labels = torch.stack(labels)

    return padded_sequences, lengths, labels


class LSTMDetector(BaseDetector):
    """LSTM-based detector for sequential iceberg patterns."""

    def __init__(
        self,
        model_path: Path | None = None,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_attention: bool = True,
        bidirectional: bool = True,
        confidence_threshold: float = 0.7,
        sequence_length: int = 20,
        device: str | None = None,
    ):
        """Initialize LSTM detector.

        Args:
            model_path: Path to saved model (loads if exists)
            hidden_dim: Hidden dimension size
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            use_attention: Whether to use attention mechanism
            bidirectional: Whether to use bidirectional LSTM
            confidence_threshold: Minimum confidence for positive detection
            sequence_length: Maximum sequence length
            device: Device to use ('cuda' or 'cpu', auto-detect if None)
        """
        super().__init__("LSTMDetector")

        # Model configuration
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_attention = use_attention
        self.bidirectional = bidirectional
        self.confidence_threshold = confidence_threshold
        self.sequence_length = sequence_length

        # Device configuration
        if device is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                cuda_available = torch.cuda.is_available()
            self.device = torch.device("cuda" if cuda_available else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Using device: {self.device}")

        # Model components
        self.model: LSTMIcebergModel | None = None
        self.scaler: StandardScaler | None = None
        self.feature_names: list[str] = []

        # Training metadata
        self.is_trained = False
        self.training_accuracy = 0.0
        self.training_date: datetime | None = None
        self.model_path = model_path

        # Performance tracking
        self.prediction_count = 0
        self.total_prediction_time_ms = 0.0
        self.false_positive_count = 0
        self.true_positive_count = 0

        # Sequence buffer for real-time detection
        self.feature_buffer: list[dict[str, float]] = []

        # Load existing model if path provided
        if model_path and model_path.exists():
            self.load_model(model_path)

        logger.info(f"Initialized LSTM detector with {hidden_dim}D hidden layer")

    def prepare_sequences(
        self, features: pd.DataFrame, labels: pd.Series, sequence_length: int = 20
    ) -> tuple[list[np.ndarray], list[int]]:
        """Prepare sequential data from features.

        Args:
            features: Features DataFrame
            labels: Labels series
            sequence_length: Maximum sequence length

        Returns:
            Tuple of (sequences, sequence_labels)
        """
        logger.info(f"Preparing sequences with max length {sequence_length}")

        sequences = []
        sequence_labels = []

        # Convert features to numpy
        feature_matrix = features.to_numpy(dtype=np.float32, copy=True)

        # Create overlapping sequences
        for i in range(len(feature_matrix) - sequence_length + 1):
            sequence = feature_matrix[i : i + sequence_length].copy()

            # Use label from the end of sequence (predicting current state)
            label = labels.iloc[i + sequence_length - 1]

            sequences.append(sequence)
            sequence_labels.append(int(label))

        # Also create shorter sequences from the beginning
        for length in range(5, min(sequence_length, len(feature_matrix))):
            sequence = feature_matrix[:length].copy()
            label = labels.iloc[length - 1]

            sequences.append(sequence)
            sequence_labels.append(int(label))

        logger.info(f"Created {len(sequences)} sequences")
        return sequences, sequence_labels

    def train(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        validation_split: float = 0.2,
        batch_size: int = 32,
        num_epochs: int = 100,
        learning_rate: float = 0.001,
        patience: int = 10,
    ) -> dict[str, Any]:
        """Train the LSTM model.

        Args:
            features: Training features DataFrame
            labels: Training labels (0 = no iceberg, 1 = iceberg)
            validation_split: Fraction of data for validation
            batch_size: Batch size for training
            num_epochs: Maximum number of epochs
            learning_rate: Learning rate
            patience: Early stopping patience

        Returns:
            Training results and metrics
        """
        logger.info(f"Training LSTM on {len(features)} samples")
        start_time = time.perf_counter()

        # Validate inputs
        if len(features) != len(labels):
            raise ValueError("Features and labels must have same length")
        if len(features) < 50:
            logger.warning("Training data is small, may lead to overfitting")

        # Store feature names and input dimension
        self.feature_names = list(features.columns)
        input_dim = len(self.feature_names)
        logger.info(f"Training with {input_dim} features")

        # Scale features
        self.scaler = StandardScaler()
        scaled_features = pd.DataFrame(
            self.scaler.fit_transform(features),
            columns=features.columns,
            index=features.index,
        )

        # Prepare sequences
        sequences, sequence_labels = self.prepare_sequences(
            scaled_features, labels, self.sequence_length
        )

        # Split data
        train_sequences, val_sequences, train_labels, val_labels = train_test_split(
            sequences,
            sequence_labels,
            test_size=validation_split,
            random_state=42,
            stratify=sequence_labels,
        )

        # Create datasets
        train_dataset = SequenceDataset(train_sequences, train_labels)
        val_dataset = SequenceDataset(val_sequences, val_labels)

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_sequences,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_sequences,
        )

        # Initialize model
        self.model = LSTMIcebergModel(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            use_attention=self.use_attention,
            bidirectional=self.bidirectional,
        ).to(self.device)

        # Loss function and optimizer
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

        # Training loop with early stopping
        best_val_loss = float("inf")
        patience_counter = 0
        training_history = []

        for epoch in range(num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_x, batch_lengths, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_lengths = batch_lengths.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()

                outputs, _ = self.model(batch_x, batch_lengths)
                loss = criterion(outputs, batch_y)

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                predictions = (outputs > 0.5).float()
                train_correct += (predictions == batch_y).sum().item()
                train_total += len(batch_y)

            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_x, batch_lengths, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_lengths = batch_lengths.to(self.device)
                    batch_y = batch_y.to(self.device)

                    outputs, _ = self.model(batch_x, batch_lengths)
                    loss = criterion(outputs, batch_y)

                    val_loss += loss.item()
                    predictions = (outputs > 0.5).float()
                    val_correct += (predictions == batch_y).sum().item()
                    val_total += len(batch_y)

            # Calculate metrics
            train_accuracy = train_correct / train_total
            val_accuracy = val_correct / val_total
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)

            training_history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "train_accuracy": train_accuracy,
                    "val_accuracy": val_accuracy,
                }
            )

            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch + 1}: "
                    f"Train Loss: {avg_train_loss:.4f}, "
                    f"Val Loss: {avg_val_loss:.4f}, "
                    f"Train Acc: {train_accuracy:.3f}, "
                    f"Val Acc: {val_accuracy:.3f}"
                )

        # Final evaluation
        final_results = self._evaluate_model(val_loader)

        # Update model state
        self.is_trained = True
        self.training_accuracy = final_results["accuracy"]
        self.training_date = datetime.now(UTC)

        training_time = (time.perf_counter() - start_time) * 1000

        results = {
            "training_samples": len(train_sequences),
            "validation_samples": len(val_sequences),
            "sequence_length": self.sequence_length,
            "input_dim": input_dim,
            "epochs_trained": len(training_history),
            "final_train_accuracy": training_history[-1]["train_accuracy"],
            "final_val_accuracy": training_history[-1]["val_accuracy"],
            "training_time_ms": training_time,
            "training_history": training_history,
            **final_results,
        }

        logger.info(
            f"LSTM training completed - Validation accuracy: {final_results['accuracy']:.3f}"
        )

        return results

    def _evaluate_model(self, val_loader: DataLoader) -> dict[str, Any]:
        """Evaluate model performance on validation data.

        Args:
            val_loader: Validation data loader

        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        all_predictions = []
        all_probabilities = []
        all_labels = []

        with torch.no_grad():
            for batch_x, batch_lengths, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_lengths = batch_lengths.to(self.device)

                outputs, _ = self.model(batch_x, batch_lengths)

                probabilities = outputs.cpu().numpy()
                predictions = (outputs > 0.5).cpu().numpy().astype(int)
                labels = batch_y.cpu().numpy().astype(int)

                all_predictions.extend(predictions)
                all_probabilities.extend(probabilities)
                all_labels.extend(labels)

        # Calculate metrics
        accuracy = np.mean(np.array(all_predictions) == np.array(all_labels))

        try:
            auc_score = roc_auc_score(all_labels, all_probabilities)
        except ValueError:
            auc_score = 0.0

        classification_rep = classification_report(
            all_labels, all_predictions, output_dict=True, zero_division=0
        )
        confusion_mat = confusion_matrix(all_labels, all_predictions)

        return {
            "accuracy": accuracy,
            "auc_score": auc_score,
            "classification_report": classification_rep,
            "confusion_matrix": confusion_mat.tolist(),
        }

    def detect(
        self,
        orderbook: OrderBook,
        features: dict[str, float],
        trade_history: list[Trade],
    ) -> list[DetectionEvent]:
        """Detect icebergs using the trained LSTM model.

        Args:
            orderbook: Current order book snapshot
            features: Computed features for analysis
            trade_history: Recent trade history

        Returns:
            List of detection events
        """
        if not self.is_trained or not self.model or not self.scaler:
            logger.warning("LSTM model not trained, no detections possible")
            return []

        start_time = time.perf_counter()
        detections = []

        try:
            # Add current features to buffer
            self.feature_buffer.append(features.copy())

            # Keep buffer size manageable
            if len(self.feature_buffer) > self.sequence_length:
                self.feature_buffer = self.feature_buffer[-self.sequence_length :]

            # Need minimum sequence length for detection
            if len(self.feature_buffer) < 5:
                return []

            # Prepare sequence for prediction
            sequence = self._prepare_sequence_for_prediction(self.feature_buffer)
            if sequence is None:
                return []

            # Make prediction
            self.model.eval()
            with torch.no_grad():
                # Convert to tensor and add batch dimension
                sequence_tensor = torch.tensor(
                    sequence, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                length_tensor = torch.tensor([len(sequence)], dtype=torch.long).to(
                    self.device
                )

                # Get prediction and attention
                output, attention_weights = self.model(sequence_tensor, length_tensor)
                iceberg_probability = output.item()

            # Check if confident enough for detection
            if iceberg_probability >= self.confidence_threshold:
                # Determine side and properties
                side = self._determine_side(features, orderbook)
                estimated_size, visible_size, price_level = (
                    self._estimate_iceberg_properties(features, orderbook, side)
                )

                # Create detection event
                detection = DetectionEvent(
                    detection_id=f"lstm_{int(time.time() * 1000)}_{orderbook.symbol}",
                    timestamp=datetime.now(UTC),
                    symbol=orderbook.symbol,
                    exchange=orderbook.exchange,
                    method=DetectionMethod.LSTM,
                    confidence=self._map_confidence(iceberg_probability),
                    confidence_score=iceberg_probability,
                    side=side,
                    estimated_size=estimated_size,
                    visible_size=visible_size,
                    price_level=price_level,
                    patterns=self._identify_patterns(features),
                    pattern_scores=self._calculate_pattern_scores(features),
                    market_context=self._create_market_context(orderbook, features),
                    supporting_features=self._get_supporting_features(features),
                    model_outputs={
                        "lstm_probability": iceberg_probability,
                        "sequence_length": len(sequence),
                        "attention_weights": (
                            attention_weights[0].cpu().tolist()
                            if attention_weights is not None
                            else None
                        ),
                        "buffer_size": len(self.feature_buffer),
                    },
                )

                detections.append(detection)
                self.true_positive_count += 1
                logger.debug(
                    f"LSTM detected iceberg with {iceberg_probability:.3f} confidence"
                )

            # Update statistics
            prediction_time = (time.perf_counter() - start_time) * 1000
            self.prediction_count += 1
            self.total_prediction_time_ms += prediction_time

            return detections

        except Exception as e:
            logger.error(f"Error in LSTM detection: {e}")
            return []

    def _prepare_sequence_for_prediction(
        self, feature_buffer: list[dict[str, float]]
    ) -> np.ndarray | None:
        """Prepare feature buffer for prediction.

        Args:
            feature_buffer: Buffer of feature dictionaries

        Returns:
            Scaled feature sequence or None if missing features
        """
        # Check if we have all required features
        for features in feature_buffer:
            missing_features = set(self.feature_names) - set(features.keys())
            if missing_features:
                logger.warning(f"Missing features for prediction: {missing_features}")
                return None

        # Create feature matrix
        feature_matrix = pd.DataFrame(
            [
                {name: features.get(name, 0.0) for name in self.feature_names}
                for features in feature_buffer
            ],
            columns=self.feature_names,
        )

        # Scale features
        scaled_sequence = self.scaler.transform(feature_matrix)

        return np.asarray(scaled_sequence, dtype=np.float32)

    def _determine_side(
        self, features: dict[str, float], orderbook: OrderBook
    ) -> BookSide:
        """Determine which side of the book the iceberg is likely on."""
        bid_pressure = features.get("imbalance_bid_pressure", 0.0)
        ask_pressure = features.get("imbalance_ask_pressure", 0.0)

        if bid_pressure > ask_pressure:
            return BookSide.ASK
        else:
            return BookSide.BID

    def _estimate_iceberg_properties(
        self, features: dict[str, float], orderbook: OrderBook, side: BookSide
    ) -> tuple[float, float, float]:
        """Estimate iceberg size and price properties."""
        clustering_prob = features.get("volume_clustering_iceberg_probability", 0.0)
        trade_size_prob = features.get("trade_size_60s_iceberg_probability", 0.0)

        base_size = 10000.0
        size_multiplier = 1.0 + clustering_prob + trade_size_prob
        estimated_total = base_size * size_multiplier

        visibility_ratio = 0.2
        if trade_size_prob > 0.5:
            visibility_ratio = 0.15

        visible_size = estimated_total * visibility_ratio

        if side == BookSide.BID:
            price_level = float(orderbook.best_bid) if orderbook.best_bid else 0.0
        else:
            price_level = float(orderbook.best_ask) if orderbook.best_ask else 0.0

        return estimated_total, visible_size, price_level

    def _identify_patterns(self, features: dict[str, float]) -> list[IcebergPattern]:
        """Identify iceberg patterns based on feature values."""
        patterns = []

        if features.get("volume_clustering_iceberg_probability", 0.0) > 0.6:
            patterns.append(IcebergPattern.VOLUME_CLUSTERING)

        if features.get("trade_size_60s_iceberg_probability", 0.0) > 0.6:
            patterns.append(IcebergPattern.CONSISTENT_SIZE)

        if features.get("persistence_iceberg_candidates", 0.0) > 0.5:
            patterns.append(IcebergPattern.TIME_PERSISTENCE)

        volume_momentum = features.get("imbalance_volume_momentum", 0.0)
        clustering_gini = features.get("volume_concentration_gini_asymmetry", 0.0)
        if abs(volume_momentum) > 0.3 and clustering_gini > 0.4:
            patterns.append(IcebergPattern.REFILL_PATTERN)

        if not patterns:
            patterns.append(IcebergPattern.CONSISTENT_SIZE)

        return patterns

    def _calculate_pattern_scores(self, features: dict[str, float]) -> dict[str, float]:
        """Calculate individual pattern scores."""
        return {
            "volume_clustering": features.get(
                "volume_clustering_iceberg_probability", 0.0
            ),
            "consistent_size": features.get("trade_size_60s_iceberg_probability", 0.0),
            "time_persistence": features.get("persistence_iceberg_candidates", 0.0),
            "refill_pattern": min(
                abs(features.get("imbalance_volume_momentum", 0.0)),
                features.get("volume_concentration_gini_asymmetry", 0.0),
            ),
        }

    def _create_market_context(
        self, orderbook: OrderBook, features: dict[str, float]
    ) -> dict[str, Any]:
        """Create market context information."""
        return {
            "spread_bps": float(orderbook.spread_bps) if orderbook.spread_bps else 0.0,
            "mid_price": float(orderbook.mid_price) if orderbook.mid_price else 0.0,
            "total_bid_depth": sum(float(level.size) for level in orderbook.bids[:10]),
            "total_ask_depth": sum(float(level.size) for level in orderbook.asks[:10]),
            "volume_imbalance": features.get("imbalance_volume_momentum", 0.0),
            "order_arrival_rate": features.get("imbalance_order_arrival_rate", 0.0),
        }

    def _get_supporting_features(self, features: dict[str, float]) -> dict[str, float]:
        """Get key features that support the detection."""
        key_features = [
            "volume_clustering_iceberg_probability",
            "trade_size_60s_iceberg_probability",
            "persistence_iceberg_candidates",
            "imbalance_volume_momentum",
            "volume_concentration_gini_asymmetry",
        ]

        return {
            name: features.get(name, 0.0) for name in key_features if name in features
        }

    def _map_confidence(self, probability: float) -> DetectionConfidence:
        """Map probability to confidence level."""
        if probability >= 0.9:
            return DetectionConfidence.VERY_HIGH
        elif probability >= 0.8:
            return DetectionConfidence.HIGH
        elif probability >= 0.7:
            return DetectionConfidence.MEDIUM
        else:
            return DetectionConfidence.LOW

    def save_model(self, path: Path) -> None:
        """Save the trained model to disk.

        Args:
            path: Path to save the model
        """
        if not self.is_trained or not self.model:
            raise ValueError("No trained model to save")

        model_data = {
            "model_state_dict": self.model.state_dict(),
            "model_config": {
                "input_dim": len(self.feature_names),
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "use_attention": self.use_attention,
                "bidirectional": self.bidirectional,
            },
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "training_accuracy": self.training_accuracy,
            "training_date": self.training_date,
            "hyperparameters": {
                "confidence_threshold": self.confidence_threshold,
                "sequence_length": self.sequence_length,
                "device": str(self.device),
            },
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model_data, f)

        logger.info(f"Saved LSTM model to {path}")

    def load_model(self, path: Path) -> None:
        """Load a trained model from disk.

        Args:
            path: Path to the saved model
        """
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        with open(path, "rb") as f:
            # SECURITY: Only load models from trusted sources. Pickle files can
            # execute arbitrary code. For untrusted sources, verify file integrity first.
            model_data = pickle.load(f)

        # Load model configuration
        config = model_data["model_config"]
        self.hidden_dim = config["hidden_dim"]
        self.num_layers = config["num_layers"]
        self.dropout = config["dropout"]
        self.use_attention = config["use_attention"]
        self.bidirectional = config["bidirectional"]

        # Initialize model
        self.model = LSTMIcebergModel(
            input_dim=config["input_dim"],
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
            use_attention=self.use_attention,
            bidirectional=self.bidirectional,
        ).to(self.device)

        # Load model weights
        self.model.load_state_dict(model_data["model_state_dict"])

        # Load other components
        self.scaler = model_data["scaler"]
        self.feature_names = model_data["feature_names"]
        self.training_accuracy = model_data["training_accuracy"]
        self.training_date = model_data["training_date"]

        # Update hyperparameters if available
        if "hyperparameters" in model_data:
            hyper = model_data["hyperparameters"]
            self.confidence_threshold = hyper.get(
                "confidence_threshold", self.confidence_threshold
            )
            self.sequence_length = hyper.get("sequence_length", self.sequence_length)

        self.is_trained = True
        logger.info(f"Loaded LSTM model from {path}")
        logger.info(
            f"Model trained on {self.training_date} with accuracy {self.training_accuracy:.3f}"
        )

    def get_detection_statistics(self) -> dict[str, Any]:
        """Get statistics about detection performance."""
        avg_prediction_time = self.total_prediction_time_ms / max(
            self.prediction_count, 1
        )

        return {
            "detector_name": self.name,
            "is_trained": self.is_trained,
            "training_accuracy": self.training_accuracy,
            "training_date": (
                self.training_date.isoformat() if self.training_date else None
            ),
            "prediction_count": self.prediction_count,
            "detection_count": self.detection_count,
            "true_positive_count": self.true_positive_count,
            "false_positive_count": self.false_positive_count,
            "avg_prediction_time_ms": avg_prediction_time,
            "total_prediction_time_ms": self.total_prediction_time_ms,
            "feature_count": len(self.feature_names),
            "sequence_length": self.sequence_length,
            "buffer_size": len(self.feature_buffer),
            "device": str(self.device),
            "model_hyperparameters": {
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "use_attention": self.use_attention,
                "bidirectional": self.bidirectional,
                "confidence_threshold": self.confidence_threshold,
            },
        }

    def reset_statistics(self) -> None:
        """Reset detection statistics."""
        super().reset_statistics()
        self.prediction_count = 0
        self.total_prediction_time_ms = 0.0
        self.false_positive_count = 0
        self.true_positive_count = 0
        self.feature_buffer = []

    def predict_proba(self, features_sequence: list[dict[str, float]]) -> float | None:
        """Get raw probability prediction from sequence.

        Args:
            features_sequence: List of feature dictionaries (sequence)

        Returns:
            Iceberg probability or None if model not ready
        """
        if not self.is_trained or not self.model or not self.scaler:
            return None

        sequence = self._prepare_sequence_for_prediction(features_sequence)
        if sequence is None:
            return None

        try:
            self.model.eval()
            with torch.no_grad():
                sequence_tensor = torch.tensor(
                    sequence, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                length_tensor = torch.tensor([len(sequence)], dtype=torch.long).to(
                    self.device
                )

                outputs, _ = self.model(sequence_tensor, length_tensor)
                probability = outputs.item()

            return probability
        except Exception as e:
            logger.error(f"Error in LSTM probability prediction: {e}")
            return None
