"""Ensemble framework for combining multiple detection models."""

import logging
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from ..data.models import OrderBookSnapshot
from .detection import BaseDetector, DetectionResult
from .registry import ModelRegistry

logger = logging.getLogger(__name__)


class EnsembleStrategy(str, Enum):
    """Strategies for combining model predictions."""

    VOTING = "voting"  # Simple majority voting
    WEIGHTED_VOTING = "weighted_voting"  # Weighted by model performance
    AVERAGING = "averaging"  # Average confidence scores
    STACKING = "stacking"  # Meta-model on top of base models
    MAX_CONFIDENCE = "max_confidence"  # Take prediction with highest confidence
    CONSENSUS = "consensus"  # Require agreement from multiple models
    DYNAMIC = "dynamic"  # Dynamically select based on context


@dataclass
class EnsembleConfig:
    """Configuration for ensemble models."""

    strategy: EnsembleStrategy = EnsembleStrategy.WEIGHTED_VOTING
    model_weights: dict[str, float] | None = None
    consensus_threshold: float = 0.5  # For consensus strategy
    confidence_threshold: float = 0.6  # Minimum confidence to consider
    require_minimum_models: int = 2  # Minimum models that must agree
    use_calibration: bool = True  # Calibrate confidence scores
    fallback_model_id: str | None = None  # Fallback if ensemble fails


class EnsembleDetector(BaseDetector):
    """Ensemble detector that combines multiple models."""

    def __init__(
        self,
        models: list[BaseDetector],
        config: EnsembleConfig | None = None,
        model_names: list[str] | None = None,
    ):
        """Initialize the ensemble detector.

        Args:
            models: List of base models
            config: Ensemble configuration
            model_names: Optional names for the models
        """
        if len(models) < 2:
            raise ValueError("Ensemble requires at least 2 models")

        self.models = models
        self.config = config or EnsembleConfig()
        self.model_names = model_names or [f"model_{i}" for i in range(len(models))]

        # Initialize weights if not provided
        if self.config.model_weights is None:
            self.config.model_weights = {
                name: 1.0 / len(models) for name in self.model_names
            }

        # Calibration parameters (learned during training)
        self.calibration_params: dict[str, tuple[float, float]] = {}
        self.performance_history: dict[str, list[float]] = {
            name: [] for name in self.model_names
        }

    def detect(
        self, order_book: OrderBookSnapshot, features: pd.Series | None = None
    ) -> DetectionResult:
        """Detect iceberg orders using ensemble.

        Args:
            order_book: Current order book snapshot
            features: Pre-computed features (optional)

        Returns:
            Ensemble detection result
        """
        # Collect predictions from all models
        predictions = []
        for i, model in enumerate(self.models):
            try:
                pred = model.detect(order_book, features)
                predictions.append((self.model_names[i], pred))
            except Exception as e:
                logger.warning(f"Model {self.model_names[i]} failed: {e}")
                continue

        if not predictions:
            # All models failed, return negative prediction
            return DetectionResult(
                timestamp=order_book.timestamp,
                symbol=order_book.symbol,
                is_iceberg=False,
                confidence=0.0,
                metadata={"error": "All models failed"},
            )

        # Apply ensemble strategy
        if self.config.strategy == EnsembleStrategy.VOTING:
            result = self._voting_ensemble(predictions, order_book)
        elif self.config.strategy == EnsembleStrategy.WEIGHTED_VOTING:
            result = self._weighted_voting_ensemble(predictions, order_book)
        elif self.config.strategy == EnsembleStrategy.AVERAGING:
            result = self._averaging_ensemble(predictions, order_book)
        elif self.config.strategy == EnsembleStrategy.MAX_CONFIDENCE:
            result = self._max_confidence_ensemble(predictions, order_book)
        elif self.config.strategy == EnsembleStrategy.CONSENSUS:
            result = self._consensus_ensemble(predictions, order_book)
        elif self.config.strategy == EnsembleStrategy.DYNAMIC:
            result = self._dynamic_ensemble(predictions, order_book, features)
        else:
            result = self._weighted_voting_ensemble(predictions, order_book)

        # Add ensemble metadata
        result.metadata["ensemble_strategy"] = self.config.strategy
        result.metadata["models_used"] = len(predictions)
        result.metadata["individual_predictions"] = {
            name: {"is_iceberg": pred.is_iceberg, "confidence": pred.confidence}
            for name, pred in predictions
        }

        return result

    def _voting_ensemble(
        self,
        predictions: list[tuple[str, DetectionResult]],
        order_book: OrderBookSnapshot,
    ) -> DetectionResult:
        """Simple majority voting ensemble.

        Args:
            predictions: List of (model_name, prediction) tuples
            order_book: Current order book snapshot

        Returns:
            Ensemble detection result
        """
        positive_votes = sum(1 for _, pred in predictions if pred.is_iceberg)
        total_votes = len(predictions)

        is_iceberg = positive_votes > total_votes / 2
        confidence = positive_votes / total_votes

        return DetectionResult(
            timestamp=order_book.timestamp,
            symbol=order_book.symbol,
            is_iceberg=is_iceberg,
            confidence=confidence,
            metadata={"positive_votes": positive_votes, "total_votes": total_votes},
        )

    def _weighted_voting_ensemble(
        self,
        predictions: list[tuple[str, DetectionResult]],
        order_book: OrderBookSnapshot,
    ) -> DetectionResult:
        """Weighted voting ensemble.

        Args:
            predictions: List of (model_name, prediction) tuples
            order_book: Current order book snapshot

        Returns:
            Ensemble detection result
        """
        weighted_sum = 0.0
        total_weight = 0.0

        for name, pred in predictions:
            weight = self.config.model_weights.get(name, 1.0)

            # Apply calibration if enabled
            if self.config.use_calibration and name in self.calibration_params:
                alpha, beta = self.calibration_params[name]
                calibrated_confidence = alpha * pred.confidence + beta
            else:
                calibrated_confidence = pred.confidence

            if pred.is_iceberg:
                weighted_sum += weight * calibrated_confidence
            else:
                weighted_sum += weight * (1 - calibrated_confidence)

            total_weight += weight

        if total_weight == 0:
            confidence = 0.5
        else:
            confidence = weighted_sum / total_weight

        is_iceberg = confidence > 0.5

        return DetectionResult(
            timestamp=order_book.timestamp,
            symbol=order_book.symbol,
            is_iceberg=is_iceberg,
            confidence=confidence,
            metadata={"weighted_sum": weighted_sum, "total_weight": total_weight},
        )

    def _averaging_ensemble(
        self,
        predictions: list[tuple[str, DetectionResult]],
        order_book: OrderBookSnapshot,
    ) -> DetectionResult:
        """Average confidence scores ensemble.

        Args:
            predictions: List of (model_name, prediction) tuples
            order_book: Current order book snapshot

        Returns:
            Ensemble detection result
        """
        confidences = []

        for name, pred in predictions:
            # Adjust confidence based on prediction
            conf = pred.confidence if pred.is_iceberg else (1 - pred.confidence)

            # Apply calibration if enabled
            if self.config.use_calibration and name in self.calibration_params:
                alpha, beta = self.calibration_params[name]
                conf = alpha * conf + beta

            confidences.append(conf)

        avg_confidence = np.mean(confidences)
        is_iceberg = avg_confidence > 0.5

        return DetectionResult(
            timestamp=order_book.timestamp,
            symbol=order_book.symbol,
            is_iceberg=is_iceberg,
            confidence=avg_confidence,
            metadata={
                "confidence_std": np.std(confidences),
                "confidence_min": np.min(confidences),
                "confidence_max": np.max(confidences),
            },
        )

    def _max_confidence_ensemble(
        self,
        predictions: list[tuple[str, DetectionResult]],
        order_book: OrderBookSnapshot,
    ) -> DetectionResult:
        """Take prediction with highest confidence.

        Args:
            predictions: List of (model_name, prediction) tuples
            order_book: Current order book snapshot

        Returns:
            Ensemble detection result
        """
        best_prediction = None
        best_confidence = 0.0
        best_model = None

        for name, pred in predictions:
            # Apply calibration if enabled
            conf = pred.confidence
            if self.config.use_calibration and name in self.calibration_params:
                alpha, beta = self.calibration_params[name]
                conf = alpha * conf + beta

            if conf > best_confidence:
                best_confidence = conf
                best_prediction = pred
                best_model = name

        if best_prediction is None:
            # Shouldn't happen, but handle gracefully
            return DetectionResult(
                timestamp=order_book.timestamp,
                symbol=order_book.symbol,
                is_iceberg=False,
                confidence=0.0,
                metadata={},
            )

        return DetectionResult(
            timestamp=order_book.timestamp,
            symbol=order_book.symbol,
            is_iceberg=best_prediction.is_iceberg,
            confidence=best_confidence,
            metadata={
                "selected_model": best_model,
                "original_confidence": best_prediction.confidence,
            },
        )

    def _consensus_ensemble(
        self,
        predictions: list[tuple[str, DetectionResult]],
        order_book: OrderBookSnapshot,
    ) -> DetectionResult:
        """Require consensus among models.

        Args:
            predictions: List of (model_name, prediction) tuples
            order_book: Current order book snapshot

        Returns:
            Ensemble detection result
        """
        # Count positive predictions with sufficient confidence
        positive_count = 0
        confident_predictions = []

        for name, pred in predictions:
            if pred.confidence >= self.config.confidence_threshold:
                confident_predictions.append((name, pred))
                if pred.is_iceberg:
                    positive_count += 1

        # Check if we have enough confident predictions
        if len(confident_predictions) < self.config.require_minimum_models:
            # Not enough confident models
            return DetectionResult(
                timestamp=order_book.timestamp,
                symbol=order_book.symbol,
                is_iceberg=False,
                confidence=0.0,
                metadata={
                    "reason": "Insufficient confident predictions",
                    "confident_models": len(confident_predictions),
                    "required": self.config.require_minimum_models,
                },
            )

        # Check consensus
        consensus_ratio = positive_count / len(confident_predictions)
        is_iceberg = consensus_ratio >= self.config.consensus_threshold

        # Calculate confidence based on agreement level
        if is_iceberg:
            confidence = consensus_ratio
        else:
            confidence = 1 - consensus_ratio

        return DetectionResult(
            timestamp=order_book.timestamp,
            symbol=order_book.symbol,
            is_iceberg=is_iceberg,
            confidence=confidence,
            metadata={
                "consensus_ratio": consensus_ratio,
                "confident_predictions": len(confident_predictions),
                "positive_count": positive_count,
            },
        )

    def _dynamic_ensemble(
        self,
        predictions: list[tuple[str, DetectionResult]],
        order_book: OrderBookSnapshot,
        features: pd.Series | None,
    ) -> DetectionResult:
        """Dynamically select strategy based on context.

        Args:
            predictions: List of (model_name, prediction) tuples
            order_book: Current order book snapshot
            features: Optional features

        Returns:
            Ensemble detection result
        """
        # Analyze model agreement
        agreements = [pred.is_iceberg for _, pred in predictions]
        agreement_ratio = np.mean(agreements)

        # Analyze confidence distribution
        confidences = [pred.confidence for _, pred in predictions]
        confidence_std = np.std(confidences)

        # Select strategy based on context
        if agreement_ratio > 0.8 or agreement_ratio < 0.2:
            # High agreement - use simple voting
            return self._voting_ensemble(predictions, order_book)
        elif confidence_std < 0.1:
            # Similar confidences - use averaging
            return self._averaging_ensemble(predictions, order_book)
        elif len(self.performance_history[self.model_names[0]]) > 10:
            # Have performance history - use weighted voting
            return self._weighted_voting_ensemble(predictions, order_book)
        else:
            # Default to consensus
            return self._consensus_ensemble(predictions, order_book)

    def train(
        self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> None:
        """Train the ensemble (if needed).

        Args:
            X: Training features
            y: Training labels
            sample_weight: Optional sample weights
        """
        # Train base models if they support training
        for i, model in enumerate(self.models):
            if hasattr(model, "train"):
                logger.info(f"Training {self.model_names[i]}")
                model.train(X, y, sample_weight)

        # Calibrate confidence scores if enabled
        if self.config.use_calibration:
            self._calibrate_models(X, y)

    def _calibrate_models(self, X: pd.DataFrame, y: np.ndarray) -> None:
        """Calibrate model confidence scores.

        Args:
            X: Calibration features
            y: Calibration labels
        """
        for i, model in enumerate(self.models):
            name = self.model_names[i]

            # Get predictions
            predictions = []
            for idx in range(len(X)):
                try:
                    # Create mock order book for prediction
                    # In practice, this would use actual order book data
                    pred = model.detect(None, X.iloc[idx])
                    predictions.append(pred.confidence)
                except (AttributeError, TypeError, ValueError):
                    predictions.append(0.5)

            # Fit calibration curve (simple linear)
            if len(predictions) > 10:
                # Group predictions into bins
                n_bins = 10
                bin_edges = np.linspace(0, 1, n_bins + 1)
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

                bin_accuracies = []
                for j in range(n_bins):
                    mask = (predictions >= bin_edges[j]) & (
                        predictions < bin_edges[j + 1]
                    )
                    if np.sum(mask) > 0:
                        bin_accuracies.append(np.mean(y[mask]))
                    else:
                        bin_accuracies.append(bin_centers[j])

                # Fit linear calibration
                alpha, beta = np.polyfit(bin_centers, bin_accuracies, 1)
                self.calibration_params[name] = (alpha, beta)

                logger.info(f"Calibrated {name}: alpha={alpha:.3f}, beta={beta:.3f}")

    def update_weights(self, performance_metrics: dict[str, float]) -> None:
        """Update model weights based on performance.

        Args:
            performance_metrics: Dictionary of model_name -> performance score
        """
        # Normalize weights
        total_performance = sum(performance_metrics.values())

        if total_performance > 0:
            for name in self.model_names:
                if name in performance_metrics:
                    self.config.model_weights[name] = (
                        performance_metrics[name] / total_performance
                    )

        logger.info(f"Updated ensemble weights: {self.config.model_weights}")

    def add_model(self, model: BaseDetector, name: str, weight: float = 1.0) -> None:
        """Add a new model to the ensemble.

        Args:
            model: Model to add
            name: Model name
            weight: Initial weight
        """
        self.models.append(model)
        self.model_names.append(name)
        self.config.model_weights[name] = weight
        self.performance_history[name] = []

        # Re-normalize weights
        total_weight = sum(self.config.model_weights.values())
        for n in self.config.model_weights:
            self.config.model_weights[n] /= total_weight

        logger.info(f"Added model {name} to ensemble")

    def remove_model(self, name: str) -> bool:
        """Remove a model from the ensemble.

        Args:
            name: Model name to remove

        Returns:
            True if successful
        """
        if name not in self.model_names:
            return False

        if len(self.models) <= 2:
            logger.warning("Cannot remove model - ensemble needs at least 2 models")
            return False

        idx = self.model_names.index(name)
        self.models.pop(idx)
        self.model_names.pop(idx)
        del self.config.model_weights[name]
        del self.performance_history[name]

        # Re-normalize weights
        total_weight = sum(self.config.model_weights.values())
        for n in self.config.model_weights:
            self.config.model_weights[n] /= total_weight

        logger.info(f"Removed model {name} from ensemble")
        return True

    def get_feature_importance(self) -> dict[str, float]:
        """Get aggregated feature importance from all models.

        Returns:
            Aggregated feature importance
        """
        aggregated_importance = {}

        for i, model in enumerate(self.models):
            if hasattr(model, "get_feature_importance"):
                importance = model.get_feature_importance()
                weight = self.config.model_weights.get(self.model_names[i], 1.0)

                for feature, value in importance.items():
                    if feature not in aggregated_importance:
                        aggregated_importance[feature] = 0.0
                    aggregated_importance[feature] += weight * value

        # Normalize
        total = sum(aggregated_importance.values())
        if total > 0:
            for feature in aggregated_importance:
                aggregated_importance[feature] /= total

        return aggregated_importance


class EnsembleFactory:
    """Factory for creating ensemble models."""

    @staticmethod
    def create_from_registry(
        registry: ModelRegistry,
        model_ids: list[str],
        config: EnsembleConfig | None = None,
    ) -> EnsembleDetector:
        """Create ensemble from models in registry.

        Args:
            registry: Model registry
            model_ids: List of model IDs to include
            config: Ensemble configuration

        Returns:
            Ensemble detector
        """
        models = []
        model_names = []

        for model_id in model_ids:
            model_version = registry.get_model(model_id)
            if model_version:
                models.append(model_version.load())
                model_names.append(model_id)
            else:
                logger.warning(f"Model {model_id} not found in registry")

        if len(models) < 2:
            raise ValueError("Not enough models found for ensemble")

        return EnsembleDetector(models, config, model_names)

    @staticmethod
    def create_voting_ensemble(
        models: list[BaseDetector], weighted: bool = False
    ) -> EnsembleDetector:
        """Create a voting ensemble.

        Args:
            models: List of models
            weighted: Use weighted voting

        Returns:
            Voting ensemble
        """
        config = EnsembleConfig(
            strategy=(
                EnsembleStrategy.WEIGHTED_VOTING
                if weighted
                else EnsembleStrategy.VOTING
            )
        )
        return EnsembleDetector(models, config)

    @staticmethod
    def create_consensus_ensemble(
        models: list[BaseDetector],
        consensus_threshold: float = 0.7,
        min_models: int = 2,
    ) -> EnsembleDetector:
        """Create a consensus ensemble.

        Args:
            models: List of models
            consensus_threshold: Agreement threshold
            min_models: Minimum models required

        Returns:
            Consensus ensemble
        """
        config = EnsembleConfig(
            strategy=EnsembleStrategy.CONSENSUS,
            consensus_threshold=consensus_threshold,
            require_minimum_models=min_models,
        )
        return EnsembleDetector(models, config)
