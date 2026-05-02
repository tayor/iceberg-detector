"""Random Forest classifier for iceberg order detection.

This module implements a machine learning approach using Random Forest to detect
iceberg orders based on engineered features from order book and trade data.
"""

import logging
import pickle
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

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


class RandomForestDetector(BaseDetector):
    """Random Forest classifier for detecting iceberg orders."""

    def __init__(
        self,
        model_path: Path | None = None,
        n_estimators: int = 100,
        max_depth: int | None = 10,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        random_state: int = 42,
        confidence_threshold: float = 0.7,
    ):
        """Initialize Random Forest detector.

        Args:
            model_path: Path to saved model (loads if exists)
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples required to split node
            min_samples_leaf: Minimum samples required at leaf node
            random_state: Random state for reproducibility
            confidence_threshold: Minimum confidence for positive detection
        """
        super().__init__("RandomForestDetector")

        # Model configuration
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.confidence_threshold = confidence_threshold

        # Model components
        self.model: RandomForestClassifier | None = None
        self.scaler: StandardScaler | None = None
        self.feature_names: list[str] = []
        self.feature_importance: dict[str, float] = {}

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

        # Load existing model if path provided
        if model_path and model_path.exists():
            self.load_model(model_path)

        logger.info(
            f"Initialized Random Forest detector with {n_estimators} estimators"
        )

    def train(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        validation_split: float = 0.2,
        cross_validation_folds: int = 5,
    ) -> dict[str, Any]:
        """Train the Random Forest model.

        Args:
            features: Training features DataFrame
            labels: Training labels (0 = no iceberg, 1 = iceberg)
            validation_split: Fraction of data for validation
            cross_validation_folds: Number of CV folds

        Returns:
            Training results and metrics
        """
        logger.info(f"Training Random Forest on {len(features)} samples")
        start_time = time.perf_counter()

        # Validate inputs
        if len(features) != len(labels):
            raise ValueError("Features and labels must have same length")
        if len(features) < 50:
            logger.warning("Training data is small, may lead to overfitting")

        # Store feature names
        self.feature_names = list(features.columns)
        logger.info(f"Training with {len(self.feature_names)} features")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=validation_split,
            random_state=self.random_state,
            stratify=labels,
        )

        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # Initialize and train model
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=-1,  # Use all cores
            class_weight="balanced",  # Handle class imbalance
        )

        # Train the model
        self.model.fit(X_train_scaled, y_train)

        # Calculate training accuracy
        train_accuracy = self.model.score(X_train_scaled, y_train)
        test_accuracy = self.model.score(X_test_scaled, y_test)

        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train_scaled, y_train, cv=cross_validation_folds, scoring="f1"
        )

        # Feature importance
        self.feature_importance = dict(
            zip(self.feature_names, self.model.feature_importances_, strict=False)
        )

        # Make predictions for detailed metrics
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]

        # Calculate detailed metrics
        classification_rep = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )
        confusion_mat = confusion_matrix(y_test, y_pred)

        # Update model state
        self.is_trained = True
        self.training_accuracy = test_accuracy
        self.training_date = datetime.now(UTC)

        training_time = (time.perf_counter() - start_time) * 1000

        results = {
            "training_samples": len(X_train),
            "test_samples": len(X_test),
            "training_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "cv_mean_f1": np.mean(cv_scores),
            "cv_std_f1": np.std(cv_scores),
            "classification_report": classification_rep,
            "confusion_matrix": confusion_mat.tolist(),
            "feature_importance": self.feature_importance,
            "training_time_ms": training_time,
            "feature_count": len(self.feature_names),
        }

        logger.info(
            f"Training completed - Test accuracy: {test_accuracy:.3f}, "
            f"CV F1: {np.mean(cv_scores):.3f} ± {np.std(cv_scores):.3f}"
        )

        return results

    def detect(
        self,
        orderbook: OrderBook,
        features: dict[str, float],
        trade_history: list[Trade],
    ) -> list[DetectionEvent]:
        """Detect icebergs using the trained Random Forest model.

        Args:
            orderbook: Current order book snapshot
            features: Computed features for analysis
            trade_history: Recent trade history

        Returns:
            List of detection events
        """
        if not self.is_trained or not self.model or not self.scaler:
            logger.warning("Random Forest model not trained, no detections possible")
            return []

        start_time = time.perf_counter()
        detections = []

        try:
            # Prepare features for prediction
            feature_vector = self._prepare_features(features)
            if feature_vector is None:
                return []

            # Make prediction
            prediction_proba = self.model.predict_proba([feature_vector])[0]
            iceberg_probability = prediction_proba[1]  # Probability of iceberg class

            # Check if confident enough for detection
            if iceberg_probability >= self.confidence_threshold:
                # Determine side based on features (simplified heuristic)
                side = self._determine_side(features, orderbook)

                # Estimate iceberg characteristics
                estimated_size, visible_size, price_level = (
                    self._estimate_iceberg_properties(features, orderbook, side)
                )

                # Create detection event
                detection = DetectionEvent(
                    detection_id=f"rf_{int(time.time() * 1000)}_{orderbook.symbol}",
                    timestamp=datetime.now(UTC),
                    symbol=orderbook.symbol,
                    exchange=orderbook.exchange,
                    method=DetectionMethod.RANDOM_FOREST,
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
                        "rf_probability": iceberg_probability,
                        "prediction_probabilities": prediction_proba.tolist(),
                        "feature_contributions": self._calculate_feature_contributions(
                            feature_vector
                        ),
                    },
                )

                detections.append(detection)
                self.true_positive_count += 1
                logger.debug(
                    f"Random Forest detected iceberg with {iceberg_probability:.3f} confidence"
                )

            # Update statistics
            prediction_time = (time.perf_counter() - start_time) * 1000
            self.prediction_count += 1
            self.total_prediction_time_ms += prediction_time

            return detections

        except Exception as e:
            logger.error(f"Error in Random Forest detection: {e}")
            return []

    def _prepare_features(self, features: dict[str, float]) -> np.ndarray | None:
        """Prepare features for model prediction.

        Args:
            features: Dictionary of computed features

        Returns:
            Scaled feature vector or None if missing features
        """
        # Check if we have all required features
        missing_features = set(self.feature_names) - set(features.keys())
        if missing_features:
            logger.warning(f"Missing features for prediction: {missing_features}")
            return None

        # Create feature vector in correct order
        feature_frame = pd.DataFrame(
            [{name: features.get(name, 0.0) for name in self.feature_names}],
            columns=self.feature_names,
        )

        # Scale features
        scaled_features = self.scaler.transform(feature_frame)[0]

        return scaled_features

    def _determine_side(
        self, features: dict[str, float], orderbook: OrderBook
    ) -> BookSide:
        """Determine which side of the book the iceberg is likely on.

        Args:
            features: Computed features
            orderbook: Current order book

        Returns:
            Predicted book side
        """
        # Use imbalance features to determine side
        imbalance = features.get("imbalance_volume_momentum", 0.0)
        bid_pressure = features.get("imbalance_bid_pressure", 0.0)
        ask_pressure = features.get("imbalance_ask_pressure", 0.0)

        # If bid pressure is higher, iceberg likely on ask side (providing liquidity)
        # If ask pressure is higher, iceberg likely on bid side
        if bid_pressure > ask_pressure:
            return BookSide.ASK
        else:
            return BookSide.BID

    def _estimate_iceberg_properties(
        self, features: dict[str, float], orderbook: OrderBook, side: BookSide
    ) -> tuple[float, float, float]:
        """Estimate iceberg size and price properties.

        Args:
            features: Computed features
            orderbook: Current order book
            side: Predicted side of iceberg

        Returns:
            Tuple of (estimated_size, visible_size, price_level)
        """
        # Get clustering and persistence signals for size estimation
        clustering_prob = features.get("volume_clustering_iceberg_probability", 0.0)
        trade_size_prob = features.get("trade_size_60s_iceberg_probability", 0.0)
        persistence_candidates = features.get("persistence_iceberg_candidates", 0.0)

        # Estimate total size based on clustering strength
        base_size = 10000.0  # Base iceberg size estimate
        size_multiplier = 1.0 + clustering_prob + trade_size_prob
        estimated_total = base_size * size_multiplier

        # Estimate visible portion (typically 10-30% of total)
        visibility_ratio = 0.2  # Default 20% visible
        if trade_size_prob > 0.5:
            visibility_ratio = 0.15  # More hidden if strong trade size patterns

        visible_size = estimated_total * visibility_ratio

        # Determine price level based on side and order book structure
        if side == BookSide.BID:
            # Iceberg likely at or near best bid
            price_level = float(orderbook.best_bid) if orderbook.best_bid else 0.0
        else:
            # Iceberg likely at or near best ask
            price_level = float(orderbook.best_ask) if orderbook.best_ask else 0.0

        return estimated_total, visible_size, price_level

    def _identify_patterns(self, features: dict[str, float]) -> list[IcebergPattern]:
        """Identify iceberg patterns based on feature values.

        Args:
            features: Computed features

        Returns:
            List of detected patterns
        """
        patterns = []

        # Volume clustering pattern
        if features.get("volume_clustering_iceberg_probability", 0.0) > 0.6:
            patterns.append(IcebergPattern.VOLUME_CLUSTERING)

        # Consistent size pattern
        if features.get("trade_size_60s_iceberg_probability", 0.0) > 0.6:
            patterns.append(IcebergPattern.CONSISTENT_SIZE)

        # Time persistence pattern
        if features.get("persistence_iceberg_candidates", 0.0) > 0.5:
            patterns.append(IcebergPattern.TIME_PERSISTENCE)

        # Refill pattern (based on momentum and clustering)
        volume_momentum = features.get("imbalance_volume_momentum", 0.0)
        clustering_gini = features.get("volume_concentration_gini_asymmetry", 0.0)
        if abs(volume_momentum) > 0.3 and clustering_gini > 0.4:
            patterns.append(IcebergPattern.REFILL_PATTERN)

        # Ensure at least one pattern is detected
        if not patterns:
            patterns.append(IcebergPattern.CONSISTENT_SIZE)  # Default pattern

        return patterns

    def _calculate_pattern_scores(self, features: dict[str, float]) -> dict[str, float]:
        """Calculate individual pattern scores.

        Args:
            features: Computed features

        Returns:
            Dictionary of pattern scores
        """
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
        """Create market context information.

        Args:
            orderbook: Current order book
            features: Computed features

        Returns:
            Market context dictionary
        """
        return {
            "spread_bps": float(orderbook.spread_bps) if orderbook.spread_bps else 0.0,
            "mid_price": float(orderbook.mid_price) if orderbook.mid_price else 0.0,
            "total_bid_depth": sum(float(level.size) for level in orderbook.bids[:10]),
            "total_ask_depth": sum(float(level.size) for level in orderbook.asks[:10]),
            "volume_imbalance": features.get("imbalance_volume_momentum", 0.0),
            "order_arrival_rate": features.get("imbalance_order_arrival_rate", 0.0),
        }

    def _get_supporting_features(self, features: dict[str, float]) -> dict[str, float]:
        """Get key features that support the detection.

        Args:
            features: All computed features

        Returns:
            Dictionary of supporting features
        """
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

    def _calculate_feature_contributions(
        self, feature_vector: np.ndarray
    ) -> dict[str, float]:
        """Calculate individual feature contributions to prediction.

        Args:
            feature_vector: Scaled feature vector

        Returns:
            Dictionary mapping feature names to contribution scores
        """
        if not self.model or not hasattr(self.model, "feature_importances_"):
            return {}

        # Simple contribution calculation based on feature importance and value
        contributions = {}
        for i, (name, importance) in enumerate(self.feature_importance.items()):
            if i < len(feature_vector):
                # Contribution is importance weighted by normalized feature value
                contribution = importance * abs(feature_vector[i])
                contributions[name] = contribution

        return contributions

    def _map_confidence(self, probability: float) -> DetectionConfidence:
        """Map probability to confidence level.

        Args:
            probability: Model probability output

        Returns:
            Detection confidence level
        """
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
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "feature_importance": self.feature_importance,
            "training_accuracy": self.training_accuracy,
            "training_date": self.training_date,
            "hyperparameters": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "min_samples_split": self.min_samples_split,
                "min_samples_leaf": self.min_samples_leaf,
                "random_state": self.random_state,
            },
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model_data, f)

        logger.info(f"Saved Random Forest model to {path}")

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

        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.feature_names = model_data["feature_names"]
        self.feature_importance = model_data["feature_importance"]
        self.training_accuracy = model_data["training_accuracy"]
        self.training_date = model_data["training_date"]

        # Update hyperparameters if available
        if "hyperparameters" in model_data:
            hyper = model_data["hyperparameters"]
            self.n_estimators = hyper.get("n_estimators", self.n_estimators)
            self.max_depth = hyper.get("max_depth", self.max_depth)
            self.min_samples_split = hyper.get(
                "min_samples_split", self.min_samples_split
            )
            self.min_samples_leaf = hyper.get("min_samples_leaf", self.min_samples_leaf)
            self.random_state = hyper.get("random_state", self.random_state)

        self.is_trained = True
        logger.info(f"Loaded Random Forest model from {path}")
        logger.info(
            f"Model trained on {self.training_date} with accuracy {self.training_accuracy:.3f}"
        )

    def get_detection_statistics(self) -> dict[str, Any]:
        """Get statistics about detection performance.

        Returns:
            Dictionary of performance statistics
        """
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
            "top_features": (
                dict(
                    sorted(
                        self.feature_importance.items(),
                        key=lambda x: x[1],
                        reverse=True,
                    )[:10]
                )
                if self.feature_importance
                else {}
            ),
            "model_hyperparameters": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "min_samples_split": self.min_samples_split,
                "min_samples_leaf": self.min_samples_leaf,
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

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance scores from the trained model.

        Returns:
            Dictionary mapping feature names to importance scores
        """
        if not self.is_trained or not self.feature_importance:
            return {}

        return dict(
            sorted(self.feature_importance.items(), key=lambda x: x[1], reverse=True)
        )

    def predict_proba(self, features: dict[str, float]) -> float | None:
        """Get raw probability prediction without creating detection event.

        Args:
            features: Dictionary of computed features

        Returns:
            Iceberg probability or None if model not ready
        """
        if not self.is_trained or not self.model or not self.scaler:
            return None

        feature_vector = self._prepare_features(features)
        if feature_vector is None:
            return None

        try:
            probability = self.model.predict_proba([feature_vector])[0][1]
            return probability
        except Exception as e:
            logger.error(f"Error in probability prediction: {e}")
            return None
