"""Training utilities for machine learning models.

This module provides utilities for training and evaluating ML models used in
iceberg order detection, including data preparation, model training, and
performance evaluation.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from ..data.models import OrderBook, Trade
from ..features.pipeline import FeatureEngineeringPipeline
from .hyperparameter_optimization import HyperparameterOptimizer
from .lstm import LSTMDetector
from .random_forest import RandomForestDetector

logger = logging.getLogger(__name__)


class TrainingDataGenerator:
    """Generate training data for iceberg detection models."""

    def __init__(self, feature_pipeline: FeatureEngineeringPipeline):
        """Initialize training data generator.

        Args:
            feature_pipeline: Feature engineering pipeline
        """
        self.feature_pipeline = feature_pipeline

    def create_synthetic_labels(
        self,
        orderbooks: list[OrderBook],
        features: pd.DataFrame,
        iceberg_probability_threshold: float = 0.7,
    ) -> pd.Series:
        """Create synthetic training labels based on feature heuristics.

        This method creates labels for training when ground truth iceberg data
        is not available by using strong heuristic signals from engineered features.

        Args:
            orderbooks: List of order book snapshots
            features: Computed features DataFrame
            iceberg_probability_threshold: Threshold for positive label

        Returns:
            Binary labels (0=no iceberg, 1=iceberg)
        """
        logger.info(f"Creating synthetic labels for {len(features)} samples")

        labels = []

        for i, (_, row) in enumerate(features.iterrows()):
            # Combine multiple signals for labeling
            volume_clustering_prob = row.get(
                "volume_clustering_iceberg_probability", 0.0
            )
            trade_size_prob = row.get("trade_size_60s_iceberg_probability", 0.0)
            persistence_candidates = row.get("persistence_iceberg_candidates", 0.0)

            # Strong volume momentum and clustering signals
            volume_momentum = abs(row.get("imbalance_volume_momentum", 0.0))
            gini_asymmetry = row.get("volume_concentration_gini_asymmetry", 0.0)

            # Combine signals with weights
            combined_signal = (
                0.3 * volume_clustering_prob
                + 0.3 * trade_size_prob
                + 0.2 * min(persistence_candidates / 10.0, 1.0)  # Normalize to 0-1
                + 0.1 * min(volume_momentum, 1.0)
                + 0.1 * gini_asymmetry
            )

            # Apply threshold for binary classification
            label = 1 if combined_signal >= iceberg_probability_threshold else 0
            labels.append(label)

        labels = pd.Series(labels, index=features.index)

        positive_ratio = labels.mean()
        logger.info(f"Generated labels with {positive_ratio:.2%} positive samples")

        if positive_ratio < 0.01:
            logger.warning(
                "Very low positive sample ratio - consider lowering threshold"
            )
        elif positive_ratio > 0.3:
            logger.warning("High positive sample ratio - labels may be too liberal")

        return labels

    def prepare_training_data(
        self,
        orderbooks: list[OrderBook],
        trades: list[Trade] | None = None,
        labels: pd.Series | None = None,
        create_synthetic_labels: bool = True,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Prepare training data from historical market data.

        Args:
            orderbooks: Historical order book snapshots
            trades: Historical trade data (optional)
            labels: Ground truth labels (optional)
            create_synthetic_labels: Create synthetic labels if none provided

        Returns:
            Tuple of (features_df, labels_series)
        """
        logger.info(f"Preparing training data from {len(orderbooks)} order books")

        trades = trades or []

        # Calculate features for all order books
        all_features = []

        for i, orderbook in enumerate(orderbooks):
            try:
                # Find relevant trades for this orderbook
                window_trades = [
                    trade
                    for trade in trades
                    if abs((trade.timestamp - orderbook.timestamp).total_seconds())
                    <= 300
                ]

                # Add data to pipeline
                for trade in window_trades:
                    self.feature_pipeline.add_trade(trade)
                self.feature_pipeline.add_orderbook(orderbook)

                # Calculate features
                features = self.feature_pipeline.calculate_all_features(orderbook)
                features["timestamp"] = orderbook.timestamp
                features["symbol"] = orderbook.symbol
                features["exchange"] = orderbook.exchange

                all_features.append(features)

                if (i + 1) % 1000 == 0:
                    logger.info(f"Processed {i + 1}/{len(orderbooks)} order books")

            except Exception as e:
                logger.warning(f"Error processing orderbook {i}: {e}")
                continue

        if not all_features:
            raise ValueError("No features could be calculated from the provided data")

        # Create features DataFrame
        features_df = pd.DataFrame(all_features)

        # Remove metadata columns for training
        feature_columns = [
            col
            for col in features_df.columns
            if col not in ["timestamp", "symbol", "exchange"]
        ]
        features_df = features_df[feature_columns]

        # Handle missing values
        features_df = features_df.fillna(0)

        # Create or validate labels
        if labels is None and create_synthetic_labels:
            labels = self.create_synthetic_labels(orderbooks, features_df)
        elif labels is None:
            raise ValueError("No labels provided and synthetic label creation disabled")
        elif len(labels) != len(features_df):
            raise ValueError(
                f"Labels length ({len(labels)}) doesn't match features ({len(features_df)})"
            )

        logger.info(
            f"Prepared training data: {len(features_df)} samples, {len(feature_columns)} features"
        )

        return features_df, labels


class ModelTrainer:
    """Train and evaluate machine learning models for iceberg detection."""

    def __init__(self):
        """Initialize model trainer."""
        self.trained_models: dict[str, Any] = {}
        self.training_history: list[dict[str, Any]] = []

    def train_random_forest(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        model_config: dict[str, Any] | None = None,
        validation_split: float = 0.2,
        save_path: Path | None = None,
        optimize_hyperparameters: bool = False,
        optimization_trials: int = 50,
    ) -> tuple[RandomForestDetector, dict[str, Any]]:
        """Train a Random Forest detector.

        Args:
            features: Training features DataFrame
            labels: Training labels
            model_config: Model configuration parameters
            validation_split: Validation split ratio
            save_path: Path to save trained model
            optimize_hyperparameters: Whether to optimize hyperparameters
            optimization_trials: Number of optimization trials

        Returns:
            Tuple of (trained_detector, training_results)
        """
        logger.info("Starting Random Forest training")

        # Optimize hyperparameters if requested
        if optimize_hyperparameters:
            logger.info(f"Optimizing hyperparameters with {optimization_trials} trials")
            optimizer = HyperparameterOptimizer(
                optimization_method="random_search",
                n_trials=optimization_trials,
                scoring_metric="f1",
            )

            optimized_params, opt_results = optimizer.optimize_random_forest(
                features=features, labels=labels, validation_split=validation_split
            )

            # Use optimized parameters
            if model_config:
                optimized_params.update(model_config)
            model_config = optimized_params

            logger.info(
                f"Hyperparameter optimization completed - Best score: {opt_results['best_score']:.3f}"
            )

        # Default configuration
        default_config = {
            "n_estimators": 100,
            "max_depth": 10,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "confidence_threshold": 0.7,
            "random_state": 42,
        }

        if model_config:
            default_config.update(model_config)

        # Create detector
        detector = RandomForestDetector(**default_config)

        # Train the model
        training_results = detector.train(
            features=features, labels=labels, validation_split=validation_split
        )

        # Enhanced evaluation
        enhanced_results = self._evaluate_model_performance(
            detector, features, labels, validation_split
        )
        training_results.update(enhanced_results)

        # Save model if path provided
        if save_path:
            detector.save_model(save_path)
            training_results["model_path"] = str(save_path)

        # Store in trainer
        model_name = f"random_forest_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.trained_models[model_name] = detector

        # Add to training history
        history_entry = {
            "model_name": model_name,
            "model_type": "random_forest",
            "training_time": datetime.now(),
            "results": training_results,
        }
        self.training_history.append(history_entry)

        logger.info(
            f"Random Forest training completed - Test accuracy: {training_results['test_accuracy']:.3f}"
        )

        return detector, training_results

    def train_lstm(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        model_config: dict[str, Any] | None = None,
        validation_split: float = 0.2,
        batch_size: int = 32,
        num_epochs: int = 100,
        learning_rate: float = 0.001,
        patience: int = 10,
        save_path: Path | None = None,
        optimize_hyperparameters: bool = False,
        optimization_trials: int = 20,
    ) -> tuple[LSTMDetector, dict[str, Any]]:
        """Train an LSTM detector.

        Args:
            features: Training features DataFrame
            labels: Training labels
            model_config: Model configuration parameters
            validation_split: Validation split ratio
            batch_size: Batch size for training
            num_epochs: Maximum number of epochs
            learning_rate: Learning rate
            patience: Early stopping patience
            save_path: Path to save trained model
            optimize_hyperparameters: Whether to optimize hyperparameters
            optimization_trials: Number of optimization trials

        Returns:
            Tuple of (trained_detector, training_results)
        """
        logger.info("Starting LSTM training")

        # Optimize hyperparameters if requested
        if optimize_hyperparameters:
            logger.info(
                f"Optimizing LSTM hyperparameters with {optimization_trials} trials"
            )
            optimizer = HyperparameterOptimizer(
                optimization_method="random_search",
                n_trials=optimization_trials,
                scoring_metric="accuracy",
            )

            training_config = {
                "batch_size": batch_size,
                "num_epochs": min(num_epochs, 20),  # Reduce epochs for optimization
                "learning_rate": learning_rate,
                "patience": patience,
            }

            optimized_params, opt_results = optimizer.optimize_lstm(
                features=features,
                labels=labels,
                training_config=training_config,
                validation_split=validation_split,
            )

            # Use optimized parameters
            if model_config:
                optimized_params.update(model_config)
            model_config = optimized_params

            logger.info(
                f"LSTM hyperparameter optimization completed - Best score: {opt_results['best_score']:.3f}"
            )

        # Default configuration
        default_config = {
            "hidden_dim": 64,
            "num_layers": 2,
            "dropout": 0.2,
            "use_attention": True,
            "bidirectional": True,
            "confidence_threshold": 0.7,
            "sequence_length": 20,
        }

        if model_config:
            default_config.update(model_config)

        # Create detector
        detector = LSTMDetector(**default_config)

        # Train the model
        training_results = detector.train(
            features=features,
            labels=labels,
            validation_split=validation_split,
            batch_size=batch_size,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            patience=patience,
        )

        # Enhanced evaluation
        enhanced_results = self._evaluate_lstm_performance(
            detector, features, labels, validation_split, batch_size
        )
        training_results.update(enhanced_results)

        # Save model if path provided
        if save_path:
            detector.save_model(save_path)
            training_results["model_path"] = str(save_path)

        # Store in trainer
        model_name = f"lstm_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.trained_models[model_name] = detector

        # Add to training history
        history_entry = {
            "model_name": model_name,
            "model_type": "lstm",
            "training_time": datetime.now(),
            "results": training_results,
        }
        self.training_history.append(history_entry)

        logger.info(
            f"LSTM training completed - Validation accuracy: {training_results['final_val_accuracy']:.3f}"
        )

        return detector, training_results

    def _evaluate_lstm_performance(
        self,
        detector: LSTMDetector,
        features: pd.DataFrame,
        labels: pd.Series,
        validation_split: float = 0.2,
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Evaluate LSTM performance with sequence-specific metrics.

        Args:
            detector: Trained LSTM detector
            features: Features DataFrame
            labels: Labels series
            validation_split: Validation split ratio
            batch_size: Batch size for evaluation

        Returns:
            Dictionary of performance metrics
        """
        # Prepare sequences
        sequences, sequence_labels = detector.prepare_sequences(features, labels)

        # Split sequences
        train_seq, val_seq, train_lab, val_lab = train_test_split(
            sequences,
            sequence_labels,
            test_size=validation_split,
            random_state=42,
            stratify=sequence_labels,
        )

        # Get predictions on validation sequences
        predictions = []
        probabilities = []

        for i, sequence in enumerate(val_seq):
            # Convert sequence to feature dicts
            feature_dicts = [
                {name: sequence[j, k] for k, name in enumerate(detector.feature_names)}
                for j in range(len(sequence))
            ]

            prob = detector.predict_proba(feature_dicts)
            if prob is not None:
                probabilities.append(prob)
                predictions.append(1 if prob >= detector.confidence_threshold else 0)
            else:
                probabilities.append(0.0)
                predictions.append(0)

        predictions = np.array(predictions)
        probabilities = np.array(probabilities)
        val_lab = np.array(val_lab)

        # Calculate metrics
        accuracy = np.mean(predictions == val_lab)

        try:
            auc_score = roc_auc_score(val_lab, probabilities)
        except ValueError:
            auc_score = 0.0

        classification_rep = classification_report(
            val_lab, predictions, output_dict=True, zero_division=0
        )

        # Sequence-specific metrics
        sequence_lengths = [len(seq) for seq in val_seq]
        avg_sequence_length = np.mean(sequence_lengths)

        return {
            "sequence_accuracy": accuracy,
            "sequence_auc_score": auc_score,
            "sequence_classification_report": classification_rep,
            "avg_sequence_length": avg_sequence_length,
            "total_sequences": len(val_seq),
            "sequence_length_stats": {
                "min": int(np.min(sequence_lengths)),
                "max": int(np.max(sequence_lengths)),
                "mean": float(avg_sequence_length),
                "std": float(np.std(sequence_lengths)),
            },
        }

    def _evaluate_model_performance(
        self,
        detector: RandomForestDetector,
        features: pd.DataFrame,
        labels: pd.Series,
        test_size: float = 0.2,
    ) -> dict[str, Any]:
        """Evaluate model performance with additional metrics.

        Args:
            detector: Trained detector
            features: Features DataFrame
            labels: Labels series
            test_size: Test set size

        Returns:
            Dictionary of performance metrics
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=test_size, random_state=42, stratify=labels
        )

        # Get predictions and probabilities
        test_features_dict = X_test.to_dict("records")

        predictions = []
        probabilities = []

        for feature_dict in test_features_dict:
            prob = detector.predict_proba(feature_dict)
            if prob is not None:
                probabilities.append(prob)
                predictions.append(1 if prob >= detector.confidence_threshold else 0)
            else:
                probabilities.append(0.0)
                predictions.append(0)

        predictions = np.array(predictions)
        probabilities = np.array(probabilities)

        # Calculate additional metrics
        try:
            auc_score = roc_auc_score(y_test, probabilities)
        except ValueError:
            auc_score = 0.0  # Handle case where all labels are same class

        # Detailed classification report
        class_report = classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        )

        # Feature importance analysis
        feature_importance = detector.get_feature_importance()
        top_10_features = dict(list(feature_importance.items())[:10])

        # Class balance analysis
        train_class_balance = y_train.value_counts(normalize=True).to_dict()
        test_class_balance = y_test.value_counts(normalize=True).to_dict()

        return {
            "auc_score": auc_score,
            "detailed_classification_report": class_report,
            "top_10_features": top_10_features,
            "train_class_balance": train_class_balance,
            "test_class_balance": test_class_balance,
            "prediction_distribution": {
                "mean_probability": float(np.mean(probabilities)),
                "std_probability": float(np.std(probabilities)),
                "positive_predictions": int(np.sum(predictions)),
                "negative_predictions": int(len(predictions) - np.sum(predictions)),
            },
        }

    def compare_models(self, model_names: list[str]) -> pd.DataFrame:
        """Compare performance of multiple trained models.

        Args:
            model_names: List of model names to compare

        Returns:
            Comparison DataFrame
        """
        if not model_names:
            model_names = list(self.trained_models.keys())

        comparison_data = []

        for name in model_names:
            if name not in self.trained_models:
                logger.warning(f"Model {name} not found in trained models")
                continue

            detector = self.trained_models[name]
            stats = detector.get_detection_statistics()

            comparison_data.append(
                {
                    "model_name": name,
                    "model_type": "random_forest",
                    "training_accuracy": stats.get("training_accuracy", 0.0),
                    "prediction_count": stats.get("prediction_count", 0),
                    "detection_count": stats.get("detection_count", 0),
                    "avg_prediction_time_ms": stats.get("avg_prediction_time_ms", 0.0),
                    "feature_count": stats.get("feature_count", 0),
                    "is_trained": stats.get("is_trained", False),
                }
            )

        return pd.DataFrame(comparison_data)

    def get_training_history(self) -> pd.DataFrame:
        """Get training history as DataFrame.

        Returns:
            Training history DataFrame
        """
        if not self.training_history:
            return pd.DataFrame()

        history_data = []
        for entry in self.training_history:
            row = {
                "model_name": entry["model_name"],
                "model_type": entry["model_type"],
                "training_time": entry["training_time"],
                "test_accuracy": entry["results"].get("test_accuracy", 0.0),
                "cv_mean_f1": entry["results"].get("cv_mean_f1", 0.0),
                "auc_score": entry["results"].get("auc_score", 0.0),
                "training_samples": entry["results"].get("training_samples", 0),
                "feature_count": entry["results"].get("feature_count", 0),
            }
            history_data.append(row)

        return pd.DataFrame(history_data)

    def save_training_report(self, output_path: Path) -> None:
        """Save comprehensive training report.

        Args:
            output_path: Path to save the report
        """
        report = {
            "training_summary": {
                "total_models_trained": len(self.trained_models),
                "training_sessions": len(self.training_history),
                "report_generated": datetime.now().isoformat(),
            },
            "model_comparison": self.compare_models([]).to_dict("records"),
            "training_history": self.get_training_history().to_dict("records"),
            "detailed_results": self.training_history,
        }

        import json

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Training report saved to {output_path}")


def create_training_pipeline(
    feature_pipeline: FeatureEngineeringPipeline,
) -> tuple[TrainingDataGenerator, ModelTrainer]:
    """Create a complete training pipeline.

    Args:
        feature_pipeline: Feature engineering pipeline

    Returns:
        Tuple of (data_generator, model_trainer)
    """
    data_generator = TrainingDataGenerator(feature_pipeline)
    model_trainer = ModelTrainer()

    return data_generator, model_trainer


def train_random_forest_from_data(
    orderbooks: list[OrderBook],
    trades: list[Trade] | None = None,
    feature_pipeline: FeatureEngineeringPipeline | None = None,
    model_config: dict[str, Any] | None = None,
    save_path: Path | None = None,
) -> tuple[RandomForestDetector, dict[str, Any]]:
    """Convenience function to train Random Forest from raw data.

    Args:
        orderbooks: Historical order book data
        trades: Historical trade data (optional)
        feature_pipeline: Feature engineering pipeline (creates default if None)
        model_config: Model configuration parameters
        save_path: Path to save trained model

    Returns:
        Tuple of (trained_detector, training_results)
    """
    # Create feature pipeline if not provided
    if feature_pipeline is None:
        from ..features.pipeline import FeatureEngineeringPipeline

        feature_pipeline = FeatureEngineeringPipeline()

    # Create training components
    data_generator, model_trainer = create_training_pipeline(feature_pipeline)

    # Prepare training data
    features, labels = data_generator.prepare_training_data(
        orderbooks=orderbooks, trades=trades, create_synthetic_labels=True
    )

    # Train model
    detector, results = model_trainer.train_random_forest(
        features=features, labels=labels, model_config=model_config, save_path=save_path
    )

    return detector, results


def train_lstm_from_data(
    orderbooks: list[OrderBook],
    trades: list[Trade] | None = None,
    feature_pipeline: FeatureEngineeringPipeline | None = None,
    model_config: dict[str, Any] | None = None,
    training_config: dict[str, Any] | None = None,
    save_path: Path | None = None,
) -> tuple[LSTMDetector, dict[str, Any]]:
    """Convenience function to train LSTM from raw data.

    Args:
        orderbooks: Historical order book data
        trades: Historical trade data (optional)
        feature_pipeline: Feature engineering pipeline (creates default if None)
        model_config: Model configuration parameters
        training_config: Training configuration (epochs, batch_size, etc.)
        save_path: Path to save trained model

    Returns:
        Tuple of (trained_detector, training_results)
    """
    # Create feature pipeline if not provided
    if feature_pipeline is None:
        from ..features.pipeline import FeatureEngineeringPipeline

        feature_pipeline = FeatureEngineeringPipeline()

    # Create training components
    data_generator, model_trainer = create_training_pipeline(feature_pipeline)

    # Prepare training data
    features, labels = data_generator.prepare_training_data(
        orderbooks=orderbooks, trades=trades, create_synthetic_labels=True
    )

    # Default training configuration
    default_training_config = {
        "batch_size": 32,
        "num_epochs": 100,
        "learning_rate": 0.001,
        "patience": 10,
    }

    if training_config:
        default_training_config.update(training_config)

    # Train model
    detector, results = model_trainer.train_lstm(
        features=features,
        labels=labels,
        model_config=model_config,
        save_path=save_path,
        **default_training_config,
    )

    return detector, results
