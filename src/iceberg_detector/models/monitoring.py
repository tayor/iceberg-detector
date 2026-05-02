"""Performance monitoring system for deployed models."""

import json
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .detection import DetectionResult

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    """Severity levels for performance alerts."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class MetricType(str, Enum):
    """Types of metrics to monitor."""

    ACCURACY = "accuracy"
    LATENCY = "latency"
    THROUGHPUT = "throughput"
    ERROR_RATE = "error_rate"
    DRIFT = "drift"
    CONFIDENCE = "confidence"


@dataclass
class PerformanceAlert:
    """Alert for performance issues."""

    timestamp: datetime
    severity: AlertSeverity
    metric_type: MetricType
    model_id: str
    message: str
    current_value: float
    threshold: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class MonitoringConfig:
    """Configuration for performance monitoring."""

    # Thresholds
    min_accuracy: float = 0.8
    max_latency_ms: float = 50.0
    min_throughput_per_second: float = 100.0
    max_error_rate: float = 0.05
    max_drift_score: float = 0.1
    min_confidence: float = 0.6

    # Monitoring windows
    window_size: int = 1000  # Number of predictions to track
    alert_cooldown_minutes: int = 30  # Minimum time between similar alerts

    # Statistical settings
    drift_detection_method: str = "ks"  # Kolmogorov-Smirnov test
    baseline_update_frequency: timedelta = timedelta(days=7)

    # Storage
    log_predictions: bool = True
    store_features: bool = False
    checkpoint_frequency: int = 100


@dataclass
class ModelMetrics:
    """Metrics for a specific model."""

    model_id: str
    total_predictions: int = 0
    correct_predictions: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    total_latency_ms: float = 0.0
    error_count: int = 0

    # Time-based metrics
    predictions_last_minute: int = 0
    predictions_last_hour: int = 0

    # Distributions
    confidence_distribution: list[float] = field(default_factory=list)
    latency_distribution: list[float] = field(default_factory=list)
    feature_distributions: dict[str, list[float]] = field(default_factory=dict)

    # Baselines for drift detection
    baseline_confidence_dist: list[float] | None = None
    baseline_feature_dists: dict[str, list[float]] | None = None
    baseline_updated_at: datetime | None = None

    def calculate_accuracy(self) -> float:
        """Calculate current accuracy."""
        if self.total_predictions == 0:
            return 0.0
        return self.correct_predictions / self.total_predictions

    def calculate_precision(self) -> float:
        """Calculate precision."""
        true_positives = self.correct_predictions - (
            self.total_predictions
            - self.correct_predictions
            - self.false_positives
            - self.false_negatives
        )
        if true_positives + self.false_positives == 0:
            return 0.0
        return true_positives / (true_positives + self.false_positives)

    def calculate_recall(self) -> float:
        """Calculate recall."""
        true_positives = self.correct_predictions - (
            self.total_predictions
            - self.correct_predictions
            - self.false_positives
            - self.false_negatives
        )
        if true_positives + self.false_negatives == 0:
            return 0.0
        return true_positives / (true_positives + self.false_negatives)

    def calculate_avg_latency(self) -> float:
        """Calculate average latency."""
        if self.total_predictions == 0:
            return 0.0
        return self.total_latency_ms / self.total_predictions

    def calculate_error_rate(self) -> float:
        """Calculate error rate."""
        if self.total_predictions == 0:
            return 0.0
        return self.error_count / self.total_predictions


class PerformanceMonitor:
    """Monitor and track model performance in production."""

    def __init__(
        self, config: MonitoringConfig | None = None, storage_path: Path | None = None
    ):
        """Initialize the performance monitor.

        Args:
            config: Monitoring configuration
            storage_path: Path to store monitoring data
        """
        self.config = config or MonitoringConfig()
        self.storage_path = Path(storage_path) if storage_path else Path("monitoring")
        self.storage_path.mkdir(parents=True, exist_ok=True)

        # Metrics tracking
        self.model_metrics: dict[str, ModelMetrics] = {}
        self.prediction_history: dict[str, deque[DetectionResult]] = {}
        self.ground_truth_history: dict[str, deque[bool]] = {}

        # Alert management
        self.alerts: list[PerformanceAlert] = []
        self.last_alert_time: dict[str, datetime] = {}

        # Time tracking
        self.start_time = datetime.utcnow()
        self.last_checkpoint = datetime.utcnow()

    def record_prediction(
        self,
        model_id: str,
        prediction: DetectionResult,
        latency_ms: float,
        features: dict[str, float] | None = None,
        ground_truth: bool | None = None,
    ) -> None:
        """Record a model prediction.

        Args:
            model_id: Model identifier
            prediction: Detection result
            latency_ms: Prediction latency in milliseconds
            features: Optional feature values
            ground_truth: Optional ground truth label
        """
        # Initialize metrics if needed
        if model_id not in self.model_metrics:
            self.model_metrics[model_id] = ModelMetrics(model_id=model_id)
            self.prediction_history[model_id] = deque(maxlen=self.config.window_size)
            self.ground_truth_history[model_id] = deque(maxlen=self.config.window_size)

        metrics = self.model_metrics[model_id]

        # Update counters
        metrics.total_predictions += 1
        metrics.total_latency_ms += latency_ms
        metrics.predictions_last_minute += 1
        metrics.predictions_last_hour += 1

        # Store prediction
        self.prediction_history[model_id].append(prediction)

        # Update distributions
        metrics.confidence_distribution.append(prediction.confidence)
        metrics.latency_distribution.append(latency_ms)

        # Store features if configured
        if self.config.store_features and features:
            for feature_name, feature_value in features.items():
                if feature_name not in metrics.feature_distributions:
                    metrics.feature_distributions[feature_name] = []
                metrics.feature_distributions[feature_name].append(feature_value)

        # Update accuracy if ground truth is available
        if ground_truth is not None:
            self.ground_truth_history[model_id].append(ground_truth)

            if prediction.is_iceberg == ground_truth:
                metrics.correct_predictions += 1
            elif prediction.is_iceberg and not ground_truth:
                metrics.false_positives += 1
            elif not prediction.is_iceberg and ground_truth:
                metrics.false_negatives += 1

        # Check for alerts
        self._check_alerts(model_id, metrics, latency_ms)

        # Checkpoint if needed
        if metrics.total_predictions % self.config.checkpoint_frequency == 0:
            self._save_checkpoint(model_id)

    def record_error(self, model_id: str, error: Exception) -> None:
        """Record a prediction error.

        Args:
            model_id: Model identifier
            error: Exception that occurred
        """
        if model_id not in self.model_metrics:
            self.model_metrics[model_id] = ModelMetrics(model_id=model_id)

        metrics = self.model_metrics[model_id]
        metrics.error_count += 1
        metrics.total_predictions += 1

        # Check error rate
        error_rate = metrics.calculate_error_rate()
        if error_rate > self.config.max_error_rate:
            self._create_alert(
                severity=AlertSeverity.ERROR,
                metric_type=MetricType.ERROR_RATE,
                model_id=model_id,
                message=f"High error rate detected: {error_rate:.2%}",
                current_value=error_rate,
                threshold=self.config.max_error_rate,
                details={"error": str(error)},
            )

    def _check_alerts(
        self, model_id: str, metrics: ModelMetrics, latency_ms: float
    ) -> None:
        """Check for performance alerts.

        Args:
            model_id: Model identifier
            metrics: Current model metrics
            latency_ms: Latest prediction latency
        """
        # Check accuracy
        if metrics.total_predictions >= 100:  # Need minimum samples
            accuracy = metrics.calculate_accuracy()
            if accuracy < self.config.min_accuracy:
                self._create_alert(
                    severity=AlertSeverity.WARNING,
                    metric_type=MetricType.ACCURACY,
                    model_id=model_id,
                    message=f"Accuracy below threshold: {accuracy:.2%}",
                    current_value=accuracy,
                    threshold=self.config.min_accuracy,
                )

        # Check latency
        if latency_ms > self.config.max_latency_ms:
            self._create_alert(
                severity=AlertSeverity.WARNING,
                metric_type=MetricType.LATENCY,
                model_id=model_id,
                message=f"High latency detected: {latency_ms:.1f}ms",
                current_value=latency_ms,
                threshold=self.config.max_latency_ms,
            )

        # Check confidence
        if len(metrics.confidence_distribution) > 0:
            avg_confidence = np.mean(metrics.confidence_distribution[-100:])  # Last 100
            if avg_confidence < self.config.min_confidence:
                self._create_alert(
                    severity=AlertSeverity.INFO,
                    metric_type=MetricType.CONFIDENCE,
                    model_id=model_id,
                    message=f"Low average confidence: {avg_confidence:.2f}",
                    current_value=avg_confidence,
                    threshold=self.config.min_confidence,
                )

        # Check for drift
        if (
            metrics.baseline_confidence_dist
            and len(metrics.confidence_distribution) >= 100
        ):
            drift_score = self._calculate_drift(
                metrics.confidence_distribution[-1000:],
                metrics.baseline_confidence_dist,
            )
            if drift_score > self.config.max_drift_score:
                self._create_alert(
                    severity=AlertSeverity.WARNING,
                    metric_type=MetricType.DRIFT,
                    model_id=model_id,
                    message=f"Distribution drift detected: {drift_score:.3f}",
                    current_value=drift_score,
                    threshold=self.config.max_drift_score,
                )

    def _calculate_drift(
        self, current_dist: list[float], baseline_dist: list[float]
    ) -> float:
        """Calculate distribution drift.

        Args:
            current_dist: Current distribution
            baseline_dist: Baseline distribution

        Returns:
            Drift score
        """
        if self.config.drift_detection_method == "ks":
            # Kolmogorov-Smirnov test
            statistic, p_value = stats.ks_2samp(current_dist, baseline_dist)
            return statistic
        elif self.config.drift_detection_method == "wasserstein":
            # Wasserstein distance
            return stats.wasserstein_distance(current_dist, baseline_dist)
        else:
            # Default to KS test
            statistic, _ = stats.ks_2samp(current_dist, baseline_dist)
            return statistic

    def _create_alert(
        self,
        severity: AlertSeverity,
        metric_type: MetricType,
        model_id: str,
        message: str,
        current_value: float,
        threshold: float,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Create a performance alert.

        Args:
            severity: Alert severity
            metric_type: Type of metric
            model_id: Model identifier
            message: Alert message
            current_value: Current metric value
            threshold: Threshold value
            details: Additional details
        """
        # Check cooldown
        alert_key = f"{model_id}_{metric_type}"
        if alert_key in self.last_alert_time:
            time_since_last = datetime.utcnow() - self.last_alert_time[alert_key]
            if time_since_last < timedelta(minutes=self.config.alert_cooldown_minutes):
                return

        alert = PerformanceAlert(
            timestamp=datetime.utcnow(),
            severity=severity,
            metric_type=metric_type,
            model_id=model_id,
            message=message,
            current_value=current_value,
            threshold=threshold,
            details=details or {},
        )

        self.alerts.append(alert)
        self.last_alert_time[alert_key] = datetime.utcnow()

        # Log alert
        log_func = {
            AlertSeverity.INFO: logger.info,
            AlertSeverity.WARNING: logger.warning,
            AlertSeverity.ERROR: logger.error,
            AlertSeverity.CRITICAL: logger.critical,
        }.get(severity, logger.warning)

        log_func(f"[{model_id}] {message}")

    def update_baseline(self, model_id: str) -> None:
        """Update baseline distributions for drift detection.

        Args:
            model_id: Model identifier
        """
        if model_id not in self.model_metrics:
            logger.warning(f"Model {model_id} not found")
            return

        metrics = self.model_metrics[model_id]

        # Update confidence baseline
        if metrics.confidence_distribution:
            metrics.baseline_confidence_dist = metrics.confidence_distribution[-5000:]

        # Update feature baselines
        if metrics.feature_distributions:
            metrics.baseline_feature_dists = {
                name: values[-5000:]
                for name, values in metrics.feature_distributions.items()
            }

        metrics.baseline_updated_at = datetime.utcnow()
        logger.info(f"Updated baseline for model {model_id}")

    def get_metrics_summary(self, model_id: str) -> dict[str, Any]:
        """Get summary metrics for a model.

        Args:
            model_id: Model identifier

        Returns:
            Metrics summary
        """
        if model_id not in self.model_metrics:
            return {"error": "Model not found"}

        metrics = self.model_metrics[model_id]

        summary = {
            "model_id": model_id,
            "total_predictions": metrics.total_predictions,
            "accuracy": metrics.calculate_accuracy(),
            "precision": metrics.calculate_precision(),
            "recall": metrics.calculate_recall(),
            "avg_latency_ms": metrics.calculate_avg_latency(),
            "error_rate": metrics.calculate_error_rate(),
            "predictions_last_minute": metrics.predictions_last_minute,
            "predictions_last_hour": metrics.predictions_last_hour,
        }

        # Add distribution statistics
        if metrics.confidence_distribution:
            summary["confidence_stats"] = {
                "mean": np.mean(metrics.confidence_distribution[-1000:]),
                "std": np.std(metrics.confidence_distribution[-1000:]),
                "min": np.min(metrics.confidence_distribution[-1000:]),
                "max": np.max(metrics.confidence_distribution[-1000:]),
            }

        if metrics.latency_distribution:
            summary["latency_stats"] = {
                "mean": np.mean(metrics.latency_distribution[-1000:]),
                "p50": np.percentile(metrics.latency_distribution[-1000:], 50),
                "p95": np.percentile(metrics.latency_distribution[-1000:], 95),
                "p99": np.percentile(metrics.latency_distribution[-1000:], 99),
            }

        return summary

    def get_alerts(
        self,
        model_id: str | None = None,
        severity: AlertSeverity | None = None,
        since: datetime | None = None,
    ) -> list[PerformanceAlert]:
        """Get alerts based on filters.

        Args:
            model_id: Filter by model ID
            severity: Filter by severity
            since: Filter by time

        Returns:
            Filtered alerts
        """
        alerts = self.alerts

        if model_id:
            alerts = [a for a in alerts if a.model_id == model_id]

        if severity:
            alerts = [a for a in alerts if a.severity == severity]

        if since:
            alerts = [a for a in alerts if a.timestamp >= since]

        return alerts

    def generate_report(self, model_id: str) -> pd.DataFrame:
        """Generate a performance report for a model.

        Args:
            model_id: Model identifier

        Returns:
            Performance report as DataFrame
        """
        if model_id not in self.model_metrics:
            return pd.DataFrame()

        metrics = self.model_metrics[model_id]
        predictions = list(self.prediction_history.get(model_id, []))
        ground_truths = list(self.ground_truth_history.get(model_id, []))

        # Create time series data
        data = []
        window = 100

        for i in range(window, len(predictions), window):
            window_preds = predictions[i - window : i]
            window_gts = (
                ground_truths[i - window : i] if i <= len(ground_truths) else []
            )

            # Calculate window metrics
            if window_gts:
                correct = sum(
                    1
                    for p, gt in zip(window_preds, window_gts, strict=False)
                    if p.is_iceberg == gt
                )
                accuracy = correct / len(window_gts)
            else:
                accuracy = None

            avg_confidence = np.mean([p.confidence for p in window_preds])
            detection_rate = sum(1 for p in window_preds if p.is_iceberg) / len(
                window_preds
            )

            data.append(
                {
                    "window_start": i - window,
                    "window_end": i,
                    "accuracy": accuracy,
                    "avg_confidence": avg_confidence,
                    "detection_rate": detection_rate,
                }
            )

        return pd.DataFrame(data)

    def _save_checkpoint(self, model_id: str) -> None:
        """Save monitoring checkpoint.

        Args:
            model_id: Model identifier
        """
        if not self.config.log_predictions:
            return

        checkpoint_path = self.storage_path / f"{model_id}_checkpoint.json"

        metrics = self.model_metrics[model_id]
        checkpoint_data = {
            "model_id": model_id,
            "timestamp": datetime.utcnow().isoformat(),
            "metrics": {
                "total_predictions": metrics.total_predictions,
                "accuracy": metrics.calculate_accuracy(),
                "avg_latency": metrics.calculate_avg_latency(),
                "error_rate": metrics.calculate_error_rate(),
            },
            "recent_alerts": [
                {
                    "timestamp": alert.timestamp.isoformat(),
                    "severity": alert.severity,
                    "message": alert.message,
                }
                for alert in self.alerts[-10:]
                if alert.model_id == model_id
            ],
        }

        with open(checkpoint_path, "w") as f:
            json.dump(checkpoint_data, f, indent=2)

    def reset_time_metrics(self) -> None:
        """Reset time-based metrics (called periodically)."""
        current_time = datetime.utcnow()

        for metrics in self.model_metrics.values():
            # Reset minute counter every minute
            metrics.predictions_last_minute = 0

            # Reset hour counter every hour
            if (current_time - self.start_time).seconds % 3600 == 0:
                metrics.predictions_last_hour = 0
