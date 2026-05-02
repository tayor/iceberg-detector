"""A/B Testing framework for comparing model performance."""

import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

import numpy as np
from scipy import stats

from .detection import DetectionResult
from .registry import ModelRegistry

logger = logging.getLogger(__name__)


class TestStrategy(str, Enum):
    """A/B test allocation strategies."""

    RANDOM = "random"  # Random 50/50 split
    WEIGHTED = "weighted"  # Weighted by performance
    EPSILON_GREEDY = "epsilon_greedy"  # Explore-exploit
    SEQUENTIAL = "sequential"  # Test models sequentially
    TIME_BASED = "time_based"  # Rotate by time periods


@dataclass
class ABTestConfig:
    """Configuration for A/B testing."""

    test_name: str
    model_a_id: str
    model_b_id: str
    strategy: TestStrategy = TestStrategy.RANDOM
    test_size: int = 1000  # Number of samples to test
    confidence_level: float = 0.95
    min_samples_per_model: int = 100
    epsilon: float = 0.1  # For epsilon-greedy strategy
    weights: tuple[float, float] | None = None  # For weighted strategy
    time_window: timedelta | None = None  # For time-based strategy
    metrics_to_track: list[str] = field(
        default_factory=lambda: ["precision", "recall", "f1_score", "detection_rate"]
    )


@dataclass
class ABTestResult:
    """Results from an A/B test."""

    test_name: str
    model_a_id: str
    model_b_id: str
    model_a_metrics: dict[str, float]
    model_b_metrics: dict[str, float]
    samples_a: int
    samples_b: int
    statistical_tests: dict[str, dict[str, float]]
    winner: str | None = None
    confidence: float | None = None
    test_duration: timedelta | None = None
    recommendations: list[str] = field(default_factory=list)


class ABTestingFramework:
    """Framework for conducting A/B tests between models."""

    def __init__(self, registry: ModelRegistry):
        """Initialize the A/B testing framework.

        Args:
            registry: Model registry to use
        """
        self.registry = registry
        self.active_tests: dict[str, ABTestConfig] = {}
        self.test_results: dict[str, ABTestResult] = {}
        self.allocation_history: dict[str, list[str]] = {}
        self.model_predictions: dict[str, list[DetectionResult]] = {}
        self.ground_truth: dict[str, list[bool]] = {}

    def create_test(self, config: ABTestConfig) -> str:
        """Create a new A/B test.

        Args:
            config: Test configuration

        Returns:
            Test ID
        """
        # Validate models exist
        model_a = self.registry.get_model(config.model_a_id)
        model_b = self.registry.get_model(config.model_b_id)

        if not model_a or not model_b:
            raise ValueError("One or both models not found in registry")

        # Store test configuration
        test_id = f"{config.test_name}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        self.active_tests[test_id] = config

        # Initialize tracking
        self.allocation_history[test_id] = []
        self.model_predictions[f"{test_id}_a"] = []
        self.model_predictions[f"{test_id}_b"] = []
        self.ground_truth[test_id] = []

        logger.info(f"Created A/B test {test_id}")
        return test_id

    def allocate_model(self, test_id: str, sample_index: int | None = None) -> str:
        """Allocate a model for a given sample based on test strategy.

        Args:
            test_id: Test ID
            sample_index: Optional sample index for deterministic allocation

        Returns:
            Model ID to use
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        config = self.active_tests[test_id]
        allocation_key = f"{test_id}_allocations"

        # Get allocation counts
        allocations = self.allocation_history.get(test_id, [])
        count_a = allocations.count(config.model_a_id)
        count_b = allocations.count(config.model_b_id)

        # Apply allocation strategy
        if config.strategy == TestStrategy.RANDOM:
            model_id = random.choice([config.model_a_id, config.model_b_id])

        elif config.strategy == TestStrategy.WEIGHTED:
            weights = config.weights or (0.5, 0.5)
            model_id = random.choices(
                [config.model_a_id, config.model_b_id], weights=weights
            )[0]

        elif config.strategy == TestStrategy.EPSILON_GREEDY:
            # Explore with probability epsilon
            if random.random() < config.epsilon:
                model_id = random.choice([config.model_a_id, config.model_b_id])
            else:
                # Exploit: choose best performing model
                if count_a == 0 and count_b == 0:
                    model_id = random.choice([config.model_a_id, config.model_b_id])
                else:
                    # Calculate performance
                    perf_a = self._calculate_model_performance(test_id, "a")
                    perf_b = self._calculate_model_performance(test_id, "b")
                    model_id = (
                        config.model_a_id if perf_a >= perf_b else config.model_b_id
                    )

        elif config.strategy == TestStrategy.SEQUENTIAL:
            # Alternate between models
            model_id = (
                config.model_a_id if len(allocations) % 2 == 0 else config.model_b_id
            )

        elif config.strategy == TestStrategy.TIME_BASED:
            # Rotate based on time windows
            if config.time_window:
                current_time = datetime.utcnow()
                window_index = int(
                    current_time.timestamp() / config.time_window.total_seconds()
                )
                model_id = (
                    config.model_a_id if window_index % 2 == 0 else config.model_b_id
                )
            else:
                model_id = random.choice([config.model_a_id, config.model_b_id])

        else:
            model_id = random.choice([config.model_a_id, config.model_b_id])

        # Record allocation
        self.allocation_history[test_id].append(model_id)
        return model_id

    def record_prediction(
        self, test_id: str, model_id: str, prediction: DetectionResult, is_iceberg: bool
    ) -> None:
        """Record a prediction for the test.

        Args:
            test_id: Test ID
            model_id: Model ID that made the prediction
            prediction: Detection result
            is_iceberg: Ground truth label
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        config = self.active_tests[test_id]

        # Determine which model made the prediction
        if model_id == config.model_a_id:
            key = f"{test_id}_a"
        elif model_id == config.model_b_id:
            key = f"{test_id}_b"
        else:
            raise ValueError(f"Model {model_id} not part of test {test_id}")

        # Store prediction and ground truth
        self.model_predictions[key].append(prediction)
        self.ground_truth[test_id].append(is_iceberg)

    def _calculate_model_performance(self, test_id: str, model_suffix: str) -> float:
        """Calculate current performance for a model.

        Args:
            test_id: Test ID
            model_suffix: 'a' or 'b'

        Returns:
            Performance score (F1 by default)
        """
        predictions = self.model_predictions.get(f"{test_id}_{model_suffix}", [])
        if not predictions:
            return 0.0

        # Get corresponding ground truth labels
        config = self.active_tests[test_id]
        model_id = config.model_a_id if model_suffix == "a" else config.model_b_id

        # Find indices where this model was used
        allocations = self.allocation_history.get(test_id, [])
        model_indices = [i for i, m in enumerate(allocations) if m == model_id]

        if not model_indices:
            return 0.0

        # Calculate metrics
        true_positives = sum(
            1
            for i, pred in enumerate(predictions)
            if i < len(model_indices)
            and pred.is_iceberg
            and self.ground_truth[test_id][model_indices[i]]
        )

        false_positives = sum(
            1
            for i, pred in enumerate(predictions)
            if i < len(model_indices)
            and pred.is_iceberg
            and not self.ground_truth[test_id][model_indices[i]]
        )

        false_negatives = sum(
            1
            for i, pred in enumerate(predictions)
            if i < len(model_indices)
            and not pred.is_iceberg
            and self.ground_truth[test_id][model_indices[i]]
        )

        # Calculate F1 score
        if true_positives == 0:
            return 0.0

        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 0
        )

        if precision + recall == 0:
            return 0.0

        f1 = 2 * (precision * recall) / (precision + recall)
        return f1

    def analyze_test(self, test_id: str) -> ABTestResult:
        """Analyze the results of an A/B test.

        Args:
            test_id: Test ID

        Returns:
            Test results
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        config = self.active_tests[test_id]

        # Get predictions for each model
        predictions_a = self.model_predictions.get(f"{test_id}_a", [])
        predictions_b = self.model_predictions.get(f"{test_id}_b", [])

        # Get allocation counts
        allocations = self.allocation_history.get(test_id, [])
        samples_a = allocations.count(config.model_a_id)
        samples_b = allocations.count(config.model_b_id)

        # Calculate metrics for each model
        metrics_a = self._calculate_metrics_for_model(test_id, "a", config.model_a_id)
        metrics_b = self._calculate_metrics_for_model(test_id, "b", config.model_b_id)

        # Perform statistical tests
        statistical_tests = self._perform_statistical_tests(
            test_id, predictions_a, predictions_b, metrics_a, metrics_b
        )

        # Determine winner
        winner, confidence = self._determine_winner(
            metrics_a, metrics_b, statistical_tests, config.confidence_level
        )

        # Generate recommendations
        recommendations = self._generate_recommendations(
            metrics_a, metrics_b, samples_a, samples_b, winner, confidence
        )

        result = ABTestResult(
            test_name=config.test_name,
            model_a_id=config.model_a_id,
            model_b_id=config.model_b_id,
            model_a_metrics=metrics_a,
            model_b_metrics=metrics_b,
            samples_a=samples_a,
            samples_b=samples_b,
            statistical_tests=statistical_tests,
            winner=winner,
            confidence=confidence,
            recommendations=recommendations,
        )

        self.test_results[test_id] = result
        return result

    def _calculate_metrics_for_model(
        self, test_id: str, model_suffix: str, model_id: str
    ) -> dict[str, float]:
        """Calculate comprehensive metrics for a model.

        Args:
            test_id: Test ID
            model_suffix: 'a' or 'b'
            model_id: Model ID

        Returns:
            Dictionary of metrics
        """
        predictions = self.model_predictions.get(f"{test_id}_{model_suffix}", [])
        allocations = self.allocation_history.get(test_id, [])

        # Find indices where this model was used
        model_indices = [i for i, m in enumerate(allocations) if m == model_id]

        if not model_indices or not predictions:
            return dict.fromkeys(
                ["precision", "recall", "f1_score", "detection_rate"], 0.0
            )

        # Calculate confusion matrix elements
        true_positives = false_positives = true_negatives = false_negatives = 0

        for i, pred in enumerate(predictions):
            if i >= len(model_indices):
                break

            gt_index = model_indices[i]
            if gt_index >= len(self.ground_truth[test_id]):
                break

            is_iceberg_gt = self.ground_truth[test_id][gt_index]

            if pred.is_iceberg and is_iceberg_gt:
                true_positives += 1
            elif pred.is_iceberg and not is_iceberg_gt:
                false_positives += 1
            elif not pred.is_iceberg and is_iceberg_gt:
                false_negatives += 1
            else:
                true_negatives += 1

        # Calculate metrics
        total = true_positives + false_positives + true_negatives + false_negatives

        metrics = {}

        if total > 0:
            metrics["accuracy"] = (true_positives + true_negatives) / total
            metrics["detection_rate"] = (true_positives + false_positives) / total
        else:
            metrics["accuracy"] = 0.0
            metrics["detection_rate"] = 0.0

        if (true_positives + false_positives) > 0:
            metrics["precision"] = true_positives / (true_positives + false_positives)
        else:
            metrics["precision"] = 0.0

        if (true_positives + false_negatives) > 0:
            metrics["recall"] = true_positives / (true_positives + false_negatives)
        else:
            metrics["recall"] = 0.0

        if metrics["precision"] + metrics["recall"] > 0:
            metrics["f1_score"] = (
                2
                * (metrics["precision"] * metrics["recall"])
                / (metrics["precision"] + metrics["recall"])
            )
        else:
            metrics["f1_score"] = 0.0

        # Add confidence metrics
        confidences = [pred.confidence for pred in predictions[: len(model_indices)]]
        if confidences:
            metrics["mean_confidence"] = np.mean(confidences)
            metrics["std_confidence"] = np.std(confidences)
        else:
            metrics["mean_confidence"] = 0.0
            metrics["std_confidence"] = 0.0

        return metrics

    def _perform_statistical_tests(
        self,
        test_id: str,
        predictions_a: list[DetectionResult],
        predictions_b: list[DetectionResult],
        metrics_a: dict[str, float],
        metrics_b: dict[str, float],
    ) -> dict[str, dict[str, float]]:
        """Perform statistical significance tests.

        Args:
            test_id: Test ID
            predictions_a: Predictions from model A
            predictions_b: Predictions from model B
            metrics_a: Metrics for model A
            metrics_b: Metrics for model B

        Returns:
            Statistical test results
        """
        tests = {}

        # Chi-square test for detection rates
        if predictions_a and predictions_b:
            detections_a = sum(1 for p in predictions_a if p.is_iceberg)
            detections_b = sum(1 for p in predictions_b if p.is_iceberg)

            observed = [
                [detections_a, len(predictions_a) - detections_a],
                [detections_b, len(predictions_b) - detections_b],
            ]

            try:
                chi2, p_value, dof, expected = stats.chi2_contingency(observed)
                tests["chi_square"] = {
                    "statistic": chi2,
                    "p_value": p_value,
                    "degrees_of_freedom": dof,
                }
            except (ValueError, np.linalg.LinAlgError):
                tests["chi_square"] = {
                    "statistic": 0,
                    "p_value": 1.0,
                    "degrees_of_freedom": 0,
                }

        # T-test for confidence scores
        confidences_a = [p.confidence for p in predictions_a]
        confidences_b = [p.confidence for p in predictions_b]

        if len(confidences_a) > 1 and len(confidences_b) > 1:
            t_stat, p_value = stats.ttest_ind(confidences_a, confidences_b)
            tests["t_test_confidence"] = {
                "statistic": t_stat,
                "p_value": p_value,
                "mean_diff": np.mean(confidences_a) - np.mean(confidences_b),
            }

        # McNemar's test for paired comparisons (if applicable)
        # This would require matching predictions on the same data

        return tests

    def _determine_winner(
        self,
        metrics_a: dict[str, float],
        metrics_b: dict[str, float],
        statistical_tests: dict[str, dict[str, float]],
        confidence_level: float,
    ) -> tuple[str | None, float | None]:
        """Determine the winning model.

        Args:
            metrics_a: Metrics for model A
            metrics_b: Metrics for model B
            statistical_tests: Statistical test results
            confidence_level: Required confidence level

        Returns:
            Winner ID and confidence level
        """
        # Compare F1 scores as primary metric
        f1_a = metrics_a.get("f1_score", 0)
        f1_b = metrics_b.get("f1_score", 0)

        if f1_a == f1_b:
            return None, None

        winner = "model_a" if f1_a > f1_b else "model_b"

        # Check statistical significance
        chi_square = statistical_tests.get("chi_square", {})
        p_value = chi_square.get("p_value", 1.0)

        if p_value < (1 - confidence_level):
            confidence = 1 - p_value
        else:
            confidence = None  # Not statistically significant

        return winner, confidence

    def _generate_recommendations(
        self,
        metrics_a: dict[str, float],
        metrics_b: dict[str, float],
        samples_a: int,
        samples_b: int,
        winner: str | None,
        confidence: float | None,
    ) -> list[str]:
        """Generate recommendations based on test results.

        Args:
            metrics_a: Metrics for model A
            metrics_b: Metrics for model B
            samples_a: Number of samples for model A
            samples_b: Number of samples for model B
            winner: Winner ID
            confidence: Confidence level

        Returns:
            List of recommendations
        """
        recommendations = []

        # Check sample size
        min_samples = 100
        if samples_a < min_samples or samples_b < min_samples:
            recommendations.append(
                f"Continue testing to reach minimum {min_samples} samples per model"
            )

        # Check for statistical significance
        if winner and not confidence:
            recommendations.append(
                "Results are not statistically significant. Consider extending the test."
            )
        elif winner and confidence and confidence > 0.95:
            recommendations.append(
                f"Strong evidence supports {winner}. Consider promoting to production."
            )

        # Check for practical significance
        f1_diff = abs(metrics_a.get("f1_score", 0) - metrics_b.get("f1_score", 0))
        if f1_diff < 0.02:
            recommendations.append(
                "Performance difference is minimal. Consider other factors like latency or cost."
            )

        # Check for specific metric improvements
        if metrics_a.get("precision", 0) > metrics_b.get("precision", 0) + 0.1:
            recommendations.append("Model A shows significantly better precision")
        if metrics_b.get("recall", 0) > metrics_a.get("recall", 0) + 0.1:
            recommendations.append("Model B shows significantly better recall")

        return recommendations

    def stop_test(self, test_id: str) -> ABTestResult:
        """Stop an active test and return final results.

        Args:
            test_id: Test ID

        Returns:
            Final test results
        """
        if test_id not in self.active_tests:
            raise ValueError(f"Test {test_id} not found")

        # Analyze final results
        result = self.analyze_test(test_id)

        # Remove from active tests
        del self.active_tests[test_id]

        logger.info(f"Stopped A/B test {test_id}")
        return result

    def get_test_status(self, test_id: str) -> dict[str, Any]:
        """Get current status of a test.

        Args:
            test_id: Test ID

        Returns:
            Test status information
        """
        if test_id not in self.active_tests:
            if test_id in self.test_results:
                return {"status": "completed", "result": self.test_results[test_id]}
            else:
                return {"status": "not_found"}

        config = self.active_tests[test_id]
        allocations = self.allocation_history.get(test_id, [])

        return {
            "status": "active",
            "config": config,
            "samples_collected": len(allocations),
            "samples_a": allocations.count(config.model_a_id),
            "samples_b": allocations.count(config.model_b_id),
            "current_performance": {
                "model_a": self._calculate_model_performance(test_id, "a"),
                "model_b": self._calculate_model_performance(test_id, "b"),
            },
        }
