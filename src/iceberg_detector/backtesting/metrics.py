"""Performance metrics and evaluation framework for backtesting.

This module provides comprehensive performance evaluation including accuracy
metrics, statistical analysis, and comparative benchmarking for iceberg detection.
"""

import logging
import statistics
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from ..models.detection import DetectionEvent

logger = logging.getLogger(__name__)


class BacktestResults(BaseModel):
    """Complete backtesting results container."""

    backtest_id: str
    symbol: str
    exchange: str
    start_time: datetime
    end_time: datetime
    replay_statistics: dict[str, Any]
    performance_metrics: dict[str, Any]
    validation_results: dict[str, Any]
    detector_names: list[str]
    total_detections: dict[str, int]
    ground_truth_available: bool


class PerformanceMetrics:
    """Comprehensive performance metrics calculator."""

    def __init__(self):
        """Initialize performance metrics calculator."""
        self.metrics_cache = {}

    def calculate_detector_metrics(
        self,
        detections: list[DetectionEvent],
        ground_truth: list[dict[str, Any]],
        replay_stats: dict[str, Any],
    ) -> dict[str, Any]:
        """Calculate comprehensive metrics for a detector.

        Args:
            detections: List of detection events
            ground_truth: Ground truth iceberg events
            replay_stats: Replay execution statistics

        Returns:
            Comprehensive metrics dictionary
        """
        metrics = {}

        # Basic detection statistics
        metrics.update(self._calculate_basic_stats(detections, replay_stats))

        # Accuracy metrics (if ground truth available)
        if ground_truth:
            metrics.update(self._calculate_accuracy_metrics(detections, ground_truth))

        # Detection quality metrics
        quality_metrics = self._calculate_quality_metrics(detections)
        metrics.update(quality_metrics)

        temporal_metrics = self._calculate_temporal_metrics(detections)
        confidence_metrics = self._calculate_confidence_metrics(detections)
        pattern_metrics = self._calculate_pattern_metrics(detections)

        # Preserve the flat keys used by existing callers while also exposing
        # nested analysis blocks for reporting and integration tests.
        metrics.update(temporal_metrics)
        metrics.update(confidence_metrics)
        metrics.update(pattern_metrics)

        metrics["temporal_analysis"] = temporal_metrics
        metrics["confidence_analysis"] = confidence_metrics
        metrics["pattern_analysis"] = pattern_metrics

        return metrics

    def _calculate_basic_stats(
        self, detections: list[DetectionEvent], replay_stats: dict[str, Any]
    ) -> dict[str, Any]:
        """Calculate basic detection statistics.

        Args:
            detections: Detection events
            replay_stats: Replay statistics

        Returns:
            Basic statistics dictionary
        """
        total_orderbooks = replay_stats.get("processed_orderbooks", 0)
        time_range_hours = replay_stats.get("time_range_hours", 1)

        return {
            "total_detections": len(detections),
            "detection_rate_per_hour": len(detections) / max(time_range_hours, 1),
            "detection_rate_per_orderbook": len(detections) / max(total_orderbooks, 1),
            "coverage_ratio": len(detections) / max(total_orderbooks, 1),
            "processing_time_efficiency": replay_stats.get(
                "processing_rate_per_second", 0
            ),
        }

    def _calculate_accuracy_metrics(
        self, detections: list[DetectionEvent], ground_truth: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Calculate accuracy metrics against ground truth.

        Args:
            detections: Detection events
            ground_truth: Ground truth events

        Returns:
            Accuracy metrics dictionary
        """
        if not ground_truth:
            return {"accuracy_note": "No ground truth available"}

        # Match detections to ground truth (simplified matching)
        matches = self._match_detections_to_ground_truth(detections, ground_truth)

        true_positives = len(matches)
        false_positives = len(detections) - true_positives
        false_negatives = len(ground_truth) - true_positives

        # Calculate metrics
        precision = true_positives / max(len(detections), 1)
        recall = true_positives / max(len(ground_truth), 1)
        f1_score = 2 * (precision * recall) / max(precision + recall, 1e-10)

        return {
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "accuracy": true_positives
            / max(true_positives + false_positives + false_negatives, 1),
            "specificity": "N/A - requires true negative count",
            "detection_matching_tolerance_minutes": 5,  # Used in matching logic
        }

    def _match_detections_to_ground_truth(
        self,
        detections: list[DetectionEvent],
        ground_truth: list[dict[str, Any]],
        tolerance_minutes: int = 5,
    ) -> list[tuple]:
        """Match detections to ground truth events.

        Args:
            detections: Detection events
            ground_truth: Ground truth events
            tolerance_minutes: Time tolerance for matching

        Returns:
            List of matched (detection, ground_truth) pairs
        """
        matches = []
        used_gt_indices = set()

        for detection in detections:
            best_match = None
            best_match_idx = None
            min_time_diff = float("inf")

            for i, gt_event in enumerate(ground_truth):
                if i in used_gt_indices:
                    continue

                # Simple matching based on timestamp and symbol
                if detection.symbol == gt_event.get(
                    "symbol"
                ) and detection.exchange == gt_event.get("exchange"):

                    # Convert ground truth timestamp if needed
                    gt_timestamp = gt_event.get("timestamp")
                    if isinstance(gt_timestamp, str):
                        gt_timestamp = datetime.fromisoformat(
                            gt_timestamp.replace("Z", "+00:00")
                        )

                    time_diff = (
                        abs((detection.timestamp - gt_timestamp).total_seconds()) / 60
                    )

                    if time_diff <= tolerance_minutes and time_diff < min_time_diff:
                        best_match = gt_event
                        best_match_idx = i
                        min_time_diff = time_diff

            if best_match is not None:
                matches.append((detection, best_match))
                used_gt_indices.add(best_match_idx)

        return matches

    def _calculate_quality_metrics(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Calculate detection quality metrics.

        Args:
            detections: Detection events

        Returns:
            Quality metrics dictionary
        """
        if not detections:
            return {"quality_note": "No detections to analyze"}

        # Estimate size accuracy (simplified)
        size_estimates = []
        size_ratios = []

        for detection in detections:
            if detection.estimated_size and detection.visible_size:
                size_estimates.append(float(detection.estimated_size))
                ratio = float(detection.estimated_size) / float(detection.visible_size)
                size_ratios.append(ratio)

        quality_metrics = {
            "detections_with_size_estimates": len(size_estimates),
            "size_estimate_completeness": len(size_estimates) / len(detections),
        }

        if size_estimates:
            quality_metrics.update(
                {
                    "avg_estimated_size": statistics.mean(size_estimates),
                    "median_estimated_size": statistics.median(size_estimates),
                    "size_estimate_std": (
                        statistics.stdev(size_estimates)
                        if len(size_estimates) > 1
                        else 0
                    ),
                }
            )

        if size_ratios:
            quality_metrics.update(
                {
                    "avg_size_ratio": statistics.mean(size_ratios),
                    "median_size_ratio": statistics.median(size_ratios),
                    "reasonable_size_ratio_count": sum(
                        1 for r in size_ratios if 2 <= r <= 50
                    ),
                }
            )

        return quality_metrics

    def _calculate_temporal_metrics(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Calculate temporal distribution metrics.

        Args:
            detections: Detection events

        Returns:
            Temporal metrics dictionary
        """
        if not detections:
            return {"temporal_note": "No detections to analyze"}

        timestamps = [d.timestamp for d in detections]
        timestamps.sort()

        # Calculate time intervals between detections
        intervals = []
        for i in range(1, len(timestamps)):
            interval = (timestamps[i] - timestamps[i - 1]).total_seconds()
            intervals.append(interval)

        # Hour distribution
        hour_distribution = {}
        for ts in timestamps:
            hour = ts.hour
            hour_distribution[hour] = hour_distribution.get(hour, 0) + 1

        temporal_metrics = {
            "detection_span_hours": (
                (timestamps[-1] - timestamps[0]).total_seconds() / 3600
                if len(timestamps) > 1
                else 0
            ),
            "hourly_distribution": hour_distribution,
            "most_active_hour": (
                max(hour_distribution.items(), key=lambda x: x[1])[0]
                if hour_distribution
                else None
            ),
            "least_active_hour": (
                min(hour_distribution.items(), key=lambda x: x[1])[0]
                if hour_distribution
                else None
            ),
        }

        if intervals:
            temporal_metrics.update(
                {
                    "avg_interval_minutes": statistics.mean(intervals) / 60,
                    "median_interval_minutes": statistics.median(intervals) / 60,
                    "min_interval_seconds": min(intervals),
                    "max_interval_seconds": max(intervals),
                    "interval_std_minutes": (
                        statistics.stdev(intervals) / 60 if len(intervals) > 1 else 0
                    ),
                }
            )

        return temporal_metrics

    def _calculate_confidence_metrics(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Calculate confidence-related metrics.

        Args:
            detections: Detection events

        Returns:
            Confidence metrics dictionary
        """
        if not detections:
            return {"confidence_note": "No detections to analyze"}

        confidence_scores = [
            d.confidence_score for d in detections if d.confidence_score is not None
        ]
        confidence_levels = [
            d.confidence for d in detections if d.confidence is not None
        ]

        confidence_metrics = {
            "detections_with_scores": len(confidence_scores),
            "score_completeness": len(confidence_scores) / len(detections),
        }

        if confidence_scores:
            confidence_metrics.update(
                {
                    "mean_confidence": statistics.mean(confidence_scores),
                    "median_confidence": statistics.median(confidence_scores),
                    "confidence_std": (
                        statistics.stdev(confidence_scores)
                        if len(confidence_scores) > 1
                        else 0
                    ),
                    "min_confidence": min(confidence_scores),
                    "max_confidence": max(confidence_scores),
                    "high_confidence_ratio": sum(
                        1 for s in confidence_scores if s >= 0.8
                    )
                    / len(confidence_scores),
                    "low_confidence_ratio": sum(
                        1 for s in confidence_scores if s <= 0.3
                    )
                    / len(confidence_scores),
                }
            )

        if confidence_levels:
            level_distribution = {}
            for level in confidence_levels:
                level_str = level.value if hasattr(level, "value") else str(level)
                level_distribution[level_str] = level_distribution.get(level_str, 0) + 1

            confidence_metrics["confidence_level_distribution"] = level_distribution

        return confidence_metrics

    def _calculate_pattern_metrics(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Calculate pattern-related metrics.

        Args:
            detections: Detection events

        Returns:
            Pattern metrics dictionary
        """
        if not detections:
            return {"pattern_note": "No detections to analyze"}

        # Analyze detected patterns
        pattern_counts = {}
        pattern_scores = {}
        patterns_per_detection = []

        for detection in detections:
            patterns_per_detection.append(len(detection.patterns))

            for pattern in detection.patterns:
                pattern_name = (
                    pattern.value if hasattr(pattern, "value") else str(pattern)
                )
                pattern_counts[pattern_name] = pattern_counts.get(pattern_name, 0) + 1

                # Collect pattern scores if available
                if (
                    detection.pattern_scores
                    and pattern_name in detection.pattern_scores
                ):
                    if pattern_name not in pattern_scores:
                        pattern_scores[pattern_name] = []
                    pattern_scores[pattern_name].append(
                        detection.pattern_scores[pattern_name]
                    )

        # Calculate averages for pattern scores
        avg_pattern_scores = {}
        for pattern, scores in pattern_scores.items():
            if scores:
                avg_pattern_scores[pattern] = statistics.mean(scores)

        pattern_metrics = {
            "unique_patterns_detected": len(pattern_counts),
            "pattern_frequency": {
                p: c / len(detections) for p, c in pattern_counts.items()
            },
            "most_common_pattern": (
                max(pattern_counts.items(), key=lambda x: x[1])[0]
                if pattern_counts
                else None
            ),
            "avg_patterns_per_detection": (
                statistics.mean(patterns_per_detection) if patterns_per_detection else 0
            ),
            "pattern_distribution": pattern_counts,
            "avg_pattern_scores": avg_pattern_scores,
        }

        return pattern_metrics


class BenchmarkComparator:
    """Compares detector performance against benchmarks."""

    def __init__(self):
        """Initialize benchmark comparator."""
        self.benchmarks = {}

    def add_benchmark(self, name: str, metrics: dict[str, Any]) -> None:
        """Add a benchmark for comparison.

        Args:
            name: Benchmark name
            metrics: Benchmark metrics
        """
        self.benchmarks[name] = metrics

    def compare_to_benchmarks(self, detector_metrics: dict[str, Any]) -> dict[str, Any]:
        """Compare detector metrics to benchmarks.

        Args:
            detector_metrics: Detector performance metrics

        Returns:
            Comparison results
        """
        if not self.benchmarks:
            return {"benchmark_note": "No benchmarks available for comparison"}

        comparisons = {}

        for benchmark_name, benchmark_metrics in self.benchmarks.items():
            comparison = {}

            # Compare key metrics
            key_metrics = ["precision", "recall", "f1_score", "detection_rate_per_hour"]

            for metric in key_metrics:
                if metric in detector_metrics and metric in benchmark_metrics:
                    detector_value = detector_metrics[metric]
                    benchmark_value = benchmark_metrics[metric]

                    if benchmark_value > 0:
                        improvement = (
                            (detector_value - benchmark_value) / benchmark_value * 100
                        )
                        comparison[f"{metric}_improvement_percent"] = improvement
                        comparison[f"{metric}_vs_benchmark"] = {
                            "detector": detector_value,
                            "benchmark": benchmark_value,
                            "better": detector_value > benchmark_value,
                        }

            comparisons[benchmark_name] = comparison

        return {"benchmark_comparisons": comparisons}


class StatisticalAnalyzer:
    """Advanced statistical analysis for detection performance."""

    def __init__(self):
        """Initialize statistical analyzer."""
        pass

    def analyze_detection_distribution(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Analyze statistical distribution of detections.

        Args:
            detections: Detection events

        Returns:
            Statistical distribution analysis
        """
        if not detections:
            return {"distribution_note": "No detections to analyze"}

        # Time-based distribution analysis
        timestamps = [d.timestamp for d in detections]
        hour_counts = [ts.hour for ts in timestamps]

        # Statistical tests for randomness
        analysis = {
            "temporal_analysis": self._analyze_temporal_distribution(timestamps),
            "confidence_analysis": self._analyze_confidence_distribution(detections),
            "size_analysis": self._analyze_size_distribution(detections),
        }

        return analysis

    def _analyze_temporal_distribution(
        self, timestamps: list[datetime]
    ) -> dict[str, Any]:
        """Analyze temporal distribution properties."""
        if len(timestamps) < 2:
            return {"note": "Insufficient data for temporal analysis"}

        # Convert to hourly distribution
        hourly_counts = {}
        for ts in timestamps:
            hour = ts.hour
            hourly_counts[hour] = hourly_counts.get(hour, 0) + 1

        # Calculate uniformity measures
        expected_per_hour = len(timestamps) / 24
        chi_square = sum(
            (count - expected_per_hour) ** 2 / expected_per_hour
            for count in hourly_counts.values()
        )

        return {
            "total_detections": len(timestamps),
            "hourly_distribution": hourly_counts,
            "chi_square_statistic": chi_square,
            "uniformity_score": 1
            / (1 + chi_square / 100),  # Normalized uniformity measure
            "most_active_hours": sorted(
                hourly_counts.items(), key=lambda x: x[1], reverse=True
            )[:3],
        }

    def _analyze_confidence_distribution(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Analyze confidence score distribution."""
        confidence_scores = [
            d.confidence_score for d in detections if d.confidence_score is not None
        ]

        if len(confidence_scores) < 2:
            return {"note": "Insufficient confidence data for analysis"}

        # Statistical measures
        mean_conf = statistics.mean(confidence_scores)
        median_conf = statistics.median(confidence_scores)
        std_conf = statistics.stdev(confidence_scores)

        # Distribution shape analysis
        skewness = self._calculate_skewness(confidence_scores, mean_conf, std_conf)

        return {
            "count": len(confidence_scores),
            "mean": mean_conf,
            "median": median_conf,
            "std": std_conf,
            "skewness": skewness,
            "distribution_shape": (
                "left_skewed"
                if skewness < -0.5
                else "right_skewed" if skewness > 0.5 else "symmetric"
            ),
            "quartiles": {
                "q1": self._percentile(confidence_scores, 25),
                "q3": self._percentile(confidence_scores, 75),
            },
        }

    def _analyze_size_distribution(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Analyze estimated size distribution."""
        estimated_sizes = [
            float(d.estimated_size) for d in detections if d.estimated_size is not None
        ]

        if len(estimated_sizes) < 2:
            return {"note": "Insufficient size data for analysis"}

        # Log-normal analysis (common for financial sizes)
        import math

        log_sizes = [math.log(size) for size in estimated_sizes if size > 0]

        if not log_sizes:
            return {"note": "No valid positive sizes for analysis"}

        return {
            "count": len(estimated_sizes),
            "mean_size": statistics.mean(estimated_sizes),
            "median_size": statistics.median(estimated_sizes),
            "size_range": {"min": min(estimated_sizes), "max": max(estimated_sizes)},
            "log_normal_params": {
                "log_mean": statistics.mean(log_sizes),
                "log_std": statistics.stdev(log_sizes) if len(log_sizes) > 1 else 0,
            },
        }

    def _calculate_skewness(
        self, values: list[float], mean: float, std: float
    ) -> float:
        """Calculate skewness of distribution."""
        if std == 0 or len(values) < 3:
            return 0.0

        n = len(values)
        skewness = sum(((x - mean) / std) ** 3 for x in values) / n
        return skewness

    def _percentile(self, values: list[float], percentile: int) -> float:
        """Calculate percentile of values."""
        sorted_values = sorted(values)
        n = len(sorted_values)
        if n == 0:
            return 0.0
        index = percentile * (n - 1) / 100
        lower = int(index)
        upper = min(lower + 1, n - 1)
        weight = index - lower
        return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight
