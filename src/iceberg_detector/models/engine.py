"""Detection engine for orchestrating iceberg detection across multiple algorithms.

This module provides a unified interface for running different detection methods
and combining their results into comprehensive detection reports.
"""

import logging
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from ..config.models import DetectionConfig, get_config
from ..data.models import OrderBook, Trade
from ..features.pipeline import FeatureEngineeringPipeline
from .detection import (
    BaseDetector,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    DetectionResult,
)
from .random_forest import RandomForestDetector
from .rule_based import RuleBasedDetector, ThresholdConfig

logger = logging.getLogger(__name__)


class EnsembleVoteDetector(BaseDetector):
    """Simple ensemble detector that merges outputs from multiple base detectors."""

    def __init__(
        self,
        detectors: dict[DetectionMethod, BaseDetector],
        min_consensus: int = 1,
    ) -> None:
        super().__init__("EnsembleVoteDetector")
        if min_consensus < 1:
            raise ValueError("min_consensus must be >= 1")
        if not detectors:
            raise ValueError("At least one detector is required for ensemble mode")

        self.detectors = detectors
        self.min_consensus = min_consensus
        self.total_votes = 0

    def detect(
        self,
        orderbook: OrderBook,
        features: dict[str, float],
        trade_history: list[Trade],
    ) -> list[DetectionEvent]:
        vote_map: dict[
            tuple[str, Decimal, str], list[tuple[DetectionMethod, DetectionEvent]]
        ] = defaultdict(list)

        for method, detector in self.detectors.items():
            try:
                detections = detector.detect(orderbook, features, trade_history)
            except Exception as exc:  # pragma: no cover - defensive guard
                logger.error(
                    "Ensemble source detector %s failed: %s", method.value, exc
                )
                continue

            for detection in detections:
                key = (
                    detection.side.value,
                    detection.price_level,
                    detection.symbol,
                )
                vote_map[key].append((method, detection))

        if not vote_map:
            return []

        ensemble_detections: list[DetectionEvent] = []

        for votes in vote_map.values():
            if len(votes) < self.min_consensus:
                continue

            source_methods = [method.value for method, _ in votes]
            source_events = [event for _, event in votes]
            exemplar = max(source_events, key=lambda event: event.confidence_score)

            confidence_score = sum(
                event.confidence_score for event in source_events
            ) / len(source_events)
            confidence = self._to_confidence_label(confidence_score)

            merged_patterns = sorted(
                {pattern for event in source_events for pattern in event.patterns},
                key=lambda pattern: pattern.value,
            )

            pattern_scores: dict[str, list[float]] = defaultdict(list)
            for event in source_events:
                for key, value in event.pattern_scores.items():
                    pattern_scores[key].append(value)
            merged_pattern_scores = {
                key: sum(values) / len(values) for key, values in pattern_scores.items()
            }

            supporting_features: dict[str, float] = {}
            for event in source_events:
                for key, value in event.supporting_features.items():
                    if key not in supporting_features or abs(value) > abs(
                        supporting_features[key]
                    ):
                        supporting_features[key] = value

            model_outputs = dict(exemplar.model_outputs)
            model_outputs.update(
                {
                    "ensemble_votes": len(source_events),
                    "ensemble_min_consensus": self.min_consensus,
                    "ensemble_source_methods": source_methods,
                    "ensemble_source_confidences": [
                        event.confidence_score for event in source_events
                    ],
                }
            )

            market_context = dict(exemplar.market_context)
            market_context.update(
                {
                    "ensemble_votes": len(source_events),
                    "ensemble_source_methods": source_methods,
                }
            )

            ensemble_detections.append(
                DetectionEvent(
                    detection_id=f"ensemble_{uuid.uuid4().hex[:12]}",
                    timestamp=datetime.now(UTC),
                    symbol=exemplar.symbol,
                    exchange=exemplar.exchange,
                    method=DetectionMethod.ENSEMBLE,
                    confidence=confidence,
                    confidence_score=confidence_score,
                    side=exemplar.side,
                    estimated_size=exemplar.estimated_size,
                    visible_size=exemplar.visible_size,
                    price_level=exemplar.price_level,
                    patterns=merged_patterns,
                    pattern_scores=merged_pattern_scores,
                    market_context=market_context,
                    supporting_features=supporting_features,
                    model_outputs=model_outputs,
                )
            )

        ensemble_detections.sort(
            key=lambda detection: detection.confidence_score, reverse=True
        )
        self.total_votes += sum(len(votes) for votes in vote_map.values())
        self.detection_count += len(ensemble_detections)
        if ensemble_detections:
            self.last_detection_time = ensemble_detections[0].timestamp

        return ensemble_detections

    def get_detection_statistics(self) -> dict[str, Any]:
        return {
            "detector_name": self.name,
            "min_consensus": self.min_consensus,
            "source_detectors": [method.value for method in self.detectors],
            "detections_emitted": self.detection_count,
            "total_votes_observed": self.total_votes,
            "last_detection_time": (
                self.last_detection_time.isoformat()
                if self.last_detection_time is not None
                else None
            ),
        }

    @staticmethod
    def _to_confidence_label(score: float) -> DetectionConfidence:
        if score >= 0.9:
            return DetectionConfidence.VERY_HIGH
        if score >= 0.75:
            return DetectionConfidence.HIGH
        if score >= 0.6:
            return DetectionConfidence.MEDIUM
        return DetectionConfidence.LOW


class DetectionEngine:
    """Main detection engine that orchestrates multiple detection algorithms."""

    def __init__(
        self,
        feature_pipeline: FeatureEngineeringPipeline,
        detection_config: DetectionConfig | None = None,
    ):
        """Initialize detection engine.

        Args:
            feature_pipeline: Feature engineering pipeline
            detection_config: Detection configuration (uses global config if None)
        """
        self.feature_pipeline = feature_pipeline
        self.detection_config = detection_config or get_config().detection

        # Initialize detectors
        self.detectors: dict[DetectionMethod, BaseDetector] = {}
        self._initialize_detectors()

        # Detection state
        self.is_running = False
        self.total_analyses = 0
        self.detection_history: list[DetectionEvent] = []
        self.analysis_history: list[DetectionResult] = []

        # Performance tracking
        self.performance_stats = {
            "total_processing_time_ms": 0.0,
            "avg_processing_time_ms": 0.0,
            "total_memory_usage_mb": 0.0,
            "avg_memory_usage_mb": 0.0,
        }

        logger.info(
            f"Initialized detection engine with {len(self.detectors)} detectors"
        )

    def _initialize_detectors(self) -> None:
        """Initialize detection algorithms based on configuration."""

        ml_source_detectors: dict[DetectionMethod, BaseDetector] = {}

        # Rule-based detector
        if self.detection_config.enable_rule_based:
            threshold_config = ThresholdConfig(
                min_iceberg_size=self.detection_config.min_iceberg_size,
                size_consistency_threshold=self.detection_config.size_consistency_threshold,
                time_persistence_minutes=self.detection_config.time_persistence_minutes,
                volume_spike_threshold=self.detection_config.volume_spike_threshold,
                order_arrival_rate_threshold=self.detection_config.order_arrival_rate_threshold,
                trade_size_clustering_threshold=self.detection_config.size_distribution_threshold,
                pattern_confidence_threshold=self.detection_config.pattern_confidence_threshold,
                minimum_pattern_count=2,  # Require at least 2 patterns
                min_market_depth=self.detection_config.min_iceberg_size
                * 5,  # 5x min iceberg size
                max_spread_bps=100,  # 1% max spread
                min_liquidity_ratio=0.5,
            )

            self.detectors[DetectionMethod.RULE_BASED] = RuleBasedDetector(
                threshold_config
            )
            logger.info("Initialized rule-based detector")

        # Random Forest detector
        if self.detection_config.enable_ml_models:
            # Check if a trained model exists
            model_path = self.detection_config.model_storage_path / "random_forest.pkl"
            rf_detector = RandomForestDetector(
                model_path=model_path if model_path.exists() else None,
                confidence_threshold=self.detection_config.ml_confidence_threshold,
            )
            self.detectors[DetectionMethod.RANDOM_FOREST] = rf_detector
            ml_source_detectors[DetectionMethod.RANDOM_FOREST] = rf_detector
            logger.info(
                f"Initialized Random Forest detector (trained: {rf_detector.is_trained})"
            )

            if self.detection_config.enable_lstm_model:
                try:
                    from .lstm import LSTMDetector
                except Exception as exc:  # pragma: no cover - dependency guard
                    logger.warning("LSTM detector unavailable: %s", exc)
                else:
                    lstm_path = self.detection_config.model_storage_path / "lstm.pkl"
                    lstm_detector = LSTMDetector(
                        model_path=lstm_path if lstm_path.exists() else None,
                        confidence_threshold=self.detection_config.ml_confidence_threshold,
                    )
                    self.detectors[DetectionMethod.LSTM] = lstm_detector
                    ml_source_detectors[DetectionMethod.LSTM] = lstm_detector
                    logger.info(
                        "Initialized LSTM detector (trained: %s)",
                        lstm_detector.is_trained,
                    )

            if self.detection_config.enable_ensemble and ml_source_detectors:
                ensemble_detector = EnsembleVoteDetector(
                    detectors=ml_source_detectors,
                    min_consensus=self.detection_config.ensemble_min_consensus,
                )
                self.detectors[DetectionMethod.ENSEMBLE] = ensemble_detector
                logger.info(
                    "Initialized ensemble detector over %d source models",
                    len(ml_source_detectors),
                )

    def analyze_market_data(
        self, orderbook: OrderBook, trade_history: list[Trade] | None = None
    ) -> DetectionResult:
        """Analyze market data for iceberg patterns.

        Args:
            orderbook: Current order book snapshot
            trade_history: Recent trade history (optional)

        Returns:
            Detection analysis result
        """
        start_time = time.perf_counter()
        analysis_id = f"analysis_{int(time.time() * 1000)}"

        try:
            # Prepare data
            trade_history = trade_history or []

            # Add data to feature pipeline
            for trade in trade_history:
                self.feature_pipeline.add_trade(trade)
            self.feature_pipeline.add_orderbook(orderbook)

            # Calculate features
            features = self.feature_pipeline.calculate_all_features(orderbook)
            logger.debug(f"Calculated {len(features)} features for analysis")

            # Run detections
            all_detections = []
            for method, detector in self.detectors.items():
                try:
                    detections = detector.detect(orderbook, features, trade_history)
                    all_detections.extend(detections)
                    logger.debug(
                        f"{method.value} detector found {len(detections)} icebergs"
                    )
                except Exception as e:
                    logger.error(f"Error in {method.value} detector: {e}")

            # Post-process detections
            processed_detections = self._post_process_detections(
                all_detections, orderbook
            )

            # Calculate processing metrics
            end_time = time.perf_counter()
            processing_time_ms = (end_time - start_time) * 1000

            # Estimate memory usage (simplified)
            memory_usage_mb = (
                len(features) * 8  # Features
                + len(trade_history) * 200  # Trades
                + len(orderbook.bids.levels) * 100  # Order book
                + len(orderbook.asks.levels) * 100
            ) / (1024 * 1024)

            # Create result
            result = DetectionResult(
                analysis_id=analysis_id,
                timestamp=datetime.now(UTC),
                symbol=orderbook.symbol,
                exchange=orderbook.exchange,
                icebergs_detected=processed_detections,
                detection_count=len(processed_detections),
                analysis_window_seconds=300,  # Default 5-minute window
                orderbook_updates_analyzed=1,
                trades_analyzed=len(trade_history),
                feature_summary=self._create_feature_summary(features),
                feature_count=len(features),
                processing_time_ms=processing_time_ms,
                memory_usage_mb=memory_usage_mb,
            )

            # Update statistics
            self._update_statistics(result)

            # Store results
            self.detection_history.extend(processed_detections)
            self.analysis_history.append(result)

            # Cleanup old history
            self._cleanup_history()

            logger.info(
                f"Analysis {analysis_id} completed: {len(processed_detections)} icebergs detected"
            )

            return result

        except Exception as e:
            logger.error(f"Error in market data analysis: {e}")
            # Return empty result on error
            return DetectionResult(
                analysis_id=analysis_id,
                timestamp=datetime.now(UTC),
                symbol=orderbook.symbol,
                exchange=orderbook.exchange,
                icebergs_detected=[],
                detection_count=0,
                analysis_window_seconds=1,  # Minimum valid value
                orderbook_updates_analyzed=0,
                trades_analyzed=0,
                feature_summary={},
                feature_count=0,
                processing_time_ms=0.0,
                memory_usage_mb=0.0,
            )

    def analyze_historical_data(
        self, orderbooks: list[OrderBook], trades: list[Trade] | None = None
    ) -> list[DetectionResult]:
        """Analyze historical market data for iceberg patterns.

        Args:
            orderbooks: List of historical order book snapshots
            trades: List of historical trades (optional)

        Returns:
            List of detection results for each analysis window
        """
        logger.info(f"Starting historical analysis of {len(orderbooks)} order books")

        results = []
        trades = trades or []
        trade_index = 0

        for i, orderbook in enumerate(orderbooks):
            try:
                # Find trades for this time window
                window_start = orderbook.timestamp - timedelta(minutes=5)
                window_end = orderbook.timestamp

                window_trades = []
                while (
                    trade_index < len(trades)
                    and trades[trade_index].timestamp < window_end
                ):
                    if trades[trade_index].timestamp >= window_start:
                        window_trades.append(trades[trade_index])
                    trade_index += 1

                # Analyze this window
                result = self.analyze_market_data(orderbook, window_trades)
                results.append(result)

                if (i + 1) % 100 == 0:
                    logger.info(f"Processed {i + 1}/{len(orderbooks)} order books")

            except Exception as e:
                logger.error(f"Error analyzing orderbook {i}: {e}")
                continue

        logger.info(f"Historical analysis completed: {len(results)} results generated")
        return results

    def get_recent_detections(self, hours: int = 1) -> list[DetectionEvent]:
        """Get recent detection events.

        Args:
            hours: Number of hours to look back

        Returns:
            List of recent detection events
        """
        cutoff_time = datetime.now(UTC) - timedelta(hours=hours)
        return [
            detection
            for detection in self.detection_history
            if detection.timestamp >= cutoff_time
        ]

    def get_detection_summary(self, hours: int = 24) -> dict[str, Any]:
        """Get summary of detection activity.

        Args:
            hours: Number of hours to summarize

        Returns:
            Detection summary statistics
        """
        cutoff_time = datetime.now(UTC) - timedelta(hours=hours)

        recent_detections = [
            d for d in self.detection_history if d.timestamp >= cutoff_time
        ]

        recent_analyses = [
            a for a in self.analysis_history if a.timestamp >= cutoff_time
        ]

        # Calculate statistics
        total_detections = len(recent_detections)
        total_analyses = len(recent_analyses)

        confidence_distribution = {}
        method_distribution = {}
        pattern_distribution = {}

        for detection in recent_detections:
            # Confidence distribution
            conf_level = detection.confidence.value
            confidence_distribution[conf_level] = (
                confidence_distribution.get(conf_level, 0) + 1
            )

            # Method distribution
            method = detection.method.value
            method_distribution[method] = method_distribution.get(method, 0) + 1

            # Pattern distribution
            for pattern in detection.patterns:
                pattern_name = pattern.value
                pattern_distribution[pattern_name] = (
                    pattern_distribution.get(pattern_name, 0) + 1
                )

        # Performance metrics
        avg_processing_time = 0.0
        avg_memory_usage = 0.0
        if recent_analyses:
            avg_processing_time = sum(
                a.processing_time_ms for a in recent_analyses
            ) / len(recent_analyses)
            avg_memory_usage = sum(a.memory_usage_mb for a in recent_analyses) / len(
                recent_analyses
            )

        return {
            "period_hours": hours,
            "total_detections": total_detections,
            "total_analyses": total_analyses,
            "detection_rate": total_detections / max(total_analyses, 1),
            "confidence_distribution": confidence_distribution,
            "method_distribution": method_distribution,
            "pattern_distribution": pattern_distribution,
            "performance": {
                "avg_processing_time_ms": avg_processing_time,
                "avg_memory_usage_mb": avg_memory_usage,
            },
            "detector_stats": {
                method.value: detector.get_detection_statistics()
                for method, detector in self.detectors.items()
            },
        }

    def get_detector_by_method(self, method: DetectionMethod) -> BaseDetector | None:
        """Get detector by method type.

        Args:
            method: Detection method

        Returns:
            Detector instance or None if not found
        """
        return self.detectors.get(method)

    def add_detector(self, method: DetectionMethod, detector: BaseDetector) -> None:
        """Add a new detector to the engine.

        Args:
            method: Detection method type
            detector: Detector instance
        """
        self.detectors[method] = detector
        logger.info(f"Added {method.value} detector to engine")

    def remove_detector(self, method: DetectionMethod) -> None:
        """Remove a detector from the engine.

        Args:
            method: Detection method to remove
        """
        if method in self.detectors:
            del self.detectors[method]
            logger.info(f"Removed {method.value} detector from engine")

    def _post_process_detections(
        self, detections: list[DetectionEvent], orderbook: OrderBook
    ) -> list[DetectionEvent]:
        """Post-process detection events to remove duplicates and apply filters.

        Args:
            detections: Raw detection events
            orderbook: Current order book

        Returns:
            Processed detection events
        """
        if not detections:
            return []

        # Remove duplicate detections at same price level
        seen_levels: set[tuple] = set()
        unique_detections = []

        for detection in detections:
            level_key = (detection.side, detection.price_level, detection.symbol)
            if level_key not in seen_levels:
                seen_levels.add(level_key)
                unique_detections.append(detection)

        # Sort by confidence score (highest first)
        unique_detections.sort(key=lambda x: x.confidence_score, reverse=True)

        # Apply additional filters if configured
        if self.detection_config.enable_fp_reduction:
            unique_detections = self._apply_false_positive_reduction(
                unique_detections, orderbook
            )

        return unique_detections

    def _apply_false_positive_reduction(
        self, detections: list[DetectionEvent], orderbook: OrderBook
    ) -> list[DetectionEvent]:
        """Apply false positive reduction filters.

        Args:
            detections: Detection events to filter
            orderbook: Current order book

        Returns:
            Filtered detection events
        """
        filtered = []

        for detection in detections:
            # Check liquidity conditions
            if self.detection_config.liquidity_check:
                total_depth = sum(level.size for level in orderbook.bids[:10]) + sum(
                    level.size for level in orderbook.asks[:10]
                )

                if detection.estimated_size > total_depth * 0.5:
                    logger.debug(
                        "Filtered detection: too large relative to market depth"
                    )
                    continue

            # Check market impact threshold
            if orderbook.spread and orderbook.mid_price:
                spread_ratio = float(orderbook.spread / orderbook.mid_price)
                if spread_ratio > self.detection_config.market_impact_threshold:
                    logger.debug(
                        f"Filtered detection: spread too wide ({spread_ratio:.4f})"
                    )
                    continue

            filtered.append(detection)

        return filtered

    def _create_feature_summary(self, features: dict[str, float]) -> dict[str, float]:
        """Create summary of key features.

        Args:
            features: All computed features

        Returns:
            Summary of key features
        """
        key_features = [
            "volume_clustering_iceberg_probability",
            "trade_size_60s_iceberg_probability",
            "persistence_iceberg_candidates",
            "imbalance_volume_momentum",
            "volume_concentration_gini_asymmetry",
        ]

        summary = {}
        for key in key_features:
            if key in features:
                summary[key] = features[key]

        return summary

    def _update_statistics(self, result: DetectionResult) -> None:
        """Update engine performance statistics.

        Args:
            result: Detection result to incorporate
        """
        self.total_analyses += 1

        # Update performance stats
        self.performance_stats["total_processing_time_ms"] += result.processing_time_ms
        self.performance_stats["avg_processing_time_ms"] = (
            self.performance_stats["total_processing_time_ms"] / self.total_analyses
        )

        self.performance_stats["total_memory_usage_mb"] += result.memory_usage_mb
        self.performance_stats["avg_memory_usage_mb"] = (
            self.performance_stats["total_memory_usage_mb"] / self.total_analyses
        )

    def _cleanup_history(self) -> None:
        """Clean up old detection and analysis history."""
        cutoff_time = datetime.now(UTC) - timedelta(hours=24)

        # Keep only recent detections
        self.detection_history = [
            d for d in self.detection_history if d.timestamp >= cutoff_time
        ]

        # Keep only recent analyses
        self.analysis_history = [
            a for a in self.analysis_history if a.timestamp >= cutoff_time
        ]

    def reset_all_statistics(self) -> None:
        """Reset all detection statistics."""
        self.total_analyses = 0
        self.detection_history.clear()
        self.analysis_history.clear()

        self.performance_stats = {
            "total_processing_time_ms": 0.0,
            "avg_processing_time_ms": 0.0,
            "total_memory_usage_mb": 0.0,
            "avg_memory_usage_mb": 0.0,
        }

        for detector in self.detectors.values():
            detector.reset_statistics()

        logger.info("Reset all detection engine statistics")


def create_detection_engine(
    feature_pipeline: FeatureEngineeringPipeline,
    detection_config: DetectionConfig | None = None,
) -> DetectionEngine:
    """Create a detection engine with default configuration.

    Args:
        feature_pipeline: Feature engineering pipeline
        detection_config: Detection configuration (optional)

    Returns:
        Configured detection engine
    """
    return DetectionEngine(feature_pipeline, detection_config)
