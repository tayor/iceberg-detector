"""Core backtesting engine for iceberg detection validation.

This module implements the main backtesting engine that orchestrates historical
data replay, feature computation, model execution, and performance evaluation.
"""

import logging
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config.models import IcebergConfig
from ..data.ingestion import DataIngestionInterface
from ..data.models import OrderBook, Trade
from ..features.pipeline import FeatureEngineeringPipeline
from ..models.detection import BaseDetector, DetectionEvent
from .metrics import BacktestResults, PerformanceMetrics
from .replay import HistoricalDataReplay
from .validation import GroundTruthLabeler, ValidationFramework

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Main backtesting engine for iceberg detection validation."""

    def __init__(
        self,
        data_source: DataIngestionInterface,
        feature_pipeline: FeatureEngineeringPipeline,
        detectors: list[BaseDetector],
        config: IcebergConfig | None = None,
    ):
        """Initialize backtesting engine.

        Args:
            data_source: Historical data source interface
            feature_pipeline: Feature computation pipeline
            detectors: List of detection models to evaluate
            config: Configuration instance
        """
        self.data_source = data_source
        self.feature_pipeline = feature_pipeline
        self.detectors = detectors
        from ..config.models import IcebergConfig

        self.config = config or IcebergConfig()

        # Components
        self.replay_engine = HistoricalDataReplay(data_source)
        self.ground_truth_labeler = GroundTruthLabeler()
        self.validation_framework = ValidationFramework()
        self.performance_metrics = PerformanceMetrics()

        # State
        self.current_backtest_id: str | None = None
        self.results_directory: Path | None = None

        logger.info(f"Initialized BacktestEngine with {len(detectors)} detectors")

    def run_backtest(
        self,
        symbol: str,
        exchange: str,
        start_time: datetime,
        end_time: datetime,
        output_directory: Path | None = None,
        ground_truth_file: Path | None = None,
    ) -> BacktestResults:
        """Run complete backtesting analysis.

        Args:
            symbol: Trading symbol to analyze
            exchange: Exchange name
            start_time: Backtest start time
            end_time: Backtest end time
            output_directory: Directory for results output
            ground_truth_file: Optional file with labeled iceberg events

        Returns:
            Comprehensive backtest results
        """
        backtest_id = f"{symbol}_{exchange}_{start_time.strftime('%Y%m%d_%H%M')}_{end_time.strftime('%Y%m%d_%H%M')}"
        self.current_backtest_id = backtest_id

        if output_directory:
            self.results_directory = output_directory / backtest_id
            self.results_directory.mkdir(parents=True, exist_ok=True)

        logger.info(f"Starting backtest {backtest_id}")
        logger.info(f"Period: {start_time} to {end_time}")

        try:
            # Load ground truth if available
            ground_truth_events = []
            if ground_truth_file and ground_truth_file.exists():
                ground_truth_events = self.ground_truth_labeler.load_ground_truth(
                    ground_truth_file
                )
                logger.info(f"Loaded {len(ground_truth_events)} ground truth events")

            # Initialize results collection
            all_detections: dict[str, list[DetectionEvent]] = {
                detector.name: [] for detector in self.detectors
            }
            all_orderbooks: list[OrderBook] = []
            all_trades: list[Trade] = []
            all_features: list[dict[str, float]] = []

            # Execute historical replay
            replay_stats = self._execute_replay(
                symbol,
                exchange,
                start_time,
                end_time,
                all_detections,
                all_orderbooks,
                all_trades,
                all_features,
            )

            # Calculate performance metrics
            performance_results = self._calculate_performance(
                all_detections, ground_truth_events, replay_stats
            )

            # Generate validation analysis
            validation_results = self._generate_validation_analysis(
                all_detections,
                all_orderbooks,
                all_trades,
                all_features,
                ground_truth_events,
            )

            # Compile final results
            results = BacktestResults(
                backtest_id=backtest_id,
                symbol=symbol,
                exchange=exchange,
                start_time=start_time,
                end_time=end_time,
                replay_statistics=replay_stats,
                performance_metrics=performance_results,
                validation_results=validation_results,
                detector_names=[d.name for d in self.detectors],
                total_detections={
                    name: len(detections) for name, detections in all_detections.items()
                },
                ground_truth_available=len(ground_truth_events) > 0,
            )

            # Save results if output directory specified
            if self.results_directory:
                self._save_results(
                    results, all_detections, all_orderbooks, all_features
                )

            logger.info(f"Backtest {backtest_id} completed successfully")
            logger.info(
                f"Total detections: {sum(len(dets) for dets in all_detections.values())}"
            )

            return results

        except Exception as e:
            logger.error(f"Backtest {backtest_id} failed: {e}")
            logger.error(traceback.format_exc())
            raise

    def _execute_replay(
        self,
        symbol: str,
        exchange: str,
        start_time: datetime,
        end_time: datetime,
        all_detections: dict[str, list[DetectionEvent]],
        all_orderbooks: list[OrderBook],
        all_trades: list[Trade],
        all_features: list[dict[str, float]],
    ) -> dict[str, Any]:
        """Execute historical data replay and detection.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Start time
            end_time: End time
            all_detections: Detection results collector
            all_orderbooks: Order book collector
            all_trades: Trade collector
            all_features: Features collector

        Returns:
            Replay statistics
        """
        logger.info("Starting historical data replay")

        processed_count = 0
        error_count = 0
        start_replay_time = datetime.utcnow()

        # Configure replay parameters with fallback handling
        replay_config = {
            "batch_size": getattr(
                getattr(self.config, "data", None), "batch_size", None
            )
            or 1000,
            "feature_window_seconds": getattr(
                getattr(self.config, "features", None), "medium_window", None
            )
            or 60,
            "trade_history_seconds": getattr(
                getattr(self.config, "features", None), "long_window", None
            )
            or 300,
        }

        try:
            # Stream historical data
            for orderbook, trades in self.replay_engine.replay_data(
                symbol, exchange, start_time, end_time, **replay_config
            ):
                try:
                    # Collect data for analysis
                    all_orderbooks.append(orderbook)
                    all_trades.extend(trades)

                    # Compute features
                    features = self.feature_pipeline.compute_features(orderbook, trades)
                    all_features.append(features)

                    # Run detection models
                    for detector in self.detectors:
                        try:
                            detections = detector.detect(orderbook, features, trades)
                            all_detections[detector.name].extend(detections)
                        except Exception as e:
                            logger.warning(f"Detection error in {detector.name}: {e}")
                            error_count += 1

                    processed_count += 1

                    # Progress logging
                    if processed_count % 1000 == 0:
                        elapsed = datetime.utcnow() - start_replay_time
                        rate = processed_count / elapsed.total_seconds()
                        logger.info(
                            f"Processed {processed_count} order books ({rate:.1f}/sec)"
                        )

                except Exception as e:
                    logger.warning(
                        f"Error processing orderbook at {orderbook.timestamp}: {e}"
                    )
                    error_count += 1

        except Exception as e:
            logger.error(f"Replay execution failed: {e}")
            raise

        total_time = datetime.utcnow() - start_replay_time
        processing_rate = (
            processed_count / total_time.total_seconds()
            if total_time.total_seconds() > 0
            else 0
        )

        replay_stats = {
            "processed_orderbooks": processed_count,
            "total_trades": len(all_trades),
            "processing_errors": error_count,
            "total_time_seconds": total_time.total_seconds(),
            "processing_rate_per_second": processing_rate,
            "time_range_hours": (end_time - start_time).total_seconds() / 3600,
            "data_compression_ratio": (
                processed_count / ((end_time - start_time).total_seconds() / 60)
                if (end_time - start_time).total_seconds() > 0
                else 0
            ),
        }

        logger.info(f"Replay completed: {processed_count} order books processed")
        logger.info(f"Processing rate: {processing_rate:.1f} order books/second")

        return replay_stats

    def _calculate_performance(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        ground_truth_events: list[dict[str, Any]],
        replay_stats: dict[str, Any],
    ) -> dict[str, Any]:
        """Calculate performance metrics for all detectors.

        Args:
            all_detections: Detection results by detector
            ground_truth_events: Ground truth labels
            replay_stats: Replay execution statistics

        Returns:
            Performance metrics for all detectors
        """
        logger.info("Calculating performance metrics")

        performance_results = {}

        for detector_name, detections in all_detections.items():
            try:
                # Calculate basic statistics
                detector_metrics = self.performance_metrics.calculate_detector_metrics(
                    detections, ground_truth_events, replay_stats
                )

                # Add detector-specific analysis
                detector_metrics.update(
                    {
                        "detection_frequency": len(detections)
                        / replay_stats.get("time_range_hours", 1),
                        "confidence_distribution": self._analyze_confidence_distribution(
                            detections
                        ),
                        "temporal_distribution": self._analyze_temporal_distribution(
                            detections
                        ),
                        "pattern_analysis": self._analyze_detected_patterns(detections),
                    }
                )

                performance_results[detector_name] = detector_metrics

                logger.info(f"{detector_name}: {len(detections)} detections")

            except Exception as e:
                logger.error(f"Performance calculation failed for {detector_name}: {e}")
                performance_results[detector_name] = {"error": str(e)}

        # Calculate comparative metrics
        performance_results["comparative_analysis"] = (
            self._calculate_comparative_metrics(all_detections)
        )

        return performance_results

    def _generate_validation_analysis(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        all_orderbooks: list[OrderBook],
        all_trades: list[Trade],
        all_features: list[dict[str, float]],
        ground_truth_events: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Generate comprehensive validation analysis.

        Args:
            all_detections: All detection results
            all_orderbooks: All order book snapshots
            all_trades: All trade data
            all_features: All computed features
            ground_truth_events: Ground truth labels

        Returns:
            Validation analysis results
        """
        logger.info("Generating validation analysis")

        try:
            validation_results = self.validation_framework.validate_detections(
                all_detections,
                all_orderbooks,
                all_trades,
                all_features,
                ground_truth_events,
            )

            # Add additional analysis
            validation_results.update(
                {
                    "market_condition_analysis": self._analyze_market_conditions(
                        all_orderbooks, all_detections
                    ),
                    "feature_importance_analysis": self._analyze_feature_importance(
                        all_features, all_detections
                    ),
                    "detection_clustering_analysis": self._analyze_detection_clustering(
                        all_detections, all_orderbooks
                    ),
                }
            )

            return validation_results

        except Exception as e:
            logger.error(f"Validation analysis failed: {e}")
            return {"error": str(e)}

    def _analyze_confidence_distribution(
        self, detections: list[DetectionEvent]
    ) -> dict[str, float]:
        """Analyze confidence score distribution."""
        if not detections:
            return {}

        confidence_scores = [
            d.confidence_score for d in detections if d.confidence_score is not None
        ]

        if not confidence_scores:
            return {}

        import statistics

        return {
            "mean": statistics.mean(confidence_scores),
            "median": statistics.median(confidence_scores),
            "std": (
                statistics.stdev(confidence_scores) if len(confidence_scores) > 1 else 0
            ),
            "min": min(confidence_scores),
            "max": max(confidence_scores),
            "high_confidence_ratio": sum(1 for s in confidence_scores if s >= 0.8)
            / len(confidence_scores),
        }

    def _analyze_temporal_distribution(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Analyze temporal distribution of detections."""
        if not detections:
            return {}

        timestamps = [d.timestamp for d in detections]

        # Group by hour of day
        hour_counts = {}
        for ts in timestamps:
            hour = ts.hour
            hour_counts[hour] = hour_counts.get(hour, 0) + 1

        return {
            "total_detections": len(detections),
            "detections_by_hour": hour_counts,
            "most_active_hour": (
                max(hour_counts.items(), key=lambda x: x[1])[0] if hour_counts else None
            ),
            "detection_span_hours": (
                (max(timestamps) - min(timestamps)).total_seconds() / 3600
                if timestamps
                else 0
            ),
        }

    def _analyze_detected_patterns(
        self, detections: list[DetectionEvent]
    ) -> dict[str, Any]:
        """Analyze patterns found in detections."""
        if not detections:
            return {}

        pattern_counts = {}
        pattern_scores = {}

        for detection in detections:
            for pattern in detection.patterns:
                pattern_name = (
                    pattern.value if hasattr(pattern, "value") else str(pattern)
                )
                pattern_counts[pattern_name] = pattern_counts.get(pattern_name, 0) + 1

                if (
                    detection.pattern_scores
                    and pattern_name in detection.pattern_scores
                ):
                    if pattern_name not in pattern_scores:
                        pattern_scores[pattern_name] = []
                    pattern_scores[pattern_name].append(
                        detection.pattern_scores[pattern_name]
                    )

        # Calculate average scores
        avg_pattern_scores = {}
        for pattern, scores in pattern_scores.items():
            if scores:
                import statistics

                avg_pattern_scores[pattern] = statistics.mean(scores)

        return {
            "pattern_counts": pattern_counts,
            "pattern_frequencies": {
                p: c / len(detections) for p, c in pattern_counts.items()
            },
            "average_pattern_scores": avg_pattern_scores,
            "most_common_pattern": (
                max(pattern_counts.items(), key=lambda x: x[1])[0]
                if pattern_counts
                else None
            ),
        }

    def _calculate_comparative_metrics(
        self, all_detections: dict[str, list[DetectionEvent]]
    ) -> dict[str, Any]:
        """Calculate comparative metrics across detectors."""
        if len(all_detections) < 2:
            return {}

        detector_names = list(all_detections.keys())
        comparative_metrics = {
            "detection_overlap": {},
            "detection_ratios": {},
            "confidence_comparison": {},
        }

        # Calculate pairwise overlaps
        for i, det1_name in enumerate(detector_names):
            for j, det2_name in enumerate(detector_names[i + 1 :], i + 1):
                det1_events = all_detections[det1_name]
                det2_events = all_detections[det2_name]

                # Simple overlap based on timestamp proximity (within 1 minute)
                overlap_count = 0
                for event1 in det1_events:
                    for event2 in det2_events:
                        time_diff = abs(
                            (event1.timestamp - event2.timestamp).total_seconds()
                        )
                        if (
                            time_diff <= 60
                            and event1.symbol == event2.symbol
                            and event1.side == event2.side
                        ):
                            overlap_count += 1
                            break

                overlap_key = f"{det1_name}_vs_{det2_name}"
                comparative_metrics["detection_overlap"][overlap_key] = {
                    "overlap_count": overlap_count,
                    "overlap_ratio": overlap_count
                    / max(len(det1_events), len(det2_events), 1),
                }

        return comparative_metrics

    def _analyze_market_conditions(
        self,
        all_orderbooks: list[OrderBook],
        all_detections: dict[str, list[DetectionEvent]],
    ) -> dict[str, Any]:
        """Analyze market conditions during detections."""
        if not all_orderbooks:
            return {}

        # Group market conditions
        market_conditions = {
            "high_volatility": [],
            "low_volatility": [],
            "wide_spread": [],
            "narrow_spread": [],
            "high_volume": [],
            "low_volume": [],
        }

        # Simple market condition classification
        for orderbook in all_orderbooks:
            if orderbook.spread and orderbook.mid_price:
                spread_bps = (
                    float(orderbook.spread) / float(orderbook.mid_price) * 10000
                )

                if spread_bps > 50:  # Arbitrary threshold
                    market_conditions["wide_spread"].append(orderbook.timestamp)
                else:
                    market_conditions["narrow_spread"].append(orderbook.timestamp)

        return {
            "market_condition_counts": {
                k: len(v) for k, v in market_conditions.items()
            },
            "total_periods_analyzed": len(all_orderbooks),
        }

    def _analyze_feature_importance(
        self,
        all_features: list[dict[str, float]],
        all_detections: dict[str, list[DetectionEvent]],
    ) -> dict[str, Any]:
        """Analyze feature importance for detections."""
        if not all_features or not any(all_detections.values()):
            return {}

        # Simple feature analysis - average features during detection periods
        detection_timestamps = set()
        for detections in all_detections.values():
            for detection in detections:
                detection_timestamps.add(detection.timestamp)

        # This is a simplified analysis - in practice you'd want more sophisticated methods
        feature_importance = {
            "total_features": len(all_features[0]) if all_features else 0,
            "detection_periods": len(detection_timestamps),
            "analysis_note": "Feature importance analysis requires more sophisticated statistical methods",
        }

        return feature_importance

    def _analyze_detection_clustering(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        all_orderbooks: list[OrderBook],
    ) -> dict[str, Any]:
        """Analyze clustering patterns in detections."""
        clustering_analysis = {}

        for detector_name, detections in all_detections.items():
            if not detections:
                continue

            # Simple clustering based on temporal proximity
            clusters = []
            current_cluster = [detections[0]] if detections else []

            for i in range(1, len(detections)):
                prev_detection = detections[i - 1]
                curr_detection = detections[i]

                time_gap = (
                    curr_detection.timestamp - prev_detection.timestamp
                ).total_seconds()

                if time_gap <= 300:  # 5 minutes threshold
                    current_cluster.append(curr_detection)
                else:
                    if current_cluster:
                        clusters.append(current_cluster)
                    current_cluster = [curr_detection]

            if current_cluster:
                clusters.append(current_cluster)

            clustering_analysis[detector_name] = {
                "total_clusters": len(clusters),
                "avg_cluster_size": (
                    sum(len(cluster) for cluster in clusters) / len(clusters)
                    if clusters
                    else 0
                ),
                "max_cluster_size": (
                    max(len(cluster) for cluster in clusters) if clusters else 0
                ),
                "isolated_detections": sum(
                    1 for cluster in clusters if len(cluster) == 1
                ),
            }

        return clustering_analysis

    def _save_results(
        self,
        results: BacktestResults,
        all_detections: dict[str, list[DetectionEvent]],
        all_orderbooks: list[OrderBook],
        all_features: list[dict[str, float]],
    ) -> None:
        """Save backtest results to files."""
        if not self.results_directory:
            return

        try:
            # Save main results
            import json

            results_file = self.results_directory / "backtest_results.json"
            with open(results_file, "w") as f:
                # Convert to serializable format
                results_dict = {
                    "backtest_id": results.backtest_id,
                    "symbol": results.symbol,
                    "exchange": results.exchange,
                    "start_time": results.start_time.isoformat(),
                    "end_time": results.end_time.isoformat(),
                    "replay_statistics": results.replay_statistics,
                    "performance_metrics": results.performance_metrics,
                    "validation_results": results.validation_results,
                    "detector_names": results.detector_names,
                    "total_detections": results.total_detections,
                    "ground_truth_available": results.ground_truth_available,
                }
                json.dump(results_dict, f, indent=2, default=str)

            # Save detection events
            detections_file = self.results_directory / "detections.json"
            serializable_detections = {}
            for detector_name, detections in all_detections.items():
                serializable_detections[detector_name] = [
                    {
                        "detection_id": d.detection_id,
                        "timestamp": d.timestamp.isoformat(),
                        "symbol": d.symbol,
                        "exchange": d.exchange,
                        "confidence_score": d.confidence_score,
                        "side": (
                            d.side.value if hasattr(d.side, "value") else str(d.side)
                        ),
                        "estimated_size": (
                            str(d.estimated_size) if d.estimated_size else None
                        ),
                        "visible_size": str(d.visible_size) if d.visible_size else None,
                        "price_level": str(d.price_level) if d.price_level else None,
                        "patterns": [
                            p.value if hasattr(p, "value") else str(p)
                            for p in d.patterns
                        ],
                    }
                    for d in detections
                ]

            with open(detections_file, "w") as f:
                json.dump(serializable_detections, f, indent=2)

            logger.info(f"Results saved to {self.results_directory}")

        except Exception as e:
            logger.error(f"Failed to save results: {e}")
