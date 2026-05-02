"""Validation framework for iceberg detection accuracy and ground truth analysis.

This module provides comprehensive validation capabilities including ground truth
handling, detection accuracy assessment, and result quality evaluation.
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..data.models import OrderBook, Trade
from ..models.detection import DetectionEvent

logger = logging.getLogger(__name__)


class GroundTruthLabeler:
    """Handles ground truth data loading and processing."""

    def __init__(self):
        """Initialize ground truth labeler."""
        self.supported_formats = ["json", "csv"]

    def load_ground_truth(self, file_path: Path) -> list[dict[str, Any]]:
        """Load ground truth iceberg events from file.

        Args:
            file_path: Path to ground truth file

        Returns:
            List of ground truth events
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Ground truth file not found: {file_path}")

        suffix = file_path.suffix.lower()

        try:
            if suffix == ".json":
                return self._load_json_ground_truth(file_path)
            elif suffix == ".csv":
                return self._load_csv_ground_truth(file_path)
            else:
                raise ValueError(f"Unsupported ground truth format: {suffix}")

        except Exception as e:
            logger.error(f"Failed to load ground truth from {file_path}: {e}")
            raise

    def _load_json_ground_truth(self, file_path: Path) -> list[dict[str, Any]]:
        """Load ground truth from JSON file.

        Args:
            file_path: JSON file path

        Returns:
            List of ground truth events
        """
        with open(file_path) as f:
            data = json.load(f)

        # Normalize data format
        if isinstance(data, dict):
            if "events" in data:
                events = data["events"]
            elif "icebergs" in data:
                events = data["icebergs"]
            else:
                events = [data]  # Single event
        else:
            events = data

        # Validate and normalize each event
        normalized_events = []
        for event in events:
            normalized_event = self._normalize_ground_truth_event(event)
            if normalized_event:
                normalized_events.append(normalized_event)

        logger.info(f"Loaded {len(normalized_events)} ground truth events from JSON")
        return normalized_events

    def _load_csv_ground_truth(self, file_path: Path) -> list[dict[str, Any]]:
        """Load ground truth from CSV file.

        Args:
            file_path: CSV file path

        Returns:
            List of ground truth events
        """
        import csv

        events = []
        with open(file_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                normalized_event = self._normalize_ground_truth_event(row)
                if normalized_event:
                    events.append(normalized_event)

        logger.info(f"Loaded {len(events)} ground truth events from CSV")
        return events

    def _normalize_ground_truth_event(
        self, event: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Normalize ground truth event to standard format.

        Args:
            event: Raw ground truth event

        Returns:
            Normalized event or None if invalid
        """
        try:
            casefold_event = {str(key).lower(): value for key, value in event.items()}

            # Required fields
            required_fields = ["timestamp", "symbol", "exchange"]
            for field in required_fields:
                if field not in casefold_event:
                    logger.warning(
                        f"Missing required field '{field}' in ground truth event"
                    )
                    return None

            # Normalize timestamp
            timestamp_str = casefold_event.get("timestamp")
            if isinstance(timestamp_str, str):
                # Try multiple timestamp formats
                for fmt in [
                    "%Y-%m-%d %H:%M:%S",
                    "%Y-%m-%dT%H:%M:%S",
                    "%Y-%m-%dT%H:%M:%S.%f",
                ]:
                    try:
                        timestamp = datetime.strptime(
                            timestamp_str.replace("Z", ""), fmt
                        )
                        break
                    except ValueError:
                        continue
                else:
                    # Try ISO format
                    timestamp = datetime.fromisoformat(
                        timestamp_str.replace("Z", "+00:00")
                    )
            else:
                timestamp = timestamp_str

            # Create normalized event
            normalized = {
                "timestamp": timestamp,
                "symbol": casefold_event.get("symbol"),
                "exchange": casefold_event.get("exchange"),
                "side": casefold_event.get("side", "unknown"),
                "price": (
                    float(casefold_event["price"])
                    if casefold_event.get("price") is not None
                    else None
                ),
                "estimated_size": (
                    float(casefold_event["estimated_size"])
                    if casefold_event.get("estimated_size") is not None
                    else None
                ),
                "visible_size": (
                    float(casefold_event["visible_size"])
                    if casefold_event.get("visible_size") is not None
                    else None
                ),
                "confidence": (
                    float(casefold_event["confidence"])
                    if casefold_event.get("confidence") is not None
                    else None
                ),
                "patterns": casefold_event.get("patterns", []),
                "metadata": {
                    k: v
                    for k, v in event.items()
                    if str(k).lower()
                    not in [
                        "timestamp",
                        "symbol",
                        "exchange",
                        "side",
                        "price",
                        "estimated_size",
                        "visible_size",
                        "confidence",
                        "patterns",
                    ]
                },
            }

            return normalized

        except Exception as e:
            logger.warning(f"Failed to normalize ground truth event: {e}")
            return None

    def create_synthetic_ground_truth(
        self, detections: list[DetectionEvent], confidence_threshold: float = 0.8
    ) -> list[dict[str, Any]]:
        """Create synthetic ground truth from high-confidence detections.

        Args:
            detections: Detection events
            confidence_threshold: Minimum confidence for synthetic ground truth

        Returns:
            Synthetic ground truth events
        """
        synthetic_gt = []

        for detection in detections:
            if (
                detection.confidence_score is not None
                and detection.confidence_score >= confidence_threshold
            ):

                gt_event = {
                    "timestamp": detection.timestamp,
                    "symbol": detection.symbol,
                    "exchange": detection.exchange,
                    "side": (
                        detection.side.value
                        if hasattr(detection.side, "value")
                        else str(detection.side)
                    ),
                    "price": (
                        float(detection.price_level) if detection.price_level else None
                    ),
                    "estimated_size": (
                        float(detection.estimated_size)
                        if detection.estimated_size
                        else None
                    ),
                    "visible_size": (
                        float(detection.visible_size)
                        if detection.visible_size
                        else None
                    ),
                    "confidence": detection.confidence_score,
                    "patterns": [
                        p.value if hasattr(p, "value") else str(p)
                        for p in detection.patterns
                    ],
                    "metadata": {
                        "source": "synthetic",
                        "original_detection_id": detection.detection_id,
                        "method": (
                            detection.method.value
                            if hasattr(detection.method, "value")
                            else str(detection.method)
                        ),
                    },
                }

                synthetic_gt.append(gt_event)

        logger.info(f"Created {len(synthetic_gt)} synthetic ground truth events")
        return synthetic_gt


class ValidationFramework:
    """Comprehensive validation framework for detection accuracy."""

    def __init__(self):
        """Initialize validation framework."""
        self.validation_results = {}

    def validate_detections(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        all_orderbooks: list[OrderBook],
        all_trades: list[Trade],
        all_features: list[dict[str, float]],
        ground_truth_events: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Perform comprehensive detection validation.

        Args:
            all_detections: Detection results by detector
            all_orderbooks: All order book snapshots
            all_trades: All trade data
            all_features: All computed features
            ground_truth_events: Ground truth labels

        Returns:
            Comprehensive validation results
        """
        validation_results = {}

        # Cross-validation analysis
        validation_results["cross_validation"] = self._perform_cross_validation(
            all_detections, ground_truth_events
        )

        # Detection consistency analysis
        validation_results["consistency_analysis"] = (
            self._analyze_detection_consistency(all_detections, all_orderbooks)
        )

        # False positive analysis
        validation_results["false_positive_analysis"] = self._analyze_false_positives(
            all_detections, all_orderbooks, all_trades
        )

        # Market context validation
        validation_results["market_context_validation"] = self._validate_market_context(
            all_detections, all_orderbooks
        )

        # Feature correlation analysis
        validation_results["feature_correlation"] = self._analyze_feature_correlation(
            all_detections, all_features
        )

        return validation_results

    def _perform_cross_validation(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        ground_truth_events: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Perform cross-validation analysis across detectors.

        Args:
            all_detections: Detection results by detector
            ground_truth_events: Ground truth events

        Returns:
            Cross-validation results
        """
        if len(all_detections) < 2:
            return {"note": "Need at least 2 detectors for cross-validation"}

        detector_names = list(all_detections.keys())
        cross_validation = {}

        # Pairwise agreement analysis
        for i, det1_name in enumerate(detector_names):
            for j, det2_name in enumerate(detector_names[i + 1 :], i + 1):
                agreement = self._calculate_detector_agreement(
                    all_detections[det1_name], all_detections[det2_name]
                )
                cross_validation[f"{det1_name}_vs_{det2_name}"] = agreement

        # Consensus analysis
        consensus = self._analyze_detection_consensus(all_detections)
        cross_validation["consensus_analysis"] = consensus

        return cross_validation

    def _analyze_detection_consistency(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        all_orderbooks: list[OrderBook],
    ) -> dict[str, Any]:
        """Analyze consistency of detections across time.

        Args:
            all_detections: All detection results
            all_orderbooks: Order book snapshots

        Returns:
            Consistency analysis results
        """
        consistency_results = {}

        for detector_name, detections in all_detections.items():
            if not detections:
                consistency_results[detector_name] = {
                    "note": "No detections to analyze"
                }
                continue

            # Simple consistency metrics
            time_intervals = []
            confidence_variations = []

            sorted_detections = sorted(detections, key=lambda d: d.timestamp)
            for i in range(1, len(sorted_detections)):
                prev_det = sorted_detections[i - 1]
                curr_det = sorted_detections[i]

                # Time consistency
                time_diff = (curr_det.timestamp - prev_det.timestamp).total_seconds()
                time_intervals.append(time_diff)

                # Confidence consistency
                conf_diff = abs(curr_det.confidence_score - prev_det.confidence_score)
                confidence_variations.append(conf_diff)

            import statistics

            consistency_results[detector_name] = {
                "total_detections": len(detections),
                "avg_time_interval_seconds": (
                    statistics.mean(time_intervals) if time_intervals else 0
                ),
                "std_time_interval_seconds": (
                    statistics.stdev(time_intervals) if len(time_intervals) > 1 else 0
                ),
                "avg_confidence_variation": (
                    statistics.mean(confidence_variations)
                    if confidence_variations
                    else 0
                ),
                "consistency_score": 1.0
                - (
                    statistics.stdev(confidence_variations)
                    if len(confidence_variations) > 1
                    else 0
                ),
            }

        return consistency_results

    def _calculate_detector_agreement(
        self,
        detections1: list[DetectionEvent],
        detections2: list[DetectionEvent],
        time_tolerance_minutes: int = 5,
    ) -> dict[str, Any]:
        """Calculate agreement between two detectors.

        Args:
            detections1: First detector's detections
            detections2: Second detector's detections
            time_tolerance_minutes: Time tolerance for matching

        Returns:
            Agreement metrics
        """
        if not detections1 or not detections2:
            return {
                "agreement": 0.0,
                "note": "One or both detectors have no detections",
            }

        # Find overlapping detections
        overlaps = 0
        tolerance = timedelta(minutes=time_tolerance_minutes)

        for det1 in detections1:
            for det2 in detections2:
                if (
                    det1.symbol == det2.symbol
                    and det1.exchange == det2.exchange
                    and abs(det1.timestamp - det2.timestamp) <= tolerance
                ):
                    overlaps += 1
                    break

        # Calculate agreement metrics
        total_unique = len(
            set(
                [(d.symbol, d.exchange, d.timestamp) for d in detections1 + detections2]
            )
        )
        agreement_ratio = overlaps / max(total_unique, 1)

        return {
            "overlapping_detections": overlaps,
            "detector1_count": len(detections1),
            "detector2_count": len(detections2),
            "total_unique_detections": total_unique,
            "agreement_ratio": agreement_ratio,
            "jaccard_similarity": overlaps
            / max(len(detections1) + len(detections2) - overlaps, 1),
        }

    def _analyze_detection_consensus(
        self, all_detections: dict[str, list[DetectionEvent]]
    ) -> dict[str, Any]:
        """Analyze consensus across all detectors.

        Args:
            all_detections: All detection results

        Returns:
            Consensus analysis results
        """
        if len(all_detections) < 2:
            return {"note": "Need multiple detectors for consensus analysis"}

        # Group detections by time and symbol
        time_groups = {}
        tolerance_minutes = 5

        for detector_name, detections in all_detections.items():
            for detection in detections:
                # Find or create time group
                group_key = None
                detection_time = detection.timestamp

                for existing_key, group_info in time_groups.items():
                    group_time = group_info["representative_time"]
                    if (
                        detection.symbol == group_info["symbol"]
                        and detection.exchange == group_info["exchange"]
                        and abs((detection_time - group_time).total_seconds())
                        <= tolerance_minutes * 60
                    ):
                        group_key = existing_key
                        break

                if group_key is None:
                    # Create new group
                    group_key = f"{detection.symbol}_{detection.exchange}_{detection_time.isoformat()}"
                    time_groups[group_key] = {
                        "representative_time": detection_time,
                        "symbol": detection.symbol,
                        "exchange": detection.exchange,
                        "detectors": set(),
                        "detections": [],
                    }

                time_groups[group_key]["detectors"].add(detector_name)
                time_groups[group_key]["detections"].append(detection)

        # Analyze consensus levels
        consensus_levels = {}
        total_detectors = len(all_detections)

        for group_info in time_groups.values():
            consensus_count = len(group_info["detectors"])
            consensus_level = f"{consensus_count}/{total_detectors}"
            consensus_levels[consensus_level] = (
                consensus_levels.get(consensus_level, 0) + 1
            )

        return {
            "total_detection_groups": len(time_groups),
            "consensus_level_distribution": consensus_levels,
            "high_consensus_groups": sum(
                1
                for g in time_groups.values()
                if len(g["detectors"]) >= total_detectors * 0.8
            ),
            "unanimous_consensus_groups": sum(
                1
                for g in time_groups.values()
                if len(g["detectors"]) == total_detectors
            ),
        }

    def _analyze_false_positives(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        all_orderbooks: list[OrderBook],
        all_trades: list[Trade],
    ) -> dict[str, Any]:
        """Analyze potential false positives in detections.

        Args:
            all_detections: All detection results
            all_orderbooks: Order book snapshots
            all_trades: Trade data

        Returns:
            False positive analysis results
        """
        false_positive_analysis = {}

        for detector_name, detections in all_detections.items():
            if not detections:
                continue

            detector_analysis = {
                "total_detections": len(detections),
                "suspicious_detections": [],
                "market_anomaly_detections": [],
                "low_confidence_detections": [],
            }

            for detection in detections:
                # Check for suspicious patterns
                if self._is_suspicious_detection(detection, all_orderbooks, all_trades):
                    detector_analysis["suspicious_detections"].append(
                        {
                            "detection_id": detection.detection_id,
                            "timestamp": detection.timestamp.isoformat(),
                            "reason": "Suspicious pattern detected",
                        }
                    )

                # Check for market anomalies
                if self._is_market_anomaly_detection(detection, all_orderbooks):
                    detector_analysis["market_anomaly_detections"].append(
                        {
                            "detection_id": detection.detection_id,
                            "timestamp": detection.timestamp.isoformat(),
                            "reason": "Market anomaly period",
                        }
                    )

                # Check confidence thresholds
                if (
                    detection.confidence_score is not None
                    and detection.confidence_score < 0.3
                ):
                    detector_analysis["low_confidence_detections"].append(
                        {
                            "detection_id": detection.detection_id,
                            "confidence": detection.confidence_score,
                            "timestamp": detection.timestamp.isoformat(),
                        }
                    )

            # Calculate false positive indicators
            detector_analysis["suspicious_ratio"] = len(
                detector_analysis["suspicious_detections"]
            ) / max(len(detections), 1)
            detector_analysis["market_anomaly_ratio"] = len(
                detector_analysis["market_anomaly_detections"]
            ) / max(len(detections), 1)
            detector_analysis["low_confidence_ratio"] = len(
                detector_analysis["low_confidence_detections"]
            ) / max(len(detections), 1)

            false_positive_analysis[detector_name] = detector_analysis

        return false_positive_analysis

    def _is_suspicious_detection(
        self,
        detection: DetectionEvent,
        all_orderbooks: list[OrderBook],
        all_trades: list[Trade],
    ) -> bool:
        """Check if detection exhibits suspicious patterns.

        Args:
            detection: Detection event
            all_orderbooks: Order book snapshots
            all_trades: Trade data

        Returns:
            True if detection is suspicious
        """
        # Simple heuristics for suspicious detections

        # Extremely large size estimates (>1000x visible)
        if (
            detection.estimated_size
            and detection.visible_size
            and detection.estimated_size > detection.visible_size * 1000
        ):
            return True

        # Very low confidence with high estimated size
        if (
            detection.confidence_score is not None
            and detection.confidence_score < 0.1
            and detection.estimated_size
            and float(detection.estimated_size) > 1000000
        ):
            return True

        return False

    def _is_market_anomaly_detection(
        self, detection: DetectionEvent, all_orderbooks: list[OrderBook]
    ) -> bool:
        """Check if detection occurs during market anomaly.

        Args:
            detection: Detection event
            all_orderbooks: Order book snapshots

        Returns:
            True if detection occurs during anomaly
        """
        # Find nearby order books
        detection_time = detection.timestamp
        tolerance = timedelta(minutes=1)

        nearby_books = [
            ob
            for ob in all_orderbooks[-1000:]  # Check recent books only
            if (
                ob.symbol == detection.symbol
                and ob.exchange == detection.exchange
                and abs(ob.timestamp - detection_time) <= tolerance
            )
        ]

        if not nearby_books:
            return False

        # Check for anomalies
        for orderbook in nearby_books:
            # Extremely wide spread
            if orderbook.spread and orderbook.mid_price:
                spread_bps = (
                    float(orderbook.spread) / float(orderbook.mid_price) * 10000
                )
                if spread_bps > 1000:  # >10% spread
                    return True

            # Empty order book
            if not orderbook.bids.levels and not orderbook.asks.levels:
                return True

        return False

    def _validate_market_context(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        all_orderbooks: list[OrderBook],
    ) -> dict[str, Any]:
        """Validate detections against market context.

        Args:
            all_detections: All detection results
            all_orderbooks: Order book snapshots

        Returns:
            Market context validation results
        """
        validation_results = {}

        for detector_name, detections in all_detections.items():
            if not detections:
                continue

            market_context_analysis = {
                "detections_in_normal_market": 0,
                "detections_in_volatile_market": 0,
                "detections_in_illiquid_market": 0,
                "detections_with_context_validation": 0,
            }

            for detection in detections:
                # Find corresponding market context
                context = self._get_detection_market_context(detection, all_orderbooks)

                if context:
                    market_context_analysis["detections_with_context_validation"] += 1

                    # Classify market conditions
                    if context.get("is_volatile", False):
                        market_context_analysis["detections_in_volatile_market"] += 1
                    elif context.get("is_illiquid", False):
                        market_context_analysis["detections_in_illiquid_market"] += 1
                    else:
                        market_context_analysis["detections_in_normal_market"] += 1

            validation_results[detector_name] = market_context_analysis

        return validation_results

    def _get_detection_market_context(
        self, detection: DetectionEvent, all_orderbooks: list[OrderBook]
    ) -> dict[str, Any] | None:
        """Get market context for a detection.

        Args:
            detection: Detection event
            all_orderbooks: Order book snapshots

        Returns:
            Market context information
        """
        # Find nearest order book
        detection_time = detection.timestamp
        tolerance = timedelta(minutes=2)

        best_match = None
        min_time_diff = float("inf")

        for orderbook in all_orderbooks[-1000:]:  # Check recent books
            if (
                orderbook.symbol == detection.symbol
                and orderbook.exchange == detection.exchange
            ):

                time_diff = abs((orderbook.timestamp - detection_time).total_seconds())
                if time_diff <= tolerance.total_seconds() and time_diff < min_time_diff:
                    best_match = orderbook
                    min_time_diff = time_diff

        if not best_match:
            return None

        # Analyze market context
        context = {}

        if best_match.spread and best_match.mid_price:
            spread_bps = float(best_match.spread) / float(best_match.mid_price) * 10000
            context["spread_bps"] = spread_bps
            context["is_volatile"] = spread_bps > 100  # >1% spread

        # Calculate liquidity
        total_liquidity = sum(level.size for level in best_match.bids.levels[:5]) + sum(
            level.size for level in best_match.asks.levels[:5]
        )
        context["total_top5_liquidity"] = float(total_liquidity)
        context["is_illiquid"] = float(total_liquidity) < 100  # Arbitrary threshold

        return context

    def _analyze_feature_correlation(
        self,
        all_detections: dict[str, list[DetectionEvent]],
        all_features: list[dict[str, float]],
    ) -> dict[str, Any]:
        """Analyze correlation between features and detections.

        Args:
            all_detections: All detection results
            all_features: All computed features

        Returns:
            Feature correlation analysis
        """
        if not all_features:
            return {"note": "No features available for correlation analysis"}

        # This is a simplified analysis - in practice you'd want more sophisticated methods
        correlation_analysis = {
            "total_feature_vectors": len(all_features),
            "feature_names": list(all_features[0].keys()) if all_features else [],
            "detection_correlation_note": "Feature correlation analysis requires advanced statistical methods",
            "detectors_analyzed": list(all_detections.keys()),
        }

        return correlation_analysis
