"""Rule-based iceberg detection engine.

This module implements heuristic-based detection algorithms that identify
iceberg orders using pattern recognition and statistical analysis of order
book and trade data.
"""

import logging
import statistics
import uuid
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from ..data.models import OrderBook, OrderSide, Trade, TradeType
from .detection import (
    BaseDetector,
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    IcebergPattern,
    PatternSignal,
    ThresholdConfig,
)

logger = logging.getLogger(__name__)


class OrderLevelTracker:
    """Tracks order level behavior for iceberg detection."""

    def __init__(self, max_history_minutes: int = 60):
        """Initialize order level tracker.

        Args:
            max_history_minutes: Maximum history to maintain in minutes
        """
        self.max_history_minutes = max_history_minutes
        self.price_level_history: dict[Decimal, deque] = defaultdict(
            lambda: deque(maxlen=1000)
        )
        self.refill_events: dict[Decimal, list[datetime]] = defaultdict(list)
        self.trade_executions: dict[Decimal, list[tuple[datetime, Decimal]]] = (
            defaultdict(list)
        )

    def update_price_level(
        self, price: Decimal, size: Decimal, timestamp: datetime
    ) -> None:
        """Update price level tracking data.

        Args:
            price: Price level
            size: Current size at price level
            timestamp: Update timestamp
        """
        history = self.price_level_history[price]

        # Check for refill event (size increase after being depleted)
        if history and len(history) >= 2:
            prev_size = history[-1][1]
            if prev_size == 0 and size > 0:
                self.refill_events[price].append(timestamp)

        history.append((timestamp, size))
        self._cleanup_old_data(timestamp)

    def update_trade_execution(
        self, price: Decimal, size: Decimal, timestamp: datetime
    ) -> None:
        """Update trade execution tracking.

        Args:
            price: Trade price
            size: Trade size
            timestamp: Trade timestamp
        """
        self.trade_executions[price].append((timestamp, size))
        self._cleanup_old_data(timestamp)

    def get_refill_pattern(
        self, price: Decimal, window_minutes: int = 30
    ) -> PatternSignal:
        """Analyze refill patterns at a price level.

        Args:
            price: Price level to analyze
            window_minutes: Analysis window in minutes

        Returns:
            Pattern signal for refill behavior
        """
        cutoff_time = datetime.now(UTC) - timedelta(minutes=window_minutes)
        recent_refills = [ts for ts in self.refill_events[price] if ts >= cutoff_time]

        if len(recent_refills) < 2:
            return PatternSignal(
                pattern=IcebergPattern.REFILL_PATTERN,
                strength=0.0,
                confidence=0.0,
                supporting_data={"refill_count": len(recent_refills)},
                timestamp=datetime.now(UTC),
            )

        # Calculate refill consistency
        refill_intervals = []
        for i in range(1, len(recent_refills)):
            interval = (recent_refills[i] - recent_refills[i - 1]).total_seconds()
            refill_intervals.append(interval)

        if refill_intervals:
            interval_std = (
                statistics.stdev(refill_intervals) if len(refill_intervals) > 1 else 0
            )
            interval_mean = statistics.mean(refill_intervals)
            consistency = (
                1.0 - min(interval_std / interval_mean, 1.0)
                if interval_mean > 0
                else 0.0
            )
        else:
            consistency = 0.0

        strength = min(
            len(recent_refills) / 10.0, 1.0
        )  # Normalize by expected max refills
        confidence = consistency * strength

        return PatternSignal(
            pattern=IcebergPattern.REFILL_PATTERN,
            strength=strength,
            confidence=confidence,
            supporting_data={
                "refill_count": len(recent_refills),
                "interval_consistency": consistency,
                "avg_interval_seconds": interval_mean if refill_intervals else 0,
            },
            timestamp=datetime.now(UTC),
        )

    def get_persistence_pattern(
        self, price: Decimal, window_minutes: int = 60
    ) -> PatternSignal:
        """Analyze time persistence at a price level.

        Args:
            price: Price level to analyze
            window_minutes: Analysis window in minutes

        Returns:
            Pattern signal for time persistence
        """
        cutoff_time = datetime.now(UTC) - timedelta(minutes=window_minutes)
        history = self.price_level_history[price]

        # Find continuous presence periods
        presence_periods = []
        current_start = None

        for timestamp, size in history:
            if timestamp < cutoff_time:
                continue

            if size > 0 and current_start is None:
                current_start = timestamp
            elif size == 0 and current_start is not None:
                presence_periods.append((timestamp - current_start).total_seconds())
                current_start = None

        # Include ongoing period
        if current_start is not None:
            presence_periods.append((datetime.now(UTC) - current_start).total_seconds())

        if not presence_periods:
            return PatternSignal(
                pattern=IcebergPattern.TIME_PERSISTENCE,
                strength=0.0,
                confidence=0.0,
                supporting_data={"presence_periods": 0},
                timestamp=datetime.now(UTC),
            )

        max_persistence = max(presence_periods)
        avg_persistence = statistics.mean(presence_periods)

        # Score based on persistence duration (15+ minutes = high score)
        strength = min(max_persistence / (15 * 60), 1.0)
        confidence = min(avg_persistence / (10 * 60), 1.0)

        return PatternSignal(
            pattern=IcebergPattern.TIME_PERSISTENCE,
            strength=strength,
            confidence=confidence,
            supporting_data={
                "max_persistence_seconds": max_persistence,
                "avg_persistence_seconds": avg_persistence,
                "presence_periods": len(presence_periods),
            },
            timestamp=datetime.now(UTC),
        )

    def _cleanup_old_data(self, current_time: datetime) -> None:
        """Remove old tracking data.

        Args:
            current_time: Current timestamp for cleanup reference
        """
        cutoff_time = current_time - timedelta(minutes=self.max_history_minutes)

        # Clean price level history
        for price in list(self.price_level_history.keys()):
            history = self.price_level_history[price]
            while history and history[0][0] < cutoff_time:
                history.popleft()
            if not history:
                del self.price_level_history[price]

        # Clean refill events
        for price in list(self.refill_events.keys()):
            self.refill_events[price] = [
                ts for ts in self.refill_events[price] if ts >= cutoff_time
            ]
            if not self.refill_events[price]:
                del self.refill_events[price]

        # Clean trade executions
        for price in list(self.trade_executions.keys()):
            self.trade_executions[price] = [
                (ts, size)
                for ts, size in self.trade_executions[price]
                if ts >= cutoff_time
            ]
            if not self.trade_executions[price]:
                del self.trade_executions[price]


class RuleBasedDetector(BaseDetector):
    """Rule-based iceberg detection engine using heuristic patterns."""

    def __init__(self, thresholds: ThresholdConfig | None = None):
        """Initialize rule-based detector.

        Args:
            thresholds: Detection threshold configuration
        """
        super().__init__("RuleBasedDetector")
        self.thresholds = thresholds or ThresholdConfig()
        self.order_tracker = OrderLevelTracker()
        self.detection_history: list[DetectionEvent] = []

        # Statistics tracking
        self.total_analyses = 0
        self.patterns_detected = defaultdict(int)
        self.false_positive_count = 0

        logger.info(f"Initialized {self.name} with thresholds: {self.thresholds}")

    def detect(
        self,
        orderbook: OrderBook,
        features: dict[str, float],
        trade_history: list[Trade],
    ) -> list[DetectionEvent]:
        """Detect icebergs using rule-based heuristics.

        Args:
            orderbook: Current order book snapshot
            features: Computed features for analysis
            trade_history: Recent trade history

        Returns:
            List of detection events
        """
        self.total_analyses += 1
        detections = []

        try:
            # Update tracking data
            self._update_tracking_data(orderbook, trade_history)

            # Analyze both sides of the order book
            for side in [BookSide.BID, BookSide.ASK]:
                side_detections = self._analyze_side(
                    orderbook, side, features, trade_history
                )
                detections.extend(side_detections)

            # Update statistics
            for detection in detections:
                self.detection_count += 1
                self.last_detection_time = detection.timestamp
                for pattern in detection.patterns:
                    self.patterns_detected[pattern] += 1

            self.detection_history.extend(detections)

            # Keep only recent detection history
            cutoff_time = datetime.now(UTC) - timedelta(hours=24)
            self.detection_history = [
                d for d in self.detection_history if d.timestamp >= cutoff_time
            ]

            logger.debug(f"Rule-based detection found {len(detections)} icebergs")

        except Exception as e:
            logger.error(f"Error in rule-based detection: {e}")

        return detections

    def _analyze_side(
        self,
        orderbook: OrderBook,
        side: BookSide,
        features: dict[str, float],
        trade_history: list[Trade],
    ) -> list[DetectionEvent]:
        """Analyze one side of the order book for icebergs.

        Args:
            orderbook: Order book snapshot
            side: Side to analyze (bid/ask)
            features: Computed features
            trade_history: Recent trades

        Returns:
            List of detections for this side
        """
        detections = []
        levels = (
            orderbook.bids.levels if side == BookSide.BID else orderbook.asks.levels
        )

        # Analyze each significant price level
        for level in levels[:10]:  # Top 10 levels
            if level.size < self.thresholds.min_iceberg_size:
                continue

            detection = self._analyze_price_level(
                orderbook, level.price, level.size, side, features, trade_history
            )

            if detection:
                detections.append(detection)

        return detections

    def _analyze_price_level(
        self,
        orderbook: OrderBook,
        price: Decimal,
        size: Decimal,
        side: BookSide,
        features: dict[str, float],
        trade_history: list[Trade],
    ) -> DetectionEvent | None:
        """Analyze a specific price level for iceberg patterns.

        Args:
            orderbook: Order book snapshot
            price: Price level to analyze
            size: Current size at price level
            side: Order book side
            features: Computed features
            trade_history: Recent trades

        Returns:
            Detection event if iceberg found, None otherwise
        """
        # Collect pattern signals
        pattern_signals = self._collect_pattern_signals(
            price, size, side, features, trade_history
        )

        # Filter significant patterns
        significant_patterns = [
            signal
            for signal in pattern_signals
            if signal.confidence >= self.thresholds.pattern_confidence_threshold
        ]

        if len(significant_patterns) < self.thresholds.minimum_pattern_count:
            return None

        # Calculate overall confidence
        overall_confidence = self._calculate_overall_confidence(
            significant_patterns, features
        )

        if overall_confidence < self.thresholds.pattern_confidence_threshold:
            return None

        # Estimate iceberg size
        estimated_size = self._estimate_iceberg_size(
            price, size, pattern_signals, features
        )

        # Check market context
        if not self._validate_market_context(orderbook, price, estimated_size):
            return None

        # Create detection event
        detection = DetectionEvent(
            detection_id=str(uuid.uuid4()),
            timestamp=datetime.now(UTC),
            symbol=orderbook.symbol,
            exchange=orderbook.exchange,
            method=DetectionMethod.RULE_BASED,
            confidence=self._map_confidence_level(overall_confidence),
            confidence_score=overall_confidence,
            side=side,
            estimated_size=estimated_size,
            visible_size=size,
            price_level=price,
            patterns=[signal.pattern for signal in significant_patterns],
            pattern_scores={
                signal.pattern.value: signal.confidence
                for signal in significant_patterns
            },
            market_context=self._get_market_context(orderbook),
            supporting_features=self._get_supporting_features(
                features, pattern_signals
            ),
            model_outputs={
                "rule_based_signals": [
                    {
                        "pattern": signal.pattern.value,
                        "strength": signal.strength,
                        "confidence": signal.confidence,
                        "data": signal.supporting_data,
                    }
                    for signal in pattern_signals
                ]
            },
        )

        return detection

    def _collect_pattern_signals(
        self,
        price: Decimal,
        size: Decimal,
        side: OrderSide,
        features: dict[str, float],
        trade_history: list[Trade],
    ) -> list[PatternSignal]:
        """Collect all pattern signals for a price level.

        Args:
            price: Price level
            size: Current size
            side: Order book side
            features: Computed features
            trade_history: Recent trades

        Returns:
            List of pattern signals
        """
        signals = []

        # Refill pattern analysis
        refill_signal = self.order_tracker.get_refill_pattern(price)
        signals.append(refill_signal)

        # Time persistence analysis
        persistence_signal = self.order_tracker.get_persistence_pattern(price)
        signals.append(persistence_signal)

        # Size consistency analysis
        size_consistency_signal = self._analyze_size_consistency(
            price, size, trade_history
        )
        signals.append(size_consistency_signal)

        # Volume clustering analysis
        volume_clustering_signal = self._analyze_volume_clustering(price, features)
        signals.append(volume_clustering_signal)

        # Market impact dampening
        impact_signal = self._analyze_market_impact_dampening(
            price, side, trade_history
        )
        signals.append(impact_signal)

        return signals

    def _analyze_size_consistency(
        self, price: Decimal, current_size: Decimal, trade_history: list[Trade]
    ) -> PatternSignal:
        """Analyze size consistency patterns.

        Args:
            price: Price level
            current_size: Current size at level
            trade_history: Recent trades

        Returns:
            Pattern signal for size consistency
        """
        # Find trades at or near this price level
        relevant_trades = [
            trade
            for trade in trade_history
            if abs(trade.price - price) <= price * Decimal("0.001")  # Within 0.1%
        ]

        if len(relevant_trades) < 3:
            return PatternSignal(
                pattern=IcebergPattern.CONSISTENT_SIZE,
                strength=0.0,
                confidence=0.0,
                supporting_data={"trade_count": len(relevant_trades)},
                timestamp=datetime.now(UTC),
            )

        # Analyze trade size patterns
        trade_sizes = [float(trade.size) for trade in relevant_trades]
        size_std = statistics.stdev(trade_sizes) if len(trade_sizes) > 1 else 0
        size_mean = statistics.mean(trade_sizes)

        # Calculate consistency (lower variation = higher consistency)
        consistency = 1.0 - min(size_std / size_mean, 1.0) if size_mean > 0 else 0.0

        # Check if sizes cluster around typical iceberg sizes
        typical_iceberg_ratios = [0.1, 0.2, 0.5]  # Common iceberg visible ratios
        size_ratio = float(current_size) / size_mean if size_mean > 0 else 0

        ratio_match = min([abs(size_ratio - ratio) for ratio in typical_iceberg_ratios])
        ratio_score = max(
            0, 1.0 - ratio_match * 2
        )  # Score based on proximity to typical ratios

        strength = consistency * ratio_score
        confidence = (
            strength
            if consistency > self.thresholds.size_consistency_threshold
            else 0.0
        )

        return PatternSignal(
            pattern=IcebergPattern.CONSISTENT_SIZE,
            strength=strength,
            confidence=confidence,
            supporting_data={
                "trade_count": len(relevant_trades),
                "size_consistency": consistency,
                "size_ratio_score": ratio_score,
                "mean_trade_size": size_mean,
            },
            timestamp=datetime.now(UTC),
        )

    def _analyze_volume_clustering(
        self, price: Decimal, features: dict[str, float]
    ) -> PatternSignal:
        """Analyze volume clustering patterns from features.

        Args:
            price: Price level
            features: Computed features

        Returns:
            Pattern signal for volume clustering
        """
        # Extract volume clustering features
        clustering_prob = features.get("volume_clustering_iceberg_probability", 0.0)
        gini_asymmetry = features.get("volume_concentration_gini_asymmetry", 0.0)
        cluster_ratio = features.get("volume_profile_cluster_ratio", 0.0)

        # Combine clustering indicators
        strength = (clustering_prob + cluster_ratio) / 2.0
        confidence = (
            strength
            if clustering_prob > self.thresholds.trade_size_clustering_threshold
            else 0.0
        )

        return PatternSignal(
            pattern=IcebergPattern.VOLUME_CLUSTERING,
            strength=min(strength, 1.0),
            confidence=min(confidence, 1.0),
            supporting_data={
                "clustering_probability": clustering_prob,
                "gini_asymmetry": gini_asymmetry,
                "cluster_ratio": cluster_ratio,
            },
            timestamp=datetime.now(UTC),
        )

    def _analyze_market_impact_dampening(
        self, price: Decimal, side: BookSide, trade_history: list[Trade]
    ) -> PatternSignal:
        """Analyze market impact dampening patterns.

        Args:
            price: Price level
            side: Order book side
            trade_history: Recent trades

        Returns:
            Pattern signal for market impact dampening
        """
        # Find trades that could have caused market impact
        # Map BookSide to TradeType for comparison
        target_trade_side = TradeType.BUY if side == BookSide.BID else TradeType.SELL

        relevant_trades = [
            trade
            for trade in trade_history[-20:]  # Last 20 trades
            if trade.side == target_trade_side
            and abs(trade.price - price) <= price * Decimal("0.005")
        ]

        if len(relevant_trades) < 2:
            return PatternSignal(
                pattern=IcebergPattern.MARKET_IMPACT_DAMPENING,
                strength=0.0,
                confidence=0.0,
                supporting_data={"relevant_trades": len(relevant_trades)},
                timestamp=datetime.now(UTC),
            )

        # Calculate price impact over time
        price_impacts = []
        for i in range(1, len(relevant_trades)):
            prev_trade = relevant_trades[i - 1]
            curr_trade = relevant_trades[i]

            impact = abs(float(curr_trade.price - prev_trade.price)) / float(
                prev_trade.price
            )
            price_impacts.append(impact)

        if not price_impacts:
            return PatternSignal(
                pattern=IcebergPattern.MARKET_IMPACT_DAMPENING,
                strength=0.0,
                confidence=0.0,
                supporting_data={"price_impacts": 0},
                timestamp=datetime.now(UTC),
            )

        # Look for dampening pattern (decreasing impact over time)
        avg_impact = statistics.mean(price_impacts)
        impact_trend = 0.0

        if len(price_impacts) >= 3:
            # Simple trend calculation
            first_half = price_impacts[: len(price_impacts) // 2]
            second_half = price_impacts[len(price_impacts) // 2 :]

            first_avg = statistics.mean(first_half)
            second_avg = statistics.mean(second_half)

            if first_avg > 0:
                impact_trend = (first_avg - second_avg) / first_avg

        strength = max(0, impact_trend)  # Positive trend = dampening
        confidence = strength if avg_impact < 0.001 else 0.0  # Low impact + dampening

        return PatternSignal(
            pattern=IcebergPattern.MARKET_IMPACT_DAMPENING,
            strength=min(strength, 1.0),
            confidence=min(confidence, 1.0),
            supporting_data={
                "relevant_trades": len(relevant_trades),
                "avg_impact": avg_impact,
                "impact_trend": impact_trend,
            },
            timestamp=datetime.now(UTC),
        )

    def _calculate_overall_confidence(
        self, signals: list[PatternSignal], features: dict[str, float]
    ) -> float:
        """Calculate overall detection confidence from pattern signals.

        Args:
            signals: List of pattern signals
            features: Computed features

        Returns:
            Overall confidence score
        """
        if not signals:
            return 0.0

        # Weight different patterns
        pattern_weights = {
            IcebergPattern.REFILL_PATTERN: 0.3,
            IcebergPattern.TIME_PERSISTENCE: 0.25,
            IcebergPattern.CONSISTENT_SIZE: 0.2,
            IcebergPattern.VOLUME_CLUSTERING: 0.15,
            IcebergPattern.MARKET_IMPACT_DAMPENING: 0.1,
        }

        weighted_score = 0.0
        total_weight = 0.0

        for signal in signals:
            weight = pattern_weights.get(signal.pattern, 0.1)
            weighted_score += signal.confidence * weight
            total_weight += weight

        base_confidence = weighted_score / total_weight if total_weight > 0 else 0.0

        # Boost confidence with supporting features
        feature_boost = 0.0
        if "persistence_iceberg_candidates" in features:
            feature_boost += features["persistence_iceberg_candidates"] * 0.1
        if "trade_size_60s_iceberg_probability" in features:
            feature_boost += features["trade_size_60s_iceberg_probability"] * 0.1

        final_confidence = min(base_confidence + feature_boost, 1.0)
        return final_confidence

    def _estimate_iceberg_size(
        self,
        price: Decimal,
        visible_size: Decimal,
        signals: list[PatternSignal],
        features: dict[str, float],
    ) -> Decimal:
        """Estimate total iceberg size based on patterns and features.

        Args:
            price: Price level
            visible_size: Current visible size
            signals: Pattern signals
            features: Computed features

        Returns:
            Estimated total iceberg size
        """
        # Base estimate using typical iceberg ratios
        typical_visible_ratios = [0.1, 0.2, 0.3, 0.5]

        # Find the most likely ratio based on signals
        refill_signals = [
            s for s in signals if s.pattern == IcebergPattern.REFILL_PATTERN
        ]
        if refill_signals and refill_signals[0].confidence > 0.5:
            # High refill confidence suggests lower visible ratio
            estimated_ratio = 0.15
        else:
            # Default to conservative estimate
            estimated_ratio = 0.3

        # Adjust based on features
        if "volume_clustering_iceberg_probability" in features:
            prob = features["volume_clustering_iceberg_probability"]
            if prob > 0.7:
                estimated_ratio *= 0.8  # Higher confidence = lower visible ratio

        estimated_total = visible_size / Decimal(str(estimated_ratio))

        # Apply reasonable bounds
        min_estimate = visible_size * Decimal("2")  # At least 2x visible
        max_estimate = visible_size * Decimal("20")  # At most 20x visible

        return max(min_estimate, min(estimated_total, max_estimate))

    def _validate_market_context(
        self, orderbook: OrderBook, price: Decimal, estimated_size: Decimal
    ) -> bool:
        """Validate market context for detection validity.

        Args:
            orderbook: Order book snapshot
            price: Price level
            estimated_size: Estimated iceberg size

        Returns:
            True if market context is valid
        """
        # Check minimum market depth
        total_depth = sum(level.size for level in orderbook.bids.levels[:10]) + sum(
            level.size for level in orderbook.asks.levels[:10]
        )

        if total_depth < self.thresholds.min_market_depth:
            return False

        # Check spread
        if orderbook.spread and orderbook.mid_price:
            spread_bps = int((orderbook.spread / orderbook.mid_price) * 10000)
            if spread_bps > self.thresholds.max_spread_bps:
                return False

        # Check size relative to market
        if estimated_size > total_depth * Decimal(
            "0.5"
        ):  # Too large relative to market
            return False

        return True

    def _get_market_context(self, orderbook: OrderBook) -> dict[str, Any]:
        """Get market context information.

        Args:
            orderbook: Order book snapshot

        Returns:
            Market context dictionary
        """
        return {
            "bid_price": str(orderbook.bid_price) if orderbook.bid_price else None,
            "ask_price": str(orderbook.ask_price) if orderbook.ask_price else None,
            "spread": str(orderbook.spread) if orderbook.spread else None,
            "mid_price": str(orderbook.mid_price) if orderbook.mid_price else None,
            "total_bid_volume": str(
                sum(level.size for level in orderbook.bids.levels[:10])
            ),
            "total_ask_volume": str(
                sum(level.size for level in orderbook.asks.levels[:10])
            ),
            "depth_levels": len(orderbook.bids.levels) + len(orderbook.asks.levels),
        }

    def _get_supporting_features(
        self, features: dict[str, float], signals: list[PatternSignal]
    ) -> dict[str, float]:
        """Get key supporting features for detection.

        Args:
            features: All computed features
            signals: Pattern signals

        Returns:
            Key supporting features
        """
        supporting = {}

        # Key iceberg-related features
        key_features = [
            "volume_clustering_iceberg_probability",
            "trade_size_60s_iceberg_probability",
            "persistence_iceberg_candidates",
            "imbalance_volume_momentum",
            "volume_concentration_gini_asymmetry",
        ]

        for key in key_features:
            if key in features:
                supporting[key] = features[key]

        # Add signal strengths
        for signal in signals:
            supporting[f"{signal.pattern.value}_strength"] = signal.strength
            supporting[f"{signal.pattern.value}_confidence"] = signal.confidence

        return supporting

    def _map_confidence_level(self, confidence_score: float) -> DetectionConfidence:
        """Map numerical confidence to confidence level.

        Args:
            confidence_score: Numerical confidence (0-1)

        Returns:
            Detection confidence level
        """
        if confidence_score >= 0.9:
            return DetectionConfidence.VERY_HIGH
        elif confidence_score >= 0.75:
            return DetectionConfidence.HIGH
        elif confidence_score >= 0.5:
            return DetectionConfidence.MEDIUM
        else:
            return DetectionConfidence.LOW

    def _update_tracking_data(
        self, orderbook: OrderBook, trade_history: list[Trade]
    ) -> None:
        """Update internal tracking data structures.

        Args:
            orderbook: Current order book
            trade_history: Recent trades
        """
        # Update price level tracking
        all_levels = orderbook.bids.levels + orderbook.asks.levels
        for level in all_levels:
            self.order_tracker.update_price_level(
                level.price, level.size, orderbook.timestamp
            )

        # Update trade tracking
        for trade in trade_history[-10:]:  # Last 10 trades
            self.order_tracker.update_trade_execution(
                trade.price, trade.size, trade.timestamp
            )

    def get_detection_statistics(self) -> dict[str, Any]:
        """Get statistics about detection performance.

        Returns:
            Detection statistics dictionary
        """
        return {
            "detector_name": self.name,
            "total_analyses": self.total_analyses,
            "total_detections": self.detection_count,
            "detection_rate": self.detection_count / max(self.total_analyses, 1),
            "last_detection": (
                self.last_detection_time.isoformat()
                if self.last_detection_time
                else None
            ),
            "patterns_detected": dict(self.patterns_detected),
            "recent_detections": len(
                [
                    d
                    for d in self.detection_history
                    if d.timestamp >= datetime.now(UTC) - timedelta(hours=1)
                ]
            ),
            "false_positive_estimate": self.false_positive_count,
            "thresholds": {
                "min_iceberg_size": str(self.thresholds.min_iceberg_size),
                "size_consistency_threshold": self.thresholds.size_consistency_threshold,
                "pattern_confidence_threshold": self.thresholds.pattern_confidence_threshold,
            },
        }
