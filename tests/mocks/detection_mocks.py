"""Mock implementations of detection system components for testing.

This module provides mock implementations of detectors, feature pipelines,
and data sources to support isolated testing of system components.
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from iceberg_detector.data.ingestion import DataIngestionInterface
from iceberg_detector.data.models import OrderBook, Trade
from iceberg_detector.models.detection import (
    BaseDetector,
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    IcebergPattern,
)


class MockDetector(BaseDetector):
    """Mock detector implementation for testing."""

    def __init__(
        self,
        name: str = "MockDetector",
        detection_rate: float = 0.1,
        confidence_range: tuple = (0.5, 0.9),
    ):
        """Initialize mock detector.

        Args:
            name: Detector name
            detection_rate: Probability of generating detection (0-1)
            confidence_range: Range for confidence scores
        """
        super().__init__(name)
        self.detection_rate = detection_rate
        self.confidence_range = confidence_range
        self.call_count = 0
        self.last_features = None
        self.last_orderbook = None
        self.last_trades = None

    def detect(
        self,
        orderbook: OrderBook,
        features: dict[str, float],
        trade_history: list[Trade],
    ) -> list[DetectionEvent]:
        """Mock detection implementation.

        Args:
            orderbook: Order book data
            features: Computed features
            trade_history: Recent trades

        Returns:
            Mock detection events
        """
        self.call_count += 1
        self.last_features = features
        self.last_orderbook = orderbook
        self.last_trades = trade_history

        detections = []

        # Generate detection based on detection rate
        import random

        if random.random() < self.detection_rate:
            # Create mock detection
            confidence_score = random.uniform(*self.confidence_range)

            detection = DetectionEvent(
                detection_id=f"mock_detection_{self.call_count}",
                timestamp=orderbook.timestamp,
                symbol=orderbook.symbol,
                exchange=orderbook.exchange,
                method=DetectionMethod.RULE_BASED,
                confidence=self._score_to_confidence(confidence_score),
                confidence_score=confidence_score,
                side=random.choice([BookSide.BID, BookSide.ASK]),
                estimated_size=Decimal(str(random.uniform(10000, 100000))),
                visible_size=Decimal(str(random.uniform(1000, 10000))),
                price_level=orderbook.bid_price
                or orderbook.ask_price
                or Decimal("50000"),
                patterns=[
                    random.choice(
                        [
                            IcebergPattern.REFILL_PATTERN,
                            IcebergPattern.TIME_PERSISTENCE,
                            IcebergPattern.VOLUME_CLUSTERING,
                        ]
                    )
                ],
                pattern_scores={"refill_pattern": random.uniform(0.5, 0.9)},
                market_context={
                    "bid_price": (
                        str(orderbook.bid_price) if orderbook.bid_price else None
                    ),
                    "ask_price": (
                        str(orderbook.ask_price) if orderbook.ask_price else None
                    ),
                },
                supporting_features=dict(
                    list(features.items())[:5]
                ),  # First 5 features
                model_outputs={"mock_score": confidence_score, "threshold": 0.7},
            )

            detections.append(detection)
            self.detection_count += 1
            self.last_detection_time = detection.timestamp

        return detections

    def _score_to_confidence(self, score: float) -> DetectionConfidence:
        """Convert score to confidence level."""
        if score >= 0.9:
            return DetectionConfidence.VERY_HIGH
        elif score >= 0.75:
            return DetectionConfidence.HIGH
        elif score >= 0.5:
            return DetectionConfidence.MEDIUM
        else:
            return DetectionConfidence.LOW

    def get_detection_statistics(self) -> dict[str, Any]:
        """Get mock detection statistics.

        Returns:
            Mock statistics dictionary
        """
        return {
            "detector_name": self.name,
            "total_calls": self.call_count,
            "total_detections": self.detection_count,
            "detection_rate": self.detection_count / max(self.call_count, 1),
            "last_detection_time": (
                self.last_detection_time.isoformat()
                if self.last_detection_time
                else None
            ),
            "configured_detection_rate": self.detection_rate,
            "confidence_range": self.confidence_range,
        }

    def reset_state(self) -> None:
        """Reset mock detector state."""
        self.call_count = 0
        self.detection_count = 0
        self.last_detection_time = None
        self.last_features = None
        self.last_orderbook = None
        self.last_trades = None


class MockFeaturePipeline:
    """Mock feature pipeline implementation for testing."""

    def __init__(
        self,
        default_features: dict[str, float] | None = None,
        computation_delay: float = 0.001,
    ):
        """Initialize mock feature pipeline.

        Args:
            default_features: Default feature values to return
            computation_delay: Simulated computation delay in seconds
        """
        if default_features is None:
            default_features = {
                "volume_clustering_iceberg_probability": 0.3,
                "trade_size_60s_iceberg_probability": 0.25,
                "persistence_iceberg_candidates": 1.0,
                "imbalance_volume_momentum": 0.1,
                "volume_concentration_gini_asymmetry": 0.2,
            }

        self.default_features = default_features
        self.computation_delay = computation_delay
        self.computation_count = 0
        self.feature_history = []

    def compute_features(
        self, orderbook: OrderBook, trades: list[Trade]
    ) -> dict[str, float]:
        """Mock feature computation.

        Args:
            orderbook: Order book data
            trades: Trade history

        Returns:
            Mock feature dictionary
        """
        import random
        import time

        # Simulate computation delay
        if self.computation_delay > 0:
            time.sleep(self.computation_delay)

        self.computation_count += 1

        # Add some randomness to default features
        features = {}
        for name, base_value in self.default_features.items():
            noise = random.uniform(-0.1, 0.1)
            value = base_value + noise

            # Clamp probability values
            if "probability" in name:
                value = max(0.0, min(1.0, value))

            features[name] = value

        # Add some context-specific features
        if orderbook.spread and orderbook.mid_price:
            spread_bps = float(orderbook.spread) / float(orderbook.mid_price) * 10000
            features["spread_bps"] = spread_bps

        if trades:
            features["recent_trade_count"] = len(trades)
            features["avg_trade_size"] = float(sum(t.size for t in trades)) / len(
                trades
            )

        self.feature_history.append(features)
        return features

    def get_feature_names(self) -> list[str]:
        """Get list of feature names."""
        return list(self.default_features.keys()) + [
            "spread_bps",
            "recent_trade_count",
            "avg_trade_size",
        ]

    def reset_state(self) -> None:
        """Reset pipeline state."""
        self.computation_count = 0
        self.feature_history = []


class MockDataSource(DataIngestionInterface):
    """Mock data source implementation for testing."""

    def __init__(
        self,
        orderbooks: list[OrderBook] | None = None,
        trades: list[Trade] | None = None,
    ):
        """Initialize mock data source.

        Args:
            orderbooks: Pre-generated order book data
            trades: Pre-generated trade data
        """
        from ..mocks.data_generators import MockOrderBookGenerator, MockTradeGenerator

        self.orderbook_generator = MockOrderBookGenerator()
        self.trade_generator = MockTradeGenerator()

        self.orderbooks = orderbooks or []
        self.trades = trades or []

        self.fetch_count = 0
        self.last_query_params = None

    def get_historical_orderbooks(
        self,
        symbol: str,
        exchange: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 1000,
    ) -> list[OrderBook]:
        """Mock historical order book fetch.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Start time
            end_time: End time
            limit: Maximum number of records

        Returns:
            Mock order book data
        """
        self.fetch_count += 1
        self.last_query_params = {
            "symbol": symbol,
            "exchange": exchange,
            "start_time": start_time,
            "end_time": end_time,
            "limit": limit,
            "type": "orderbooks",
        }

        # If we have pre-generated data, filter and return it
        if self.orderbooks:
            filtered_books = [
                ob
                for ob in self.orderbooks
                if (
                    ob.symbol == symbol
                    and ob.exchange == exchange
                    and start_time <= ob.timestamp <= end_time
                )
            ]
            return filtered_books[:limit]

        # Generate mock data
        duration_seconds = int((end_time - start_time).total_seconds())
        count = min(limit, max(1, duration_seconds // 10))  # One per 10 seconds

        return self.orderbook_generator.generate_orderbook_sequence(
            symbol, exchange, start_time, count, 10
        )

    def get_historical_trades(
        self,
        symbol: str,
        exchange: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 1000,
    ) -> list[Trade]:
        """Mock historical trade fetch.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Start time
            end_time: End time
            limit: Maximum number of records

        Returns:
            Mock trade data
        """
        self.fetch_count += 1
        self.last_query_params = {
            "symbol": symbol,
            "exchange": exchange,
            "start_time": start_time,
            "end_time": end_time,
            "limit": limit,
            "type": "trades",
        }

        # If we have pre-generated data, filter and return it
        if self.trades:
            filtered_trades = [
                t
                for t in self.trades
                if (
                    t.symbol == symbol
                    and t.exchange == exchange
                    and start_time <= t.timestamp <= end_time
                )
            ]
            return filtered_trades[:limit]

        # Generate mock data
        duration_seconds = int((end_time - start_time).total_seconds())
        count = min(limit, max(1, duration_seconds // 5))  # One per 5 seconds

        return self.trade_generator.generate_trade_sequence(
            symbol, exchange, start_time, count, 5
        )

    def get_latest_orderbook(self, symbol: str, exchange: str) -> OrderBook | None:
        """Mock latest order book fetch.

        Args:
            symbol: Trading symbol
            exchange: Exchange name

        Returns:
            Latest order book or None
        """
        self.fetch_count += 1
        self.last_query_params = {
            "symbol": symbol,
            "exchange": exchange,
            "type": "latest_orderbook",
        }

        if self.orderbooks:
            # Return most recent matching order book
            matching_books = [
                ob
                for ob in self.orderbooks
                if ob.symbol == symbol and ob.exchange == exchange
            ]
            return (
                max(matching_books, key=lambda ob: ob.timestamp)
                if matching_books
                else None
            )

        # Generate fresh order book
        return self.orderbook_generator.generate_orderbook(symbol, exchange)

    def get_recent_trades(
        self, symbol: str, exchange: str, minutes: int = 5
    ) -> list[Trade]:
        """Mock recent trades fetch.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            minutes: Number of minutes back to fetch

        Returns:
            Recent trade data
        """
        end_time = datetime.now(UTC)
        start_time = end_time - timedelta(minutes=minutes)

        return self.get_historical_trades(symbol, exchange, start_time, end_time)

    def is_connected(self) -> bool:
        """Mock connection status."""
        return True

    def get_connection_info(self) -> dict[str, Any]:
        """Mock connection information."""
        return {
            "connected": True,
            "fetch_count": self.fetch_count,
            "last_query": self.last_query_params,
            "data_source": "mock",
        }

    def reset_state(self) -> None:
        """Reset data source state."""
        self.fetch_count = 0
        self.last_query_params = None


class MockConfig:
    """Mock configuration manager for testing."""

    def __init__(self, config_data: dict[str, Any] | None = None):
        """Initialize mock config manager.

        Args:
            config_data: Configuration data to return
        """
        if config_data is None:
            config_data = {
                "detection": {
                    "enable_rule_based": True,
                    "enable_ml_models": False,
                    "min_confidence_threshold": 0.7,
                },
                "features": {
                    "computation_window_seconds": 300,
                    "trade_history_seconds": 900,
                    "cache_enabled": True,
                },
                "backtesting": {
                    "replay_batch_size": 1000,
                    "parallel_processing": False,
                },
                "data_sources": {
                    "tardis": {
                        "api_key": "mock_api_key",
                        "base_url": "https://api.tardis.dev",
                    }
                },
            }

        self.config_data = config_data

    def get(self, key: str, default=None) -> Any:
        """Get configuration value.

        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found

        Returns:
            Configuration value
        """
        keys = key.split(".")
        value = self.config_data

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def set(self, key: str, value: Any) -> None:
        """Set configuration value.

        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split(".")
        config = self.config_data

        # Navigate to parent
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        # Set final value
        config[keys[-1]] = value

    def load_from_file(self, file_path: str) -> None:
        """Mock load from file."""
        # In real implementation, would load from file
        pass

    def save_to_file(self, file_path: str) -> None:
        """Mock save to file."""
        # In real implementation, would save to file
        pass


# Alias for consistency
MockConfigManager = MockConfig
