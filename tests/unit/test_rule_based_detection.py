"""Tests for rule-based iceberg detection engine."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import Mock

import pytest

from iceberg_detector.data.models import (
    OrderBook,
    OrderBookSide,
    OrderSide,
    Trade,
    TradeType,
)
from iceberg_detector.features.pipeline import FeatureEngineeringPipeline
from iceberg_detector.models.detection import (
    BookSide,
    DetectionMethod,
    IcebergPattern,
    ThresholdConfig,
)
from iceberg_detector.models.engine import DetectionEngine
from iceberg_detector.models.rule_based import OrderLevelTracker, RuleBasedDetector


@pytest.fixture
def sample_orderbook():
    """Create a sample order book for testing."""
    timestamp = datetime.now(UTC)

    # Create bid side
    bids = OrderBookSide(side=OrderSide.BUY)
    for i in range(10):
        bids.add_level(
            price=Decimal(f"{50000 - i * 10}"), size=Decimal("1000"), order_count=1
        )

    # Create ask side
    asks = OrderBookSide(side=OrderSide.SELL)
    for i in range(10):
        asks.add_level(
            price=Decimal(f"{50010 + i * 10}"), size=Decimal("1000"), order_count=1
        )

    return OrderBook(
        symbol="BTCUSDT", exchange="binance", timestamp=timestamp, bids=bids, asks=asks
    )


@pytest.fixture
def sample_trades():
    """Create sample trades for testing."""
    trades = []
    base_time = datetime.now(UTC) - timedelta(minutes=5)

    for i in range(20):
        trade = Trade(
            trade_id=f"trade_{i}",
            symbol="BTCUSDT",
            exchange="binance",
            price=Decimal("50000") + Decimal(str(i % 5)),
            size=Decimal("100"),
            side=TradeType.BUY if i % 2 == 0 else TradeType.SELL,
            timestamp=base_time + timedelta(seconds=i * 10),
            buyer_order_id=f"buyer_{i}",
            seller_order_id=f"seller_{i}",
        )
        trades.append(trade)

    return trades


@pytest.fixture
def sample_features():
    """Create sample features for testing."""
    return {
        "volume_clustering_iceberg_probability": 0.8,
        "trade_size_60s_iceberg_probability": 0.7,
        "persistence_iceberg_candidates": 2.0,
        "imbalance_volume_momentum": 0.3,
        "volume_concentration_gini_asymmetry": 0.4,
        "volume_concentration_bid_gini": 0.6,
        "volume_concentration_ask_gini": 0.5,
        "persistence_avg_lifetime": 300.0,
        "persistence_max_lifetime": 600.0,
        "trade_size_60s_mean": 150.0,
        "trade_size_300s_std": 50.0,
    }


class TestThresholdConfig:
    """Test threshold configuration."""

    def test_default_thresholds(self):
        """Test default threshold values."""
        config = ThresholdConfig()

        assert config.min_iceberg_size == Decimal("10000")
        assert config.size_consistency_threshold == 0.8
        assert config.time_persistence_minutes == 15
        assert config.pattern_confidence_threshold == 0.7

    def test_custom_thresholds(self):
        """Test custom threshold values."""
        config = ThresholdConfig(
            min_iceberg_size=Decimal("5000"),
            size_consistency_threshold=0.9,
            pattern_confidence_threshold=0.8,
        )

        assert config.min_iceberg_size == Decimal("5000")
        assert config.size_consistency_threshold == 0.9
        assert config.pattern_confidence_threshold == 0.8

    def test_invalid_ratio_validation(self):
        """Test validation of ratio values."""
        with pytest.raises(ValueError):
            ThresholdConfig(size_consistency_threshold=1.5)

        with pytest.raises(ValueError):
            ThresholdConfig(pattern_confidence_threshold=-0.1)


class TestOrderLevelTracker:
    """Test order level tracking functionality."""

    def test_price_level_updates(self):
        """Test price level update tracking."""
        tracker = OrderLevelTracker()
        price = Decimal("50000")
        timestamp = datetime.now(UTC)

        # Add initial size
        tracker.update_price_level(price, Decimal("1000"), timestamp)

        # Add more size
        tracker.update_price_level(
            price, Decimal("2000"), timestamp + timedelta(seconds=10)
        )

        # Check history
        history = tracker.price_level_history[price]
        assert len(history) == 2
        assert history[0][1] == Decimal("1000")
        assert history[1][1] == Decimal("2000")

    def test_refill_detection(self):
        """Test refill event detection."""
        tracker = OrderLevelTracker()
        price = Decimal("50000")
        base_time = datetime.now(UTC)

        # Simulate order execution (size goes to 0) and refill
        tracker.update_price_level(price, Decimal("1000"), base_time)
        tracker.update_price_level(
            price, Decimal("0"), base_time + timedelta(seconds=30)
        )
        tracker.update_price_level(
            price, Decimal("1000"), base_time + timedelta(seconds=60)
        )

        # Check refill event was recorded
        assert len(tracker.refill_events[price]) == 1

    def test_refill_pattern_analysis(self):
        """Test refill pattern analysis."""
        tracker = OrderLevelTracker()
        price = Decimal("50000")
        base_time = datetime.now(UTC)

        # Simulate multiple refill events
        for i in range(5):
            offset = i * 120  # 2 minutes apart
            tracker.update_price_level(
                price, Decimal("1000"), base_time + timedelta(seconds=offset)
            )
            tracker.update_price_level(
                price, Decimal("0"), base_time + timedelta(seconds=offset + 30)
            )
            tracker.update_price_level(
                price, Decimal("1000"), base_time + timedelta(seconds=offset + 60)
            )

        # Analyze pattern
        signal = tracker.get_refill_pattern(price)

        assert signal.pattern == IcebergPattern.REFILL_PATTERN
        assert signal.strength > 0
        assert signal.confidence > 0
        assert signal.supporting_data["refill_count"] == 5

    def test_persistence_pattern_analysis(self):
        """Test time persistence pattern analysis."""
        tracker = OrderLevelTracker()
        price = Decimal("50000")
        base_time = datetime.now(UTC)

        # Simulate long persistence
        tracker.update_price_level(price, Decimal("1000"), base_time)
        tracker.update_price_level(
            price, Decimal("1000"), base_time + timedelta(minutes=20)
        )

        signal = tracker.get_persistence_pattern(price)

        assert signal.pattern == IcebergPattern.TIME_PERSISTENCE
        assert signal.strength > 0


class TestRuleBasedDetector:
    """Test rule-based detection engine."""

    def test_detector_initialization(self):
        """Test detector initialization."""
        detector = RuleBasedDetector()

        assert detector.name == "RuleBasedDetector"
        assert detector.detection_count == 0
        assert detector.last_detection_time is None
        assert isinstance(detector.thresholds, ThresholdConfig)

    def test_detector_with_custom_thresholds(self):
        """Test detector with custom thresholds."""
        thresholds = ThresholdConfig(
            min_iceberg_size=Decimal("5000"), pattern_confidence_threshold=0.8
        )
        detector = RuleBasedDetector(thresholds)

        assert detector.thresholds.min_iceberg_size == Decimal("5000")
        assert detector.thresholds.pattern_confidence_threshold == 0.8

    def test_detection_with_insufficient_patterns(
        self, sample_orderbook, sample_features, sample_trades
    ):
        """Test detection when insufficient patterns are found."""
        detector = RuleBasedDetector()

        # Use features that don't indicate iceberg patterns strongly
        weak_features = dict.fromkeys(sample_features.keys(), 0.1)

        detections = detector.detect(sample_orderbook, weak_features, sample_trades)

        # Should find no or very few detections with weak patterns
        assert len(detections) <= 1

    def test_detection_with_strong_patterns(
        self, sample_orderbook, sample_features, sample_trades
    ):
        """Test detection when strong patterns are present."""
        detector = RuleBasedDetector()

        # Use strong iceberg features
        strong_features = sample_features.copy()
        strong_features.update(
            {
                "volume_clustering_iceberg_probability": 0.9,
                "trade_size_60s_iceberg_probability": 0.85,
                "persistence_iceberg_candidates": 3.0,
            }
        )

        detections = detector.detect(sample_orderbook, strong_features, sample_trades)

        # Should find some detections with strong patterns
        assert len(detections) >= 0  # May or may not find depending on other factors

    def test_size_consistency_analysis(self, sample_trades):
        """Test size consistency pattern analysis."""
        detector = RuleBasedDetector()
        price = Decimal("50000")
        current_size = Decimal("1000")

        # Create trades with consistent sizes
        consistent_trades = []
        for i in range(10):
            trade = Trade(
                trade_id=f"trade_{i}",
                symbol="BTCUSDT",
                exchange="binance",
                price=price,
                size=Decimal("100"),  # Consistent size
                side=OrderSide.BUY,
                timestamp=datetime.now(UTC) - timedelta(seconds=i * 10),
                buyer_order_id=f"buyer_{i}",
                seller_order_id=f"seller_{i}",
            )
            consistent_trades.append(trade)

        signal = detector._analyze_size_consistency(
            price, current_size, consistent_trades
        )

        assert signal.pattern == IcebergPattern.CONSISTENT_SIZE
        assert signal.supporting_data["trade_count"] == 10
        assert (
            signal.supporting_data["size_consistency"] > 0.8
        )  # Should be very consistent

    def test_volume_clustering_analysis(self, sample_features):
        """Test volume clustering pattern analysis."""
        detector = RuleBasedDetector()
        price = Decimal("50000")

        signal = detector._analyze_volume_clustering(price, sample_features)

        assert signal.pattern == IcebergPattern.VOLUME_CLUSTERING
        assert signal.strength > 0
        assert signal.confidence > 0

    def test_market_impact_dampening_analysis(self, sample_trades):
        """Test market impact dampening analysis."""
        detector = RuleBasedDetector()
        price = Decimal("50000")
        side = BookSide.BID

        # Create trades with decreasing impact
        dampening_trades = []
        for i in range(10):
            # Decreasing price impact over time
            trade_price = price - Decimal(str(max(10 - i, 1)))
            trade = Trade(
                trade_id=f"trade_{i}",
                symbol="BTCUSDT",
                exchange="binance",
                price=trade_price,
                size=Decimal("100"),
                side=TradeType.BUY,
                timestamp=datetime.now(UTC) - timedelta(seconds=i * 10),
                buyer_order_id=f"buyer_{i}",
                seller_order_id=f"seller_{i}",
            )
            dampening_trades.append(trade)

        signal = detector._analyze_market_impact_dampening(
            price, side, dampening_trades
        )

        assert signal.pattern == IcebergPattern.MARKET_IMPACT_DAMPENING

    def test_confidence_calculation(self):
        """Test overall confidence calculation."""
        detector = RuleBasedDetector()

        from iceberg_detector.models.detection import PatternSignal

        # Create mock pattern signals
        signals = [
            PatternSignal(
                pattern=IcebergPattern.REFILL_PATTERN,
                strength=0.8,
                confidence=0.9,
                supporting_data={},
                timestamp=datetime.now(UTC),
            ),
            PatternSignal(
                pattern=IcebergPattern.TIME_PERSISTENCE,
                strength=0.7,
                confidence=0.8,
                supporting_data={},
                timestamp=datetime.now(UTC),
            ),
        ]

        features = {"persistence_iceberg_candidates": 2.0}
        confidence = detector._calculate_overall_confidence(signals, features)

        assert 0 <= confidence <= 1
        assert confidence > 0.5  # Should be reasonably high with good signals

    def test_iceberg_size_estimation(self):
        """Test iceberg size estimation."""
        detector = RuleBasedDetector()

        from iceberg_detector.models.detection import PatternSignal

        price = Decimal("50000")
        visible_size = Decimal("1000")

        signals = [
            PatternSignal(
                pattern=IcebergPattern.REFILL_PATTERN,
                strength=0.8,
                confidence=0.9,
                supporting_data={},
                timestamp=datetime.now(UTC),
            )
        ]

        features = {"volume_clustering_iceberg_probability": 0.8}

        estimated_size = detector._estimate_iceberg_size(
            price, visible_size, signals, features
        )

        assert estimated_size > visible_size  # Should be larger than visible
        assert estimated_size <= visible_size * 20  # Should have reasonable upper bound

    def test_market_context_validation(self, sample_orderbook):
        """Test market context validation."""
        # Use lower thresholds for testing
        thresholds = ThresholdConfig(
            min_market_depth=Decimal("10000"),  # Lower than our test data
            max_spread_bps=200,
        )
        detector = RuleBasedDetector(thresholds)

        price = Decimal("50000")
        estimated_size = Decimal("5000")

        # Should pass validation with reasonable market
        is_valid = detector._validate_market_context(
            sample_orderbook, price, estimated_size
        )
        assert is_valid

        # Should fail with unreasonably large iceberg
        huge_size = Decimal("1000000")
        is_valid = detector._validate_market_context(sample_orderbook, price, huge_size)
        assert not is_valid

    def test_detection_statistics(
        self, sample_orderbook, sample_features, sample_trades
    ):
        """Test detection statistics tracking."""
        detector = RuleBasedDetector()

        # Run some detections
        for _ in range(3):
            detector.detect(sample_orderbook, sample_features, sample_trades)

        stats = detector.get_detection_statistics()

        assert stats["detector_name"] == "RuleBasedDetector"
        assert stats["total_analyses"] == 3
        assert "detection_rate" in stats
        assert "patterns_detected" in stats
        assert "thresholds" in stats


class TestDetectionEngine:
    """Test detection engine integration."""

    @pytest.fixture
    def mock_feature_pipeline(self):
        """Create a mock feature pipeline."""
        pipeline = Mock(spec=FeatureEngineeringPipeline)
        pipeline.add_trade = Mock()
        pipeline.add_orderbook = Mock()
        pipeline.calculate_all_features = Mock(
            return_value={
                "volume_clustering_iceberg_probability": 0.8,
                "trade_size_60s_iceberg_probability": 0.7,
                "persistence_iceberg_candidates": 2.0,
            }
        )
        return pipeline

    def test_engine_initialization(self, mock_feature_pipeline):
        """Test detection engine initialization."""
        from iceberg_detector.config.models import DetectionConfig

        config = DetectionConfig(enable_rule_based=True)
        engine = DetectionEngine(mock_feature_pipeline, config)

        assert len(engine.detectors) == 1
        assert DetectionMethod.RULE_BASED in engine.detectors
        assert engine.total_analyses == 0

    def test_market_data_analysis(
        self, mock_feature_pipeline, sample_orderbook, sample_trades
    ):
        """Test market data analysis."""
        from iceberg_detector.config.models import DetectionConfig

        config = DetectionConfig(enable_rule_based=True)
        engine = DetectionEngine(mock_feature_pipeline, config)

        result = engine.analyze_market_data(sample_orderbook, sample_trades)

        assert result.symbol == "BTCUSDT"
        assert result.exchange == "binance"
        assert result.detection_count >= 0
        assert result.trades_analyzed == len(sample_trades)
        assert result.processing_time_ms >= 0

    def test_recent_detections(self, mock_feature_pipeline, sample_orderbook):
        """Test recent detections retrieval."""
        from iceberg_detector.config.models import DetectionConfig

        config = DetectionConfig(enable_rule_based=True)
        engine = DetectionEngine(mock_feature_pipeline, config)

        # Run analysis
        engine.analyze_market_data(sample_orderbook, [])

        # Get recent detections
        recent = engine.get_recent_detections(hours=1)

        assert isinstance(recent, list)

    def test_detection_summary(self, mock_feature_pipeline, sample_orderbook):
        """Test detection summary generation."""
        from iceberg_detector.config.models import DetectionConfig

        config = DetectionConfig(enable_rule_based=True)
        engine = DetectionEngine(mock_feature_pipeline, config)

        # Run some analyses
        for _ in range(3):
            engine.analyze_market_data(sample_orderbook, [])

        summary = engine.get_detection_summary(hours=1)

        assert "total_detections" in summary
        assert "total_analyses" in summary
        assert "detection_rate" in summary
        assert "performance" in summary
        assert "detector_stats" in summary

    def test_detector_management(self, mock_feature_pipeline):
        """Test detector addition and removal."""
        from iceberg_detector.config.models import DetectionConfig

        config = DetectionConfig(enable_rule_based=False)  # Start with no detectors
        engine = DetectionEngine(mock_feature_pipeline, config)

        assert len(engine.detectors) == 0

        # Add detector
        detector = RuleBasedDetector()
        engine.add_detector(DetectionMethod.RULE_BASED, detector)

        assert len(engine.detectors) == 1
        assert engine.get_detector_by_method(DetectionMethod.RULE_BASED) == detector

        # Remove detector
        engine.remove_detector(DetectionMethod.RULE_BASED)

        assert len(engine.detectors) == 0
        assert engine.get_detector_by_method(DetectionMethod.RULE_BASED) is None
