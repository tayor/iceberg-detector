"""Tests for trading signal utilities."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

from iceberg_detector.models.detection import (
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    DetectionResult,
    IcebergPattern,
)
from iceberg_detector.trading.signals import (
    SignalGenerator,
    SignalStrength,
    SignalType,
    TradingSignal,
)


def make_detection(side: BookSide = BookSide.BID) -> DetectionEvent:
    return DetectionEvent(
        detection_id="det-1",
        timestamp=datetime.now(UTC),
        symbol="BTC-USDT",
        exchange="binance",
        method=DetectionMethod.RULE_BASED,
        confidence=DetectionConfidence.HIGH,
        confidence_score=0.9,
        side=side,
        estimated_size=Decimal("10000"),
        visible_size=Decimal("500"),
        price_level=Decimal("50000"),
        patterns=[IcebergPattern.CONSISTENT_SIZE],
        pattern_scores={"consistent_size": 0.9},
        market_context={"market_depth": 20000, "spread_bps": 10},
        supporting_features={"feature": 0.8},
        model_outputs={"score": 0.9},
    )


def test_trading_signal_properties():
    """Signal properties should reflect type and expiry."""
    signal = TradingSignal(
        symbol="ETH-USDT",
        exchange="binance",
        signal_type=SignalType.SELL,
        strength=SignalStrength.STRONG,
        confidence_score=0.8,
        reasoning="test",
        valid_until=datetime.now(UTC) - timedelta(seconds=1),
    )

    assert signal.is_short_signal is True
    assert signal.is_long_signal is False
    assert signal.is_expired is True
    assert 0 < signal.priority_score <= 1.0


def test_generate_signal_from_detection():
    """Generator should build signals from detections."""
    generator = SignalGenerator()
    detection = make_detection()

    signal = generator.generate_signal_from_detection(detection)

    assert signal is not None
    assert signal.signal_type == SignalType.BUY
    assert signal.strength in {SignalStrength.STRONG, SignalStrength.VERY_STRONG}


def test_generate_signals_updates_stats():
    """Signal generation should update statistics."""
    generator = SignalGenerator()
    detection = make_detection()
    result = DetectionResult(
        analysis_id="analysis-1",
        timestamp=datetime.now(UTC),
        symbol="BTC-USDT",
        exchange="binance",
        icebergs_detected=[detection],
        detection_count=1,
        analysis_window_seconds=60,
        orderbook_updates_analyzed=10,
        trades_analyzed=5,
        feature_summary={"feature": 0.8},
        feature_count=1,
        processing_time_ms=5.0,
        memory_usage_mb=1.0,
    )

    signals = generator.generate_signals(result)

    assert len(signals) == 1
    stats = generator.get_statistics()
    assert stats["total_signals_generated"] == 1
