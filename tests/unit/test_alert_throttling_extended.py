"""Extended tests for alert throttling behavior."""

from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import patch

from iceberg_detector.alerts import (
    Alert,
    AlertRule,
    AlertSeverity,
    AlertThrottler,
    ThrottlingPolicy,
)
from iceberg_detector.models.detection import (
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    DetectionResult,
    IcebergPattern,
)


def make_detection_event(confidence_score: float = 0.9) -> DetectionEvent:
    return DetectionEvent(
        detection_id="det-1",
        timestamp=datetime.now(UTC),
        symbol="BTCUSD",
        exchange="binance",
        method=DetectionMethod.RULE_BASED,
        confidence=DetectionConfidence.HIGH,
        confidence_score=confidence_score,
        side=BookSide.BID,
        estimated_size=Decimal("1000"),
        visible_size=Decimal("100"),
        price_level=Decimal("50000"),
        patterns=[IcebergPattern.CONSISTENT_SIZE],
        pattern_scores={"consistent_size": 0.9},
        market_context={"spread": 0.01},
        supporting_features={"feature": 0.5},
        model_outputs={"score": 0.9},
    )


def make_alert(severity: AlertSeverity) -> Alert:
    detection = make_detection_event()
    detection_result = DetectionResult(
        analysis_id="analysis-1",
        timestamp=datetime.now(UTC),
        symbol="BTCUSD",
        exchange="binance",
        icebergs_detected=[detection],
        detection_count=1,
        analysis_window_seconds=60,
        orderbook_updates_analyzed=10,
        trades_analyzed=5,
        feature_summary={"feature": 0.5},
        feature_count=1,
        processing_time_ms=5.0,
        memory_usage_mb=1.0,
    )
    return Alert(
        rule_id="rule-1",
        rule_name="Rule",
        severity=severity,
        title="Alert",
        message="Test",
        symbol="BTCUSD",
        exchange="binance",
        detection_result=detection_result,
        iceberg_detections=[detection],
        confidence_score=0.9,
    )


def test_quiet_hours_suppression():
    """Quiet hours should suppress low-severity alerts."""
    policy = ThrottlingPolicy(quiet_hours_enabled=True)
    throttler = AlertThrottler(policy)
    rule = AlertRule(rule_id="rule-1", name="Rule")

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2024, 1, 1, 23, 0, tzinfo=UTC)

    with patch("iceberg_detector.alerts.throttling.datetime", FixedDatetime):
        low_alert = make_alert(AlertSeverity.LOW)
        allowed, reason = throttler.should_allow_alert(low_alert, rule)
        assert not allowed
        assert "quiet hours" in reason.lower()

        high_alert = make_alert(AlertSeverity.HIGH)
        allowed, reason = throttler.should_allow_alert(high_alert, rule)
        assert allowed


def test_burst_detection_and_reset():
    """Burst protection should suppress repeated alerts and reset cleanly."""
    policy = ThrottlingPolicy(
        max_alerts_per_minute=100,
        max_alerts_per_rule_per_minute=100,
        max_alerts_per_symbol_per_minute=100,
        burst_threshold=2,
        burst_window_seconds=60,
        burst_cooldown_seconds=300,
    )
    throttler = AlertThrottler(policy)
    rule = AlertRule(rule_id="rule-1", name="Rule")
    alert = make_alert(AlertSeverity.MEDIUM)

    for _ in range(2):
        allowed, _ = throttler.should_allow_alert(alert, rule)
        assert allowed
        throttler.record_alert(alert, rule)

    allowed, reason = throttler.should_allow_alert(alert, rule)
    assert not allowed
    assert "burst" in reason.lower()

    throttler.reset_throttling(rule_id="rule-1")

    allowed, _ = throttler.should_allow_alert(alert, rule)
    assert allowed
