"""Tests for the alert generation system."""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from iceberg_detector.alerts import (
    Alert,
    AlertChannel,
    AlertEngine,
    AlertRule,
    AlertSeverity,
    AlertThrottler,
    NotificationManager,
    ThrottlingPolicy,
)
from iceberg_detector.alerts.alert_engine import AlertConfig
from iceberg_detector.alerts.models import AlertFilter
from iceberg_detector.alerts.notification import NotificationConfig
from iceberg_detector.models.detection import (
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    DetectionResult,
    IcebergPattern,
)


def create_test_detection_event(
    detection_id: str = "test",
    symbol: str = "BTCUSD",
    exchange: str = "binance",
    confidence_score: float = 0.85,
    side: BookSide = BookSide.BID,
    estimated_size: Decimal = Decimal("1000.0"),
    visible_size: Decimal = Decimal("100.0"),
    price_level: Decimal = Decimal("50000.0"),
) -> DetectionEvent:
    """Create a valid DetectionEvent for testing."""
    return DetectionEvent(
        detection_id=detection_id,
        timestamp=datetime.now(UTC),
        symbol=symbol,
        exchange=exchange,
        method=DetectionMethod.RULE_BASED,
        confidence=DetectionConfidence.HIGH if confidence_score >= 0.8 else DetectionConfidence.MEDIUM,
        confidence_score=confidence_score,
        side=side,
        estimated_size=estimated_size,
        visible_size=visible_size,
        price_level=price_level,
        patterns=[IcebergPattern.VOLUME_CLUSTERING],
        pattern_scores={"volume_clustering": 0.8},
        market_context={"spread": 0.01},
        supporting_features={"feature1": 0.5},
        model_outputs={"output": 1.0},
    )


class TestAlertModels:
    """Test alert data models."""

    def test_alert_creation(self):
        """Test alert creation and basic properties."""
        detection = create_test_detection_event()

        detection_result = DetectionResult(
            analysis_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="binance",
            icebergs_detected=[detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )

        alert = Alert(
            rule_id="test-rule",
            rule_name="Test Rule",
            severity=AlertSeverity.HIGH,
            title="Test Alert",
            message="Test message",
            symbol="BTCUSD",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.85,
        )

        assert alert.alert_id is not None
        assert alert.rule_id == "test-rule"
        assert alert.severity == AlertSeverity.HIGH
        assert alert.symbol == "BTCUSD"
        assert alert.confidence_score == 0.85
        assert not alert.is_acknowledged

    def test_alert_acknowledgment(self):
        """Test alert acknowledgment."""
        detection = create_test_detection_event()

        detection_result = DetectionResult(
            analysis_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="binance",
            icebergs_detected=[detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )

        alert = Alert(
            rule_id="test-rule",
            rule_name="Test Rule",
            severity=AlertSeverity.HIGH,
            title="Test Alert",
            message="Test message",
            symbol="BTCUSD",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.85,
        )

        assert not alert.is_acknowledged

        alert.acknowledge("test_user")

        assert alert.is_acknowledged
        assert alert.acknowledged_by == "test_user"
        assert alert.acknowledged_at is not None

    def test_alert_rule_creation(self):
        """Test alert rule creation."""
        rule = AlertRule(
            name="Test Rule",
            description="Test description",
            min_confidence=0.8,
            severity=AlertSeverity.HIGH,
            channels=[AlertChannel.LOG],
            symbols=["BTCUSD"],
            exchanges=["binance"],
        )

        assert rule.rule_id is not None
        assert rule.name == "Test Rule"
        assert rule.min_confidence == 0.8
        assert rule.severity == AlertSeverity.HIGH
        assert AlertChannel.LOG in rule.channels
        assert "BTCUSD" in rule.symbols
        assert "binance" in rule.exchanges
        assert rule.enabled


class TestAlertThrottler:
    """Test alert throttling functionality."""

    def test_throttler_creation(self):
        """Test throttler creation with default policy."""
        throttler = AlertThrottler()

        assert throttler.policy is not None
        assert throttler.policy.max_alerts_per_minute > 0

    def test_basic_rate_limiting(self):
        """Test basic rate limiting functionality."""
        policy = ThrottlingPolicy(
            max_alerts_per_minute=2, max_alerts_per_rule_per_minute=1
        )
        throttler = AlertThrottler(policy)

        # Create test alert and rule
        detection = create_test_detection_event()

        detection_result = DetectionResult(
            analysis_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="binance",
            icebergs_detected=[detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )

        alert = Alert(
            rule_id="test-rule",
            rule_name="Test Rule",
            severity=AlertSeverity.HIGH,
            title="Test Alert",
            message="Test message",
            symbol="BTCUSD",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.85,
        )

        rule = AlertRule(rule_id="test-rule", name="Test Rule", min_confidence=0.5)

        # First alert should be allowed
        should_allow, reason = throttler.should_allow_alert(alert, rule)
        assert should_allow

        # Record the alert
        throttler.record_alert(alert, rule)

        # Second alert from same rule should be throttled
        should_allow, reason = throttler.should_allow_alert(alert, rule)
        assert not should_allow
        assert "rate limit" in reason.lower()

    def test_duplicate_suppression(self):
        """Test duplicate alert suppression."""
        policy = ThrottlingPolicy(
            enable_duplicate_suppression=True, duplicate_window_seconds=300
        )
        throttler = AlertThrottler(policy)

        # Create identical alerts
        detection = create_test_detection_event()

        detection_result = DetectionResult(
            analysis_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="binance",
            icebergs_detected=[detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )

        alert1 = Alert(
            rule_id="test-rule",
            rule_name="Test Rule",
            severity=AlertSeverity.HIGH,
            title="Test Alert",
            message="Test message",
            symbol="BTCUSD",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.85,
        )

        alert2 = Alert(
            rule_id="test-rule",
            rule_name="Test Rule",
            severity=AlertSeverity.HIGH,
            title="Test Alert",
            message="Test message",
            symbol="BTCUSD",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.85,
        )

        rule = AlertRule(rule_id="test-rule", name="Test Rule")

        # First alert should be allowed
        should_allow, reason = throttler.should_allow_alert(alert1, rule)
        assert should_allow

        throttler.record_alert(alert1, rule)

        # Second identical alert should be suppressed
        should_allow, reason = throttler.should_allow_alert(alert2, rule)
        assert not should_allow
        assert "duplicate" in reason.lower()


class TestNotificationChannels:
    """Test notification channels."""

    def test_log_notification_channel(self):
        """Test log notification channel."""
        from iceberg_detector.alerts.notification import (
            LogNotificationChannel,
            NotificationConfig,
        )

        config = NotificationConfig()
        channel = LogNotificationChannel(config)

        assert channel.is_enabled()

    def test_console_notification_channel(self):
        """Test console notification channel."""
        from iceberg_detector.alerts.notification import (
            ConsoleNotificationChannel,
            NotificationConfig,
        )

        config = NotificationConfig()
        channel = ConsoleNotificationChannel(config)

        assert channel.is_enabled()

    @pytest.mark.asyncio
    async def test_notification_manager(self):
        """Test notification manager."""
        config = NotificationConfig()
        manager = NotificationManager(config)

        enabled_channels = manager.get_enabled_channels()
        assert AlertChannel.LOG in enabled_channels
        assert AlertChannel.CONSOLE in enabled_channels

    def test_email_body_uses_detection_event_fields(self):
        """Test email template rendering against DetectionEvent fields."""
        from iceberg_detector.alerts.notification import (
            EmailNotificationChannel,
            NotificationConfig,
        )

        detection = create_test_detection_event()
        detection_result = DetectionResult(
            analysis_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="binance",
            icebergs_detected=[detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )
        alert = Alert(
            rule_id="test-rule",
            rule_name="Test Rule",
            severity=AlertSeverity.HIGH,
            title="Test Alert",
            message="Test message",
            symbol="BTCUSD",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.85,
        )

        body = EmailNotificationChannel(NotificationConfig())._create_email_body(alert)

        assert "Volume: 1000" in body
        assert "Price: 50000.0" in body

    @pytest.mark.asyncio
    async def test_notification_manager_test_channel_log(self):
        """Test manager channel diagnostics builds a valid test alert."""
        manager = NotificationManager(NotificationConfig())
        result = await manager.test_channel(AlertChannel.LOG)

        assert result.channel == AlertChannel.LOG
        assert result.success


class TestAlertEngine:
    """Test alert engine functionality."""

    @pytest.mark.asyncio
    async def test_alert_engine_creation(self):
        """Test alert engine creation and initialization."""
        engine = AlertEngine()

        assert engine.config is not None
        assert len(engine.rules) > 0  # Should have default rules
        assert engine.notification_manager is not None
        assert engine.throttler is not None

    @pytest.mark.asyncio
    async def test_alert_engine_start_stop(self):
        """Test alert engine start/stop lifecycle."""
        engine = AlertEngine()

        assert not engine._running

        await engine.start()
        assert engine._running

        await engine.stop()
        assert not engine._running

    @pytest.mark.asyncio
    async def test_rule_management(self):
        """Test alert rule management."""
        engine = AlertEngine()

        initial_count = len(engine.rules)

        # Add rule
        rule = AlertRule(
            name="Test Rule", min_confidence=0.8, severity=AlertSeverity.HIGH
        )

        engine.add_rule(rule)
        assert len(engine.rules) == initial_count + 1
        assert engine.get_rule(rule.rule_id) == rule

        # Update rule
        rule.min_confidence = 0.9
        updated = engine.update_rule(rule)
        assert updated
        assert engine.get_rule(rule.rule_id).min_confidence == 0.9

        # Remove rule
        removed = engine.remove_rule(rule.rule_id)
        assert removed
        assert len(engine.rules) == initial_count
        assert engine.get_rule(rule.rule_id) is None

    @pytest.mark.asyncio
    async def test_detection_processing(self):
        """Test processing detection results."""
        config = AlertConfig(enable_default_rules=True)
        engine = AlertEngine(config)
        await engine.start()

        try:
            # Create detection result that should trigger alerts
            detection = create_test_detection_event(confidence_score=0.95)

            detection_result = DetectionResult(
                analysis_id="test",
                timestamp=datetime.now(UTC),
                symbol="BTCUSD",
                exchange="binance",
                icebergs_detected=[detection],
                detection_count=1,
                analysis_window_seconds=60,
                orderbook_updates_analyzed=100,
                trades_analyzed=50,
                feature_summary={"test": 0.5},
                feature_count=1,
                processing_time_ms=10.0,
                memory_usage_mb=1.0,
            )

            # Process detection result
            alerts = await engine.process_detection_result(detection_result)

            # Should generate at least one alert
            assert len(alerts) > 0

            # Wait for processing
            await asyncio.sleep(0.1)

            # Check alerts were stored
            stored_alerts = engine.list_alerts()
            assert len(stored_alerts) >= len(alerts)

        finally:
            await engine.stop()

    @pytest.mark.asyncio
    async def test_alert_filtering(self):
        """Test alert filtering functionality."""
        engine = AlertEngine()

        # Create test alerts with different properties
        detection = create_test_detection_event()

        detection_result = DetectionResult(
            analysis_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="binance",
            icebergs_detected=[detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )

        # Create alerts with different severities
        high_alert = Alert(
            rule_id="rule1",
            rule_name="High Rule",
            severity=AlertSeverity.HIGH,
            title="High Alert",
            message="High message",
            symbol="BTCUSD",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.85,
        )

        low_alert = Alert(
            rule_id="rule2",
            rule_name="Low Rule",
            severity=AlertSeverity.LOW,
            title="Low Alert",
            message="Low message",
            symbol="ETHUSDT",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.65,
        )

        # Store alerts manually
        engine.alerts[high_alert.alert_id] = high_alert
        engine.alerts[low_alert.alert_id] = low_alert

        # Test filtering by severity
        high_filter = AlertFilter(severity=[AlertSeverity.HIGH])
        high_alerts = engine.list_alerts(high_filter)
        assert len(high_alerts) == 1
        assert high_alerts[0].severity == AlertSeverity.HIGH

        # Test filtering by symbol
        btc_filter = AlertFilter(symbols=["BTCUSD"])
        btc_alerts = engine.list_alerts(btc_filter)
        assert len(btc_alerts) == 1
        assert btc_alerts[0].symbol == "BTCUSD"

        # Test filtering by confidence
        conf_filter = AlertFilter(min_confidence=0.8)
        conf_alerts = engine.list_alerts(conf_filter)
        assert len(conf_alerts) == 1
        assert conf_alerts[0].confidence_score >= 0.8

    @pytest.mark.asyncio
    async def test_alert_acknowledgment(self):
        """Test alert acknowledgment."""
        engine = AlertEngine()

        # Create and store test alert
        detection = create_test_detection_event()

        detection_result = DetectionResult(
            analysis_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="binance",
            icebergs_detected=[detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )

        alert = Alert(
            rule_id="test-rule",
            rule_name="Test Rule",
            severity=AlertSeverity.HIGH,
            title="Test Alert",
            message="Test message",
            symbol="BTCUSD",
            exchange="binance",
            detection_result=detection_result,
            iceberg_detections=[detection],
            confidence_score=0.85,
        )

        engine.alerts[alert.alert_id] = alert

        # Test acknowledgment
        result = await engine.acknowledge_alert(alert.alert_id, "test_user")
        assert result

        # Verify alert was acknowledged
        stored_alert = engine.get_alert(alert.alert_id)
        assert stored_alert.is_acknowledged
        assert stored_alert.acknowledged_by == "test_user"

    def test_alert_summary(self):
        """Test alert summary generation."""
        engine = AlertEngine()

        # Create test alerts
        now = datetime.now(UTC)

        detection = create_test_detection_event()

        detection_result = DetectionResult(
            analysis_id="test",
            timestamp=now,
            symbol="BTCUSD",
            exchange="binance",
            icebergs_detected=[detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )

        alerts = [
            Alert(
                rule_id="rule1",
                rule_name="Rule 1",
                severity=AlertSeverity.HIGH,
                title="Alert 1",
                message="Message 1",
                symbol="BTCUSD",
                exchange="binance",
                detection_result=detection_result,
                iceberg_detections=[detection],
                confidence_score=0.9,
                timestamp=now,
            ),
            Alert(
                rule_id="rule2",
                rule_name="Rule 2",
                severity=AlertSeverity.LOW,
                title="Alert 2",
                message="Message 2",
                symbol="ETHUSDT",
                exchange="binance",
                detection_result=detection_result,
                iceberg_detections=[detection],
                confidence_score=0.7,
                timestamp=now,
            ),
        ]

        # Store alerts
        for alert in alerts:
            engine.alerts[alert.alert_id] = alert

        # Get summary
        summary = engine.get_alert_summary(hours=1)

        assert summary.total_alerts == 2
        assert AlertSeverity.HIGH in summary.alerts_by_severity
        assert AlertSeverity.LOW in summary.alerts_by_severity
        assert "BTCUSD" in summary.alerts_by_symbol
        assert "ETHUSDT" in summary.alerts_by_symbol


if __name__ == "__main__":
    pytest.main([__file__])
