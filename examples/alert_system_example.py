#!/usr/bin/env python3
"""Example demonstrating the alert generation system for iceberg detection.

This example shows how to:
1. Configure and start the alert engine
2. Create custom alert rules
3. Process detection results and generate alerts
4. Handle different notification channels
5. Monitor alert metrics and throttling
"""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from iceberg_detector.alerts import (
    AlertChannel,
    AlertEngine,
    AlertRule,
    AlertSeverity,
    NotificationConfig,
    ThrottlingPolicy,
)
from iceberg_detector.alerts.alert_engine import AlertConfig
from iceberg_detector.alerts.models import AlertFilter
from iceberg_detector.data.models import Trade
from iceberg_detector.models.detection import DetectionEvent, DetectionResult

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def create_sample_detection_result() -> DetectionResult:
    """Create a sample detection result for testing."""
    
    # Create sample iceberg detections
    detections = [
        DetectionEvent(
            detection_id="detection_1",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD", 
            exchange="binance",
            confidence_score=0.85,
            estimated_total_volume=15000.0,
            hidden_price=50000.0,
            visible_volume=1000.0,
            detection_type="volume_clustering",
            side="buy"
        ),
        DetectionEvent(
            detection_id="detection_2", 
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="binance",
            confidence_score=0.78,
            estimated_total_volume=8000.0,
            hidden_price=49950.0,
            visible_volume=800.0,
            detection_type="order_flow_imbalance",
            side="buy"
        )
    ]
    
    # Create detection result
    result = DetectionResult(
        analysis_id="analysis_1",
        timestamp=datetime.now(UTC),
        symbol="BTCUSD",
        exchange="binance",
        icebergs_detected=detections,
        detection_count=len(detections),
        analysis_window_seconds=300,
        orderbook_updates_analyzed=1500,
        trades_analyzed=200,
        feature_summary={
            "volume_imbalance": 0.7,
            "price_persistence": 0.6,
            "order_clustering": 0.8
        },
        feature_count=3,
        processing_time_ms=25.5,
        memory_usage_mb=2.1
    )
    
    return result


def create_notification_config() -> NotificationConfig:
    """Create notification configuration for the example."""
    
    # Basic configuration - only console and log enabled for demo
    config = NotificationConfig(
        # Console notifications (always enabled for demo)
        
        # Webhook example (disabled by default)
        webhook_enabled=False,
        webhook_url="https://hooks.example.com/webhook",
        webhook_headers={"Authorization": "Bearer your-token"},
        
        # Slack example (disabled by default)
        slack_enabled=False,
        slack_webhook_url="https://hooks.slack.com/services/YOUR/SLACK/WEBHOOK",
        slack_channel="#trading-alerts",
        slack_username="Iceberg Detector",
        
        # Email example (disabled by default) 
        email_enabled=False,
        smtp_server="smtp.gmail.com",
        smtp_port=587,
        smtp_username="your-email@gmail.com",
        smtp_password="your-password",
        email_from="your-email@gmail.com",
        email_recipients=["trader@example.com"]
    )
    
    return config


def create_throttling_policy() -> ThrottlingPolicy:
    """Create throttling policy for the example."""
    
    policy = ThrottlingPolicy(
        # Rate limiting
        max_alerts_per_minute=20,
        max_alerts_per_rule_per_minute=5,
        max_alerts_per_symbol_per_minute=3,
        
        # Burst protection
        enable_burst_protection=True,
        burst_window_seconds=60,
        burst_threshold=5,
        burst_cooldown_seconds=300,
        
        # Duplicate suppression
        enable_duplicate_suppression=True,
        duplicate_window_seconds=300,
        duplicate_similarity_threshold=0.8,
        
        # Quiet hours (disabled for demo)
        quiet_hours_enabled=False,
        quiet_hours_start="22:00",
        quiet_hours_end="08:00",
        quiet_hours_multiplier=0.1,
        
        # Exponential backoff
        enable_exponential_backoff=True,
        backoff_base_seconds=60,
        backoff_multiplier=2.0,
        backoff_max_seconds=3600
    )
    
    return policy


def create_custom_alert_rules() -> list[AlertRule]:
    """Create custom alert rules for demonstration."""
    
    rules = []
    
    # Rule 1: High confidence BTC alerts
    btc_rule = AlertRule(
        name="High Confidence BTC Icebergs",
        description="Alert on high confidence iceberg detections for Bitcoin",
        min_confidence=0.8,
        symbols=["BTCUSD", "BTCUSDT"],
        severity=AlertSeverity.HIGH,
        channels=[AlertChannel.LOG, AlertChannel.CONSOLE],
        message_template="High confidence BTC iceberg: {symbol} on {exchange} (confidence: {confidence:.2%}, volume: {volume:,.0f})",
        max_frequency_per_minute=3
    )
    rules.append(btc_rule)
    
    # Rule 2: Large volume alerts for any symbol
    volume_rule = AlertRule(
        name="Large Volume Icebergs",
        description="Alert on large volume iceberg detections",
        min_confidence=0.6,
        min_volume=10000.0,
        severity=AlertSeverity.MEDIUM,
        channels=[AlertChannel.LOG],
        message_template="Large iceberg detected: {volume:,.0f} volume on {symbol} ({confidence:.1%} confidence)",
        max_frequency_per_minute=5
    )
    rules.append(volume_rule)
    
    # Rule 3: Critical alerts for extremely large icebergs
    critical_rule = AlertRule(
        name="Critical Iceberg Alerts",
        description="Critical alerts for massive iceberg patterns",
        min_confidence=0.9,
        min_volume=50000.0,
        severity=AlertSeverity.CRITICAL,
        channels=[AlertChannel.LOG, AlertChannel.CONSOLE],
        message_template="🚨 CRITICAL ICEBERG: {symbol} - {volume:,.0f} volume with {confidence:.1%} confidence!",
        max_frequency_per_minute=1,
        require_volume_spike=True
    )
    rules.append(critical_rule)
    
    # Rule 4: Multi-symbol correlation rule
    correlation_rule = AlertRule(
        name="Multi-Exchange Correlation",
        description="Alert when icebergs appear across multiple exchanges",
        min_confidence=0.7,
        min_detection_cluster_size=2,
        severity=AlertSeverity.HIGH,
        channels=[AlertChannel.LOG, AlertChannel.CONSOLE],
        message_template="Cross-exchange iceberg activity detected on {symbol} ({detections} detections)",
        tags=["correlation", "cross-exchange"]
    )
    rules.append(correlation_rule)
    
    return rules


async def demonstrate_alert_processing():
    """Demonstrate alert processing with various scenarios."""
    
    logger.info("=== Alert Processing Demonstration ===")
    
    # Create configuration
    notification_config = create_notification_config()
    throttling_policy = create_throttling_policy()
    
    alert_config = AlertConfig(
        enable_alert_processing=True,
        max_concurrent_alerts=10,
        alert_processing_timeout=30,
        enable_default_rules=True,
        default_confidence_threshold=0.7,
        notification_config=notification_config,
        throttling_policy=throttling_policy
    )
    
    # Create and start alert engine
    alert_engine = AlertEngine(alert_config)
    await alert_engine.start()
    
    try:
        # Add custom rules
        custom_rules = create_custom_alert_rules()
        for rule in custom_rules:
            alert_engine.add_rule(rule)
            
        logger.info(f"Added {len(custom_rules)} custom alert rules")
        
        # Process sample detection results
        logger.info("Processing sample detection results...")
        
        for i in range(5):
            detection_result = create_sample_detection_result()
            
            # Modify some detections to test different scenarios
            if i == 1:
                # Lower confidence detection
                for detection in detection_result.icebergs_detected:
                    detection.confidence_score = 0.5
                    
            elif i == 2:
                # Very high confidence and volume
                for detection in detection_result.icebergs_detected:
                    detection.confidence_score = 0.95
                    detection.estimated_total_volume = 75000.0
                    
            elif i == 3:
                # Different symbol
                detection_result.symbol = "ETHUSDT"
                for detection in detection_result.icebergs_detected:
                    detection.symbol = "ETHUSDT"
                    
            # Process the detection result
            alerts = await alert_engine.process_detection_result(detection_result)
            logger.info(f"Generated {len(alerts)} alerts from detection result {i+1}")
            
            # Small delay between detections
            await asyncio.sleep(0.5)
            
        # Wait for alert processing
        await asyncio.sleep(2.0)
        
        # Demonstrate alert querying
        logger.info("\n=== Alert Querying Demo ===")
        
        # Get all alerts
        all_alerts = alert_engine.list_alerts()
        logger.info(f"Total alerts stored: {len(all_alerts)}")
        
        # Filter by severity
        high_severity_filter = AlertFilter(
            severity=[AlertSeverity.HIGH, AlertSeverity.CRITICAL],
            limit=10
        )
        high_alerts = alert_engine.list_alerts(high_severity_filter)
        logger.info(f"High/Critical severity alerts: {len(high_alerts)}")
        
        # Filter by symbol
        btc_filter = AlertFilter(symbols=["BTCUSD"], limit=10)
        btc_alerts = alert_engine.list_alerts(btc_filter)
        logger.info(f"BTC alerts: {len(btc_alerts)}")
        
        # Get alert summary
        summary = alert_engine.get_alert_summary(hours=1)
        logger.info(f"Alert summary: {summary.total_alerts} alerts in last hour")
        logger.info(f"By severity: {summary.alerts_by_severity}")
        logger.info(f"By symbol: {summary.alerts_by_symbol}")
        
        # Demonstrate alert acknowledgment
        if all_alerts:
            first_alert = all_alerts[0]
            await alert_engine.acknowledge_alert(first_alert.alert_id, "demo_user")
            logger.info(f"Acknowledged alert {first_alert.alert_id}")
            
        # Get metrics
        metrics = alert_engine.get_metrics()
        logger.info(f"\n=== Alert Engine Metrics ===")
        logger.info(f"Total alerts generated: {metrics.total_alerts_generated}")
        logger.info(f"Processing time avg: {metrics.average_processing_time_ms:.2f}ms")
        logger.info(f"Successful notifications: {metrics.successful_notifications}")
        logger.info(f"Failed notifications: {metrics.failed_notifications}")
        logger.info(f"Throttled alerts: {metrics.throttled_alerts}")
        
        # Get throttling statistics
        throttle_stats = alert_engine.throttler.get_throttle_statistics()
        logger.info(f"\n=== Throttling Statistics ===")
        logger.info(f"Global alerts per minute: {throttle_stats['global_alerts_per_minute']}")
        logger.info(f"Suppressed rules: {throttle_stats['suppressed_rules']}")
        
    finally:
        # Stop alert engine
        await alert_engine.stop()
        logger.info("Alert engine stopped")


async def demonstrate_notification_channels():
    """Demonstrate different notification channels."""
    
    logger.info("\n=== Notification Channels Demo ===")
    
    # Create notification manager
    config = create_notification_config()
    from iceberg_detector.alerts.notification import NotificationManager
    
    notification_manager = NotificationManager(config)
    
    # Test each enabled channel
    enabled_channels = notification_manager.get_enabled_channels()
    logger.info(f"Enabled channels: {[ch.value for ch in enabled_channels]}")
    
    for channel in enabled_channels:
        logger.info(f"Testing {channel.value} channel...")
        result = await notification_manager.test_channel(channel)
        
        if result.success:
            logger.info(f"✅ {channel.value} test successful")
        else:
            logger.warning(f"❌ {channel.value} test failed: {result.message}")


async def demonstrate_throttling_behavior():
    """Demonstrate alert throttling behavior."""
    
    logger.info("\n=== Throttling Behavior Demo ===")
    
    # Create throttling policy with aggressive limits
    policy = ThrottlingPolicy(
        max_alerts_per_minute=3,
        max_alerts_per_rule_per_minute=2,
        enable_burst_protection=True,
        burst_threshold=3,
        burst_cooldown_seconds=10
    )
    
    config = AlertConfig(
        throttling_policy=policy,
        enable_default_rules=False
    )
    
    engine = AlertEngine(config)
    await engine.start()
    
    try:
        # Add a test rule
        test_rule = AlertRule(
            name="Throttling Test Rule",
            description="Rule for testing throttling behavior",
            min_confidence=0.1,  # Very low threshold
            severity=AlertSeverity.LOW,
            channels=[AlertChannel.LOG]
        )
        engine.add_rule(test_rule)
        
        # Generate rapid alerts to trigger throttling
        logger.info("Generating rapid alerts to test throttling...")
        
        for i in range(10):
            detection_result = create_sample_detection_result()
            # Lower confidence so rule triggers
            for detection in detection_result.icebergs_detected:
                detection.confidence_score = 0.2
                
            alerts = await engine.process_detection_result(detection_result)
            
            if alerts:
                logger.info(f"Alert {i+1}: Generated {len(alerts)} alerts")
            else:
                logger.info(f"Alert {i+1}: Throttled (no alerts generated)")
                
            await asyncio.sleep(0.1)  # Rapid generation
            
        # Check throttling stats
        stats = engine.throttler.get_throttle_statistics()
        logger.info(f"Final throttling stats: {stats}")
        
    finally:
        await engine.stop()


async def main():
    """Main demonstration function."""
    
    logger.info("Starting Iceberg Detection Alert System Demo")
    logger.info("=" * 60)
    
    # Demonstrate basic alert processing
    await demonstrate_alert_processing()
    
    # Demonstrate notification channels
    await demonstrate_notification_channels()
    
    # Demonstrate throttling behavior
    await demonstrate_throttling_behavior()
    
    logger.info("\n" + "=" * 60)
    logger.info("Demo completed successfully!")
    logger.info("\nTo extend this example:")
    logger.info("1. Configure real notification channels (Slack, email, webhooks)")
    logger.info("2. Create custom alert rules for your trading strategies") 
    logger.info("3. Integrate with your iceberg detection pipeline")
    logger.info("4. Set up alert persistence and monitoring")


if __name__ == "__main__":
    asyncio.run(main())