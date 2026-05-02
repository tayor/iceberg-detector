"""Core alert engine for iceberg detection system."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field

from ..models.detection import DetectionResult
from ..models.prediction_pipeline import PredictionResponse
from .models import Alert, AlertFilter, AlertRule, AlertSeverity, AlertSummary
from .notification import NotificationConfig, NotificationManager
from .throttling import AlertThrottler, ThrottlingPolicy

logger = logging.getLogger(__name__)


class AlertConfig(BaseModel):
    """Configuration for the alert engine."""

    # Processing settings
    enable_alert_processing: bool = Field(
        default=True, description="Enable alert processing"
    )
    max_concurrent_alerts: int = Field(
        default=20, description="Maximum concurrent alert processing"
    )
    alert_processing_timeout: int = Field(
        default=30, description="Alert processing timeout in seconds"
    )

    # Storage settings
    max_stored_alerts: int = Field(
        default=10000, description="Maximum alerts to store in memory"
    )
    alert_retention_days: int = Field(
        default=30, description="Alert retention period in days"
    )
    enable_alert_persistence: bool = Field(
        default=False, description="Enable alert persistence to disk"
    )

    # Default rules
    enable_default_rules: bool = Field(
        default=True, description="Enable default alert rules"
    )
    default_confidence_threshold: float = Field(
        default=0.7, description="Default confidence threshold"
    )
    default_volume_threshold: float = Field(
        default=1000.0, description="Default volume threshold"
    )

    # Monitoring
    enable_alert_metrics: bool = Field(
        default=True, description="Enable alert metrics collection"
    )
    metrics_window_minutes: int = Field(
        default=60, description="Metrics collection window"
    )

    # Notification and throttling configs
    notification_config: NotificationConfig = Field(default_factory=NotificationConfig)
    throttling_policy: ThrottlingPolicy = Field(default_factory=ThrottlingPolicy)


class AlertMetrics(BaseModel):
    """Metrics for alert engine performance."""

    # Alert counts
    total_alerts_generated: int = 0
    alerts_by_severity: dict[str, int] = Field(default_factory=dict)
    alerts_by_symbol: dict[str, int] = Field(default_factory=dict)
    alerts_by_rule: dict[str, int] = Field(default_factory=dict)

    # Processing metrics
    average_processing_time_ms: float = 0.0
    successful_notifications: int = 0
    failed_notifications: int = 0
    throttled_alerts: int = 0

    # Time-based metrics
    alerts_last_hour: int = 0
    alerts_last_day: int = 0
    peak_alerts_per_minute: int = 0

    # Rule performance
    most_active_rules: list[dict[str, Any]] = Field(default_factory=list)
    rule_accuracy_scores: dict[str, float] = Field(default_factory=dict)

    # System health
    alert_queue_size: int = 0
    processing_errors: int = 0
    last_updated: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AlertEngine:
    """Core engine for processing and managing iceberg detection alerts."""

    def __init__(self, config: AlertConfig | None = None):
        """Initialize alert engine.

        Args:
            config: Alert engine configuration
        """
        self.config = config or AlertConfig()

        # Core components
        self.notification_manager = NotificationManager(self.config.notification_config)
        self.throttler = AlertThrottler(self.config.throttling_policy)

        # Alert storage
        self.alerts: dict[str, Alert] = {}  # alert_id -> Alert
        self.rules: dict[str, AlertRule] = {}  # rule_id -> AlertRule

        # Processing
        self.alert_queue: asyncio.Queue = asyncio.Queue()
        self.processing_semaphore = asyncio.Semaphore(self.config.max_concurrent_alerts)

        # Metrics
        self.metrics = AlertMetrics()
        self.processing_times: list[float] = []

        # Control
        self._running = False
        self._processing_task: asyncio.Task | None = None
        self._cleanup_task: asyncio.Task | None = None

        # Initialize default rules
        if self.config.enable_default_rules:
            self._create_default_rules()

        logger.info(f"Initialized alert engine with {len(self.rules)} rules")

    async def start(self) -> None:
        """Start the alert engine."""
        if self._running:
            logger.warning("Alert engine already running")
            return

        self._running = True

        # Start processing tasks
        self._processing_task = asyncio.create_task(self._process_alerts())
        self._cleanup_task = asyncio.create_task(self._cleanup_old_alerts())

        logger.info("Started alert engine")

    async def stop(self) -> None:
        """Stop the alert engine."""
        if not self._running:
            return

        self._running = False

        # Cancel tasks
        if self._processing_task:
            self._processing_task.cancel()
            try:
                await self._processing_task
            except asyncio.CancelledError:
                pass

        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

        logger.info("Stopped alert engine")

    async def process_detection_result(self, result: DetectionResult) -> list[Alert]:
        """Process a detection result and generate alerts.

        Args:
            result: Detection result to process

        Returns:
            List of generated alerts
        """
        if not self._running:
            logger.warning("Alert engine not running, skipping detection result")
            return []

        alerts_generated = []

        # Evaluate against all active rules
        for rule in self.rules.values():
            if not rule.enabled:
                continue

            # Check if rule applies to this result
            if not self._rule_applies_to_result(rule, result):
                continue

            # Evaluate rule conditions
            if self._evaluate_rule_conditions(rule, result):
                try:
                    alert = await self._create_alert_from_rule(rule, result)

                    # Check throttling
                    should_allow, throttle_reason = self.throttler.should_allow_alert(
                        alert, rule
                    )

                    if should_allow:
                        # Queue alert for processing
                        await self.alert_queue.put(alert)
                        alerts_generated.append(alert)
                        self.throttler.record_alert(alert, rule)
                        logger.debug(
                            f"Generated alert {alert.alert_id} from rule {rule.name}"
                        )
                    else:
                        # Record suppressed alert
                        self.throttler.record_suppressed_alert(
                            alert, rule, throttle_reason
                        )
                        self.metrics.throttled_alerts += 1
                        logger.debug(
                            f"Throttled alert from rule {rule.name}: {throttle_reason}"
                        )

                except Exception as e:
                    logger.error(f"Error creating alert from rule {rule.name}: {e}")
                    self.metrics.processing_errors += 1

        return alerts_generated

    async def process_prediction_response(
        self, response: PredictionResponse
    ) -> list[Alert]:
        """Process a prediction response and generate alerts.

        Args:
            response: Prediction response to process

        Returns:
            List of generated alerts
        """
        return await self.process_detection_result(response.detection_result)

    def add_rule(self, rule: AlertRule) -> None:
        """Add an alert rule.

        Args:
            rule: Alert rule to add
        """
        self.rules[rule.rule_id] = rule
        logger.info(f"Added alert rule: {rule.name}")

    def remove_rule(self, rule_id: str) -> bool:
        """Remove an alert rule.

        Args:
            rule_id: ID of rule to remove

        Returns:
            True if rule was removed, False if not found
        """
        if rule_id in self.rules:
            rule = self.rules.pop(rule_id)
            logger.info(f"Removed alert rule: {rule.name}")
            return True
        return False

    def update_rule(self, rule: AlertRule) -> bool:
        """Update an existing alert rule.

        Args:
            rule: Updated rule

        Returns:
            True if rule was updated, False if not found
        """
        if rule.rule_id in self.rules:
            rule.updated_at = datetime.now(UTC)
            self.rules[rule.rule_id] = rule
            logger.info(f"Updated alert rule: {rule.name}")
            return True
        return False

    def get_rule(self, rule_id: str) -> AlertRule | None:
        """Get an alert rule by ID.

        Args:
            rule_id: Rule ID

        Returns:
            Alert rule or None if not found
        """
        return self.rules.get(rule_id)

    def list_rules(self) -> list[AlertRule]:
        """Get all alert rules.

        Returns:
            List of all alert rules
        """
        return list(self.rules.values())

    def get_alert(self, alert_id: str) -> Alert | None:
        """Get an alert by ID.

        Args:
            alert_id: Alert ID

        Returns:
            Alert or None if not found
        """
        return self.alerts.get(alert_id)

    def list_alerts(self, filter_criteria: AlertFilter | None = None) -> list[Alert]:
        """List alerts with optional filtering.

        Args:
            filter_criteria: Optional filter criteria

        Returns:
            List of filtered alerts
        """
        alerts = list(self.alerts.values())

        if not filter_criteria:
            return alerts

        # Apply filters
        if filter_criteria.severity:
            alerts = [a for a in alerts if a.severity in filter_criteria.severity]

        if filter_criteria.symbols:
            alerts = [a for a in alerts if a.symbol in filter_criteria.symbols]

        if filter_criteria.exchanges:
            alerts = [a for a in alerts if a.exchange in filter_criteria.exchanges]

        if filter_criteria.rule_ids:
            alerts = [a for a in alerts if a.rule_id in filter_criteria.rule_ids]

        if filter_criteria.start_time:
            alerts = [a for a in alerts if a.timestamp >= filter_criteria.start_time]

        if filter_criteria.end_time:
            alerts = [a for a in alerts if a.timestamp <= filter_criteria.end_time]

        if filter_criteria.acknowledged_only:
            alerts = [a for a in alerts if a.is_acknowledged]
        elif filter_criteria.unacknowledged_only:
            alerts = [a for a in alerts if not a.is_acknowledged]

        if filter_criteria.min_confidence:
            alerts = [
                a
                for a in alerts
                if a.confidence_score >= filter_criteria.min_confidence
            ]

        if filter_criteria.max_confidence:
            alerts = [
                a
                for a in alerts
                if a.confidence_score <= filter_criteria.max_confidence
            ]

        # Sort alerts
        reverse = filter_criteria.sort_desc
        if filter_criteria.sort_by == "timestamp":
            alerts.sort(key=lambda x: x.timestamp, reverse=reverse)
        elif filter_criteria.sort_by == "severity":
            severity_order = {"low": 0, "medium": 1, "high": 2, "critical": 3}
            alerts.sort(
                key=lambda x: severity_order.get(x.severity.value, 0), reverse=reverse
            )
        elif filter_criteria.sort_by == "confidence":
            alerts.sort(key=lambda x: x.confidence_score, reverse=reverse)

        # Apply pagination
        start_idx = filter_criteria.offset
        end_idx = start_idx + filter_criteria.limit
        return alerts[start_idx:end_idx]

    async def acknowledge_alert(self, alert_id: str, user: str) -> bool:
        """Acknowledge an alert.

        Args:
            alert_id: Alert ID to acknowledge
            user: User acknowledging the alert

        Returns:
            True if alert was acknowledged, False if not found
        """
        alert = self.alerts.get(alert_id)
        if alert:
            alert.acknowledge(user)
            logger.info(f"Alert {alert_id} acknowledged by {user}")
            return True
        return False

    def get_alert_summary(self, hours: int = 24) -> AlertSummary:
        """Get summary of alerts for a time period.

        Args:
            hours: Number of hours to include in summary

        Returns:
            Alert summary
        """
        cutoff_time = datetime.now(UTC) - timedelta(hours=hours)
        recent_alerts = [a for a in self.alerts.values() if a.timestamp >= cutoff_time]

        # Calculate summary statistics
        severity_counts = {}
        symbol_counts = {}
        exchange_counts = {}
        rule_counts = {}
        acknowledged_count = 0
        total_confidence = 0.0

        for alert in recent_alerts:
            # Severity distribution
            severity_counts[alert.severity] = severity_counts.get(alert.severity, 0) + 1

            # Symbol distribution
            symbol_counts[alert.symbol] = symbol_counts.get(alert.symbol, 0) + 1

            # Exchange distribution
            exchange_counts[alert.exchange] = exchange_counts.get(alert.exchange, 0) + 1

            # Rule distribution
            rule_counts[alert.rule_id] = rule_counts.get(alert.rule_id, 0) + 1

            # Acknowledgment tracking
            if alert.is_acknowledged:
                acknowledged_count += 1

            # Confidence tracking
            total_confidence += alert.confidence_score

        # Top rules
        top_rules = [
            {
                "rule_id": rule_id,
                "rule_name": self.rules[rule_id].name if rule_id in self.rules else "Unknown",
                "count": count,
            }
            for rule_id, count in sorted(
                rule_counts.items(), key=lambda x: x[1], reverse=True
            )[:10]
        ]

        acknowledgment_rate = (
            acknowledged_count / len(recent_alerts) if recent_alerts else 0.0
        )
        avg_confidence = total_confidence / len(recent_alerts) if recent_alerts else 0.0

        return AlertSummary(
            time_period=f"{hours} hours",
            total_alerts=len(recent_alerts),
            alerts_by_severity=severity_counts,
            alerts_by_symbol=symbol_counts,
            alerts_by_exchange=exchange_counts,
            top_rules=top_rules,
            acknowledgment_rate=acknowledgment_rate,
            avg_confidence_score=avg_confidence,
        )

    def get_metrics(self) -> AlertMetrics:
        """Get current alert engine metrics.

        Returns:
            Alert metrics
        """
        # Update real-time metrics
        self.metrics.alert_queue_size = self.alert_queue.qsize()
        self.metrics.last_updated = datetime.now(UTC)

        return self.metrics

    async def _process_alerts(self) -> None:
        """Main alert processing loop."""
        logger.info("Starting alert processing loop")

        while self._running:
            try:
                # Get alert from queue
                alert = await asyncio.wait_for(self.alert_queue.get(), timeout=1.0)

                # Process with concurrency control
                await self.processing_semaphore.acquire()
                asyncio.create_task(self._process_single_alert(alert))

            except TimeoutError:
                # No alerts, continue
                continue
            except Exception as e:
                logger.error(f"Error in alert processing loop: {e}")
                self.metrics.processing_errors += 1

    async def _process_single_alert(self, alert: Alert) -> None:
        """Process a single alert.

        Args:
            alert: Alert to process
        """
        start_time = asyncio.get_event_loop().time()

        try:
            # Store alert
            self.alerts[alert.alert_id] = alert

            # Send notifications
            results = await self.notification_manager.send_alert(alert)

            # Update alert with notification results
            alert.processed_at = datetime.now(UTC)

            # Update metrics
            self.metrics.total_alerts_generated += 1
            self.metrics.alerts_by_severity[alert.severity.value] = (
                self.metrics.alerts_by_severity.get(alert.severity.value, 0) + 1
            )
            self.metrics.alerts_by_symbol[alert.symbol] = (
                self.metrics.alerts_by_symbol.get(alert.symbol, 0) + 1
            )
            self.metrics.alerts_by_rule[alert.rule_id] = (
                self.metrics.alerts_by_rule.get(alert.rule_id, 0) + 1
            )

            # Update notification metrics
            successful_notifications = sum(1 for r in results if r.success)
            failed_notifications = len(results) - successful_notifications

            self.metrics.successful_notifications += successful_notifications
            self.metrics.failed_notifications += failed_notifications

            # Update processing time
            processing_time = (asyncio.get_event_loop().time() - start_time) * 1000
            self.processing_times.append(processing_time)
            if len(self.processing_times) > 1000:
                self.processing_times = self.processing_times[-1000:]

            self.metrics.average_processing_time_ms = sum(self.processing_times) / len(
                self.processing_times
            )

            logger.debug(f"Processed alert {alert.alert_id} in {processing_time:.2f}ms")

        except Exception as e:
            logger.error(f"Error processing alert {alert.alert_id}: {e}")
            self.metrics.processing_errors += 1

        finally:
            self.processing_semaphore.release()

    async def _cleanup_old_alerts(self) -> None:
        """Cleanup old alerts periodically."""
        while self._running:
            try:
                cutoff_time = datetime.now(UTC) - timedelta(
                    days=self.config.alert_retention_days
                )

                # Remove old alerts
                old_alert_ids = [
                    alert_id
                    for alert_id, alert in self.alerts.items()
                    if alert.timestamp < cutoff_time
                ]

                for alert_id in old_alert_ids:
                    del self.alerts[alert_id]

                if old_alert_ids:
                    logger.info(f"Cleaned up {len(old_alert_ids)} old alerts")

                # Limit total stored alerts
                if len(self.alerts) > self.config.max_stored_alerts:
                    # Remove oldest alerts
                    sorted_alerts = sorted(
                        self.alerts.items(), key=lambda x: x[1].timestamp
                    )
                    to_remove = len(self.alerts) - self.config.max_stored_alerts

                    for alert_id, _ in sorted_alerts[:to_remove]:
                        del self.alerts[alert_id]

                    logger.info(
                        f"Removed {to_remove} alerts to stay within storage limit"
                    )

                # Sleep for 1 hour
                await asyncio.sleep(3600)

            except Exception as e:
                logger.error(f"Error in cleanup task: {e}")
                await asyncio.sleep(60)  # Retry in 1 minute

    def _create_default_rules(self) -> None:
        """Create default alert rules."""

        # High confidence detection rule
        high_confidence_rule = AlertRule(
            name="High Confidence Iceberg Detection",
            description="Alert on high confidence iceberg detections",
            min_confidence=0.8,
            severity=AlertSeverity.HIGH,
            channels=["log", "console"],
            message_template="High confidence iceberg detected: {symbol} on {exchange} (confidence: {confidence:.2%}, volume: {volume})",
        )
        self.add_rule(high_confidence_rule)

        # Large volume detection rule
        large_volume_rule = AlertRule(
            name="Large Volume Iceberg Detection",
            description="Alert on large volume iceberg detections",
            min_confidence=0.6,
            min_volume=5000.0,
            severity=AlertSeverity.MEDIUM,
            channels=["log"],
            message_template="Large volume iceberg detected: {symbol} on {exchange} (volume: {volume}, confidence: {confidence:.2%})",
        )
        self.add_rule(large_volume_rule)

        # Critical detection rule
        critical_rule = AlertRule(
            name="Critical Iceberg Detection",
            description="Alert on critical iceberg patterns",
            min_confidence=0.9,
            min_volume=10000.0,
            severity=AlertSeverity.CRITICAL,
            channels=["log", "console"],
            message_template="CRITICAL: Large iceberg pattern detected on {symbol} at {exchange}",
            max_frequency_per_minute=2,
        )
        self.add_rule(critical_rule)

    def _rule_applies_to_result(self, rule: AlertRule, result: DetectionResult) -> bool:
        """Check if a rule applies to a detection result.

        Args:
            rule: Alert rule
            result: Detection result

        Returns:
            True if rule applies to result
        """
        # Check symbol filter
        if rule.symbols and result.symbol not in rule.symbols:
            return False

        # Check exchange filter
        if rule.exchanges and result.exchange not in rule.exchanges:
            return False

        return True

    def _evaluate_rule_conditions(
        self, rule: AlertRule, result: DetectionResult
    ) -> bool:
        """Evaluate if rule conditions are met for a detection result.

        Args:
            rule: Alert rule
            result: Detection result

        Returns:
            True if conditions are met
        """
        # Check if any icebergs were detected
        if not result.icebergs_detected:
            return False

        # Check confidence threshold
        max_confidence = result.max_confidence_score
        if max_confidence < rule.min_confidence:
            return False

        # Check volume threshold
        if rule.min_volume:
            max_volume = max(
                (
                    float(detection.estimated_size)
                    for detection in result.icebergs_detected
                ),
                default=0.0,
            )
            if max_volume < rule.min_volume:
                return False

        # Check detection cluster size
        if len(result.icebergs_detected) < rule.min_detection_cluster_size:
            return False

        return True

    async def _create_alert_from_rule(
        self, rule: AlertRule, result: DetectionResult
    ) -> Alert:
        """Create an alert from a rule and detection result.

        Args:
            rule: Alert rule
            result: Detection result

        Returns:
            Created alert
        """
        # Get best detection for alert details
        best_detection = max(result.icebergs_detected, key=lambda x: x.confidence_score)

        # Format message
        message = rule.message_template.format(
            symbol=result.symbol,
            exchange=result.exchange,
            confidence=best_detection.confidence_score,
            volume=float(best_detection.estimated_size),
            detections=len(result.icebergs_detected),
        )

        # Create alert
        alert = Alert(
            rule_id=rule.rule_id,
            rule_name=rule.name,
            severity=rule.severity,
            title=f"Iceberg Detection: {result.symbol}",
            message=message,
            symbol=result.symbol,
            exchange=result.exchange,
            detection_result=result,
            iceberg_detections=result.icebergs_detected,
            confidence_score=result.max_confidence_score,
            channels_notified=rule.channels.copy(),
        )

        return alert
