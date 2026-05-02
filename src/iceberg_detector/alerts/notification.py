"""Notification channels for alert delivery."""

import logging
import smtplib
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

import requests
from pydantic import BaseModel, Field

from .models import Alert, AlertChannel, AlertSeverity

logger = logging.getLogger(__name__)


def _get_detection_volume_price(detection: Any) -> tuple[float, float]:
    """Extract normalized detection volume/price across model variants."""
    volume = getattr(detection, "estimated_total_volume", None)
    if volume is None:
        volume = getattr(detection, "estimated_size", 0.0)

    price = getattr(detection, "hidden_price", None)
    if price is None:
        price = getattr(detection, "price_level", 0.0)

    return float(volume), float(price)


def _serialize_detection(detection: Any) -> dict[str, float]:
    """Serialize detection details for notification payloads."""
    volume, price = _get_detection_volume_price(detection)
    return {
        "volume": volume,
        "price": price,
        "confidence": detection.confidence_score,
    }


class NotificationConfig(BaseModel):
    """Configuration for notification channels."""

    # Email settings
    email_enabled: bool = Field(default=False)
    smtp_server: str = Field(default="smtp.gmail.com")
    smtp_port: int = Field(default=587)
    smtp_username: str = Field(default="")
    smtp_password: str = Field(default="")
    email_from: str = Field(default="")
    email_recipients: list[str] = Field(default_factory=list)

    # Webhook settings
    webhook_enabled: bool = Field(default=False)
    webhook_url: str = Field(default="")
    webhook_headers: dict[str, str] = Field(default_factory=dict)
    webhook_timeout: int = Field(default=10)

    # Slack settings
    slack_enabled: bool = Field(default=False)
    slack_webhook_url: str = Field(default="")
    slack_channel: str = Field(default="#alerts")
    slack_username: str = Field(default="Iceberg Detector")

    # Discord settings
    discord_enabled: bool = Field(default=False)
    discord_webhook_url: str = Field(default="")

    # SMS settings (placeholder for future implementation)
    sms_enabled: bool = Field(default=False)
    sms_provider: str = Field(default="twilio")
    sms_account_sid: str = Field(default="")
    sms_auth_token: str = Field(default="")
    sms_recipients: list[str] = Field(default_factory=list)


class NotificationResult(BaseModel):
    """Result of a notification attempt."""

    channel: AlertChannel = Field(..., description="Notification channel")
    success: bool = Field(..., description="Whether notification was successful")
    message: str = Field(default="", description="Result message")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    response_data: dict[str, Any] | None = Field(
        None, description="Response data from channel"
    )


class NotificationChannel(ABC):
    """Abstract base class for notification channels."""

    def __init__(self, config: NotificationConfig):
        """Initialize notification channel."""
        self.config = config

    @abstractmethod
    async def send_notification(self, alert: Alert) -> NotificationResult:
        """Send notification for an alert.

        Args:
            alert: Alert to send notification for

        Returns:
            Result of notification attempt
        """
        pass

    @abstractmethod
    def is_enabled(self) -> bool:
        """Check if this notification channel is enabled."""
        pass


class LogNotificationChannel(NotificationChannel):
    """Log-based notification channel."""

    def __init__(self, config: NotificationConfig):
        super().__init__(config)
        self.logger = logging.getLogger("iceberg_detector.alerts")

    async def send_notification(self, alert: Alert) -> NotificationResult:
        """Log the alert notification."""
        try:
            severity_emoji = alert.get_severity_emoji()
            log_message = (
                f"{severity_emoji} ICEBERG ALERT [{alert.severity.value.upper()}] "
                f"{alert.title} - {alert.get_formatted_message()}"
            )

            # Log at appropriate level based on severity
            if alert.severity.value == "critical":
                self.logger.critical(log_message)
            elif alert.severity.value == "high":
                self.logger.error(log_message)
            elif alert.severity.value == "medium":
                self.logger.warning(log_message)
            else:
                self.logger.info(log_message)

            return NotificationResult(
                channel=AlertChannel.LOG,
                success=True,
                message="Alert logged successfully",
            )

        except Exception as e:
            return NotificationResult(
                channel=AlertChannel.LOG,
                success=False,
                message=f"Failed to log alert: {str(e)}",
            )

    def is_enabled(self) -> bool:
        """Log channel is always enabled."""
        return True


class EmailNotificationChannel(NotificationChannel):
    """Email notification channel."""

    def __init__(self, config: NotificationConfig):
        super().__init__(config)

    async def send_notification(self, alert: Alert) -> NotificationResult:
        """Send email notification."""
        if not self.is_enabled():
            return NotificationResult(
                channel=AlertChannel.EMAIL,
                success=False,
                message="Email notifications not enabled",
            )

        try:
            # Create email message
            msg = MIMEMultipart()
            msg["From"] = self.config.email_from
            msg["To"] = ", ".join(self.config.email_recipients)
            msg["Subject"] = f"Iceberg Alert: {alert.title}"

            # Create email body
            body = self._create_email_body(alert)
            msg.attach(MIMEText(body, "html"))

            # Send email
            with smtplib.SMTP(self.config.smtp_server, self.config.smtp_port) as server:
                server.starttls()
                server.login(self.config.smtp_username, self.config.smtp_password)
                server.send_message(msg)

            return NotificationResult(
                channel=AlertChannel.EMAIL,
                success=True,
                message=f"Email sent to {len(self.config.email_recipients)} recipients",
            )

        except Exception as e:
            logger.error(f"Failed to send email notification: {e}")
            return NotificationResult(
                channel=AlertChannel.EMAIL,
                success=False,
                message=f"Failed to send email: {str(e)}",
            )

    def is_enabled(self) -> bool:
        """Check if email notifications are enabled."""
        return (
            self.config.email_enabled
            and self.config.smtp_username
            and self.config.smtp_password
            and self.config.email_from
            and self.config.email_recipients
        )

    def _create_email_body(self, alert: Alert) -> str:
        """Create HTML email body."""
        severity_color = {
            "low": "#28a745",
            "medium": "#ffc107",
            "high": "#fd7e14",
            "critical": "#dc3545",
        }.get(alert.severity.value, "#6c757d")

        body = f"""
        <html>
        <body>
            <h2 style="color: {severity_color};">
                {alert.get_severity_emoji()} Iceberg Detection Alert
            </h2>
            <h3>{alert.title}</h3>
            <table border="1" cellpadding="5" cellspacing="0">
                <tr><td><strong>Symbol</strong></td><td>{alert.symbol}</td></tr>
                <tr><td><strong>Exchange</strong></td><td>{alert.exchange}</td></tr>
                <tr><td><strong>Severity</strong></td><td style="color: {severity_color};">{alert.severity.value.upper()}</td></tr>
                <tr><td><strong>Confidence</strong></td><td>{alert.confidence_score:.2%}</td></tr>
                <tr><td><strong>Timestamp</strong></td><td>{alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}</td></tr>
                <tr><td><strong>Detections</strong></td><td>{len(alert.iceberg_detections)}</td></tr>
            </table>
            <h4>Message:</h4>
            <p>{alert.get_formatted_message()}</p>
            <h4>Detection Details:</h4>
            <ul>
        """

        for detection in alert.iceberg_detections[:5]:
            volume, price = _get_detection_volume_price(detection)
            body += f"""
                <li>
                    Volume: {volume:.0f},
                    Price: {price},
                    Confidence: {detection.confidence_score:.2%}
                </li>
            """

        if len(alert.iceberg_detections) > 5:
            body += (
                f"<li>... and {len(alert.iceberg_detections) - 5} more detections</li>"
            )

        body += f"""
            </ul>
            <p><small>
                This alert was generated by the Iceberg Detector system.<br>
                Alert ID: {alert.alert_id}
            </small></p>
        </body>
        </html>
        """

        return body


class WebhookNotificationChannel(NotificationChannel):
    """Generic webhook notification channel."""

    def __init__(self, config: NotificationConfig):
        super().__init__(config)

    async def send_notification(self, alert: Alert) -> NotificationResult:
        """Send webhook notification."""
        if not self.is_enabled():
            return NotificationResult(
                channel=AlertChannel.WEBHOOK,
                success=False,
                message="Webhook notifications not enabled",
            )

        try:
            # Prepare webhook payload
            payload = {
                "alert_id": alert.alert_id,
                "timestamp": alert.timestamp.isoformat(),
                "severity": alert.severity.value,
                "title": alert.title,
                "message": alert.message,
                "symbol": alert.symbol,
                "exchange": alert.exchange,
                "confidence_score": alert.confidence_score,
                "detection_count": len(alert.iceberg_detections),
                "detections": [
                    _serialize_detection(detection)
                    for detection in alert.iceberg_detections[:10]  # Limit to 10
                ],
            }

            # Send webhook
            headers = {"Content-Type": "application/json"}
            headers.update(self.config.webhook_headers)

            response = requests.post(
                self.config.webhook_url,
                json=payload,
                headers=headers,
                timeout=self.config.webhook_timeout,
            )
            response.raise_for_status()

            return NotificationResult(
                channel=AlertChannel.WEBHOOK,
                success=True,
                message=f"Webhook delivered successfully (status: {response.status_code})",
                response_data={
                    "status_code": response.status_code,
                    "response": response.text[:500],
                },
            )

        except Exception as e:
            logger.error(f"Failed to send webhook notification: {e}")
            return NotificationResult(
                channel=AlertChannel.WEBHOOK,
                success=False,
                message=f"Failed to send webhook: {str(e)}",
            )

    def is_enabled(self) -> bool:
        """Check if webhook notifications are enabled."""
        return self.config.webhook_enabled and self.config.webhook_url


class SlackNotificationChannel(NotificationChannel):
    """Slack notification channel."""

    def __init__(self, config: NotificationConfig):
        super().__init__(config)

    async def send_notification(self, alert: Alert) -> NotificationResult:
        """Send Slack notification."""
        if not self.is_enabled():
            return NotificationResult(
                channel=AlertChannel.SLACK,
                success=False,
                message="Slack notifications not enabled",
            )

        try:
            # Prepare Slack message
            color = {
                "low": "good",
                "medium": "warning",
                "high": "danger",
                "critical": "danger",
            }.get(alert.severity.value, "warning")

            payload = {
                "channel": self.config.slack_channel,
                "username": self.config.slack_username,
                "icon_emoji": alert.get_severity_emoji(),
                "attachments": [
                    {
                        "color": color,
                        "title": f"Iceberg Detection Alert - {alert.title}",
                        "text": alert.get_formatted_message(),
                        "fields": [
                            {"title": "Symbol", "value": alert.symbol, "short": True},
                            {
                                "title": "Exchange",
                                "value": alert.exchange,
                                "short": True,
                            },
                            {
                                "title": "Severity",
                                "value": alert.severity.value.upper(),
                                "short": True,
                            },
                            {
                                "title": "Confidence",
                                "value": f"{alert.confidence_score:.2%}",
                                "short": True,
                            },
                            {
                                "title": "Detections",
                                "value": str(len(alert.iceberg_detections)),
                                "short": True,
                            },
                            {
                                "title": "Timestamp",
                                "value": alert.timestamp.strftime(
                                    "%Y-%m-%d %H:%M:%S UTC"
                                ),
                                "short": True,
                            },
                        ],
                        "footer": f"Alert ID: {alert.alert_id}",
                        "ts": int(alert.timestamp.timestamp()),
                    }
                ],
            }

            # Send to Slack
            response = requests.post(
                self.config.slack_webhook_url, json=payload, timeout=10
            )
            response.raise_for_status()

            return NotificationResult(
                channel=AlertChannel.SLACK,
                success=True,
                message="Slack notification sent successfully",
            )

        except Exception as e:
            logger.error(f"Failed to send Slack notification: {e}")
            return NotificationResult(
                channel=AlertChannel.SLACK,
                success=False,
                message=f"Failed to send Slack notification: {str(e)}",
            )

    def is_enabled(self) -> bool:
        """Check if Slack notifications are enabled."""
        return self.config.slack_enabled and self.config.slack_webhook_url


class DiscordNotificationChannel(NotificationChannel):
    """Discord notification channel."""

    def __init__(self, config: NotificationConfig):
        super().__init__(config)

    async def send_notification(self, alert: Alert) -> NotificationResult:
        """Send Discord notification."""
        if not self.is_enabled():
            return NotificationResult(
                channel=AlertChannel.DISCORD,
                success=False,
                message="Discord notifications not enabled",
            )

        try:
            # Prepare Discord embed
            color_map = {
                "low": 0x28A745,  # Green
                "medium": 0xFFC107,  # Yellow
                "high": 0xFD7E14,  # Orange
                "critical": 0xDC3545,  # Red
            }

            embed = {
                "title": f"{alert.get_severity_emoji()} Iceberg Detection Alert",
                "description": alert.title,
                "color": color_map.get(alert.severity.value, 0x6C757D),
                "fields": [
                    {"name": "Symbol", "value": alert.symbol, "inline": True},
                    {"name": "Exchange", "value": alert.exchange, "inline": True},
                    {
                        "name": "Severity",
                        "value": alert.severity.value.upper(),
                        "inline": True,
                    },
                    {
                        "name": "Confidence",
                        "value": f"{alert.confidence_score:.2%}",
                        "inline": True,
                    },
                    {
                        "name": "Detections",
                        "value": str(len(alert.iceberg_detections)),
                        "inline": True,
                    },
                    {
                        "name": "Message",
                        "value": alert.get_formatted_message()[:1024],
                        "inline": False,
                    },
                ],
                "footer": {"text": f"Alert ID: {alert.alert_id}"},
                "timestamp": alert.timestamp.isoformat(),
            }

            payload = {"embeds": [embed]}

            # Send to Discord
            response = requests.post(
                self.config.discord_webhook_url, json=payload, timeout=10
            )
            response.raise_for_status()

            return NotificationResult(
                channel=AlertChannel.DISCORD,
                success=True,
                message="Discord notification sent successfully",
            )

        except Exception as e:
            logger.error(f"Failed to send Discord notification: {e}")
            return NotificationResult(
                channel=AlertChannel.DISCORD,
                success=False,
                message=f"Failed to send Discord notification: {str(e)}",
            )

    def is_enabled(self) -> bool:
        """Check if Discord notifications are enabled."""
        return self.config.discord_enabled and self.config.discord_webhook_url


class ConsoleNotificationChannel(NotificationChannel):
    """Console notification channel for debugging."""

    def __init__(self, config: NotificationConfig):
        super().__init__(config)

    async def send_notification(self, alert: Alert) -> NotificationResult:
        """Print alert to console."""
        try:
            print(f"\n{'='*60}")
            print(
                f"{alert.get_severity_emoji()} ICEBERG ALERT [{alert.severity.value.upper()}]"
            )
            print(f"{'='*60}")
            print(f"Title: {alert.title}")
            print(f"Symbol: {alert.symbol} | Exchange: {alert.exchange}")
            print(f"Confidence: {alert.confidence_score:.2%}")
            print(f"Timestamp: {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}")
            print(f"Detections: {len(alert.iceberg_detections)}")
            print(f"\nMessage:\n{alert.get_formatted_message()}")
            print(f"\nAlert ID: {alert.alert_id}")
            print(f"{'='*60}\n")

            return NotificationResult(
                channel=AlertChannel.CONSOLE,
                success=True,
                message="Alert printed to console",
            )

        except Exception as e:
            return NotificationResult(
                channel=AlertChannel.CONSOLE,
                success=False,
                message=f"Failed to print alert: {str(e)}",
            )

    def is_enabled(self) -> bool:
        """Console channel is always enabled."""
        return True


class NotificationManager:
    """Manager for coordinating alert notifications across channels."""

    def __init__(self, config: NotificationConfig):
        """Initialize notification manager."""
        self.config = config
        self.channels = self._initialize_channels()

    def _initialize_channels(self) -> dict[AlertChannel, NotificationChannel]:
        """Initialize notification channels."""
        channels = {}

        channels[AlertChannel.LOG] = LogNotificationChannel(self.config)
        channels[AlertChannel.EMAIL] = EmailNotificationChannel(self.config)
        channels[AlertChannel.WEBHOOK] = WebhookNotificationChannel(self.config)
        channels[AlertChannel.SLACK] = SlackNotificationChannel(self.config)
        channels[AlertChannel.DISCORD] = DiscordNotificationChannel(self.config)
        channels[AlertChannel.CONSOLE] = ConsoleNotificationChannel(self.config)

        return channels

    async def send_alert(
        self, alert: Alert, channels: list[AlertChannel] | None = None
    ) -> list[NotificationResult]:
        """Send alert through specified channels.

        Args:
            alert: Alert to send
            channels: Channels to use (defaults to alert's configured channels)

        Returns:
            List of notification results
        """
        target_channels = channels or alert.channels_notified or [AlertChannel.LOG]
        results = []

        for channel in target_channels:
            if channel in self.channels:
                notification_channel = self.channels[channel]
                if notification_channel.is_enabled():
                    try:
                        result = await notification_channel.send_notification(alert)
                        results.append(result)

                        # Update alert with notification status
                        alert.notification_status[channel] = (
                            "success" if result.success else "failed"
                        )
                        if result.success and channel not in alert.channels_notified:
                            alert.channels_notified.append(channel)

                    except Exception as e:
                        logger.error(f"Error sending notification via {channel}: {e}")
                        results.append(
                            NotificationResult(
                                channel=channel,
                                success=False,
                                message=f"Exception: {str(e)}",
                            )
                        )
                        alert.notification_status[channel] = "error"

                else:
                    logger.debug(f"Channel {channel} is not enabled, skipping")
                    results.append(
                        NotificationResult(
                            channel=channel,
                            success=False,
                            message="Channel not enabled",
                        )
                    )
                    alert.notification_status[channel] = "disabled"

            else:
                logger.warning(f"Unknown notification channel: {channel}")

        return results

    def get_enabled_channels(self) -> list[AlertChannel]:
        """Get list of enabled notification channels."""
        enabled = []
        for channel, notification_channel in self.channels.items():
            if notification_channel.is_enabled():
                enabled.append(channel)
        return enabled

    async def test_channel(self, channel: AlertChannel) -> NotificationResult:
        """Test a notification channel with a dummy alert.

        Args:
            channel: Channel to test

        Returns:
            Test notification result
        """
        if channel not in self.channels:
            return NotificationResult(
                channel=channel, success=False, message="Unknown channel"
            )

        # Create test alert
        from ..models.detection import (
            BookSide,
            DetectionConfidence,
            DetectionEvent,
            DetectionMethod,
            DetectionResult,
            IcebergPattern,
        )

        test_detection = DetectionEvent(
            detection_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="test-exchange",
            method=DetectionMethod.RULE_BASED,
            confidence=DetectionConfidence.HIGH,
            confidence_score=0.85,
            side=BookSide.BID,
            estimated_size=1000.0,
            visible_size=100.0,
            price_level=50000.0,
            patterns=[IcebergPattern.VOLUME_CLUSTERING],
            pattern_scores={"volume_clustering": 0.85},
            market_context={"spread": 0.5},
            supporting_features={"volume_clustering": 0.85},
            model_outputs={"score": 0.85},
        )

        test_result = DetectionResult(
            analysis_id="test",
            timestamp=datetime.now(UTC),
            symbol="BTCUSD",
            exchange="test-exchange",
            icebergs_detected=[test_detection],
            detection_count=1,
            analysis_window_seconds=60,
            orderbook_updates_analyzed=100,
            trades_analyzed=50,
            feature_summary={"test_feature": 0.5},
            feature_count=1,
            processing_time_ms=10.0,
            memory_usage_mb=1.0,
        )

        test_alert = Alert(
            rule_id="test-rule",
            rule_name="Test Rule",
            severity=AlertSeverity.LOW,
            title="Test Alert",
            message="This is a test alert to verify notification channel configuration.",
            symbol="BTCUSD",
            exchange="test-exchange",
            detection_result=test_result,
            iceberg_detections=[test_detection],
            confidence_score=0.85,
        )

        return await self.channels[channel].send_notification(test_alert)


# Backward compatibility alias for legacy import paths.
AlertManager = NotificationManager
