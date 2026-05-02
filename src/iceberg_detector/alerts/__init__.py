"""Alert generation and notification system for iceberg detection.

This module provides a comprehensive alerting system that monitors iceberg
detection results and generates notifications through various channels when
significant patterns are detected.
"""

from .alert_engine import AlertConfig, AlertEngine
from .models import Alert, AlertChannel, AlertRule, AlertSeverity
from .notification import AlertManager, NotificationChannel, NotificationManager
from .throttling import AlertThrottler, ThrottlingPolicy

__all__ = [
    "AlertEngine",
    "AlertConfig",
    "Alert",
    "AlertSeverity",
    "AlertChannel",
    "AlertRule",
    "NotificationManager",
    "AlertManager",
    "NotificationChannel",
    "AlertThrottler",
    "ThrottlingPolicy",
]
