"""Alert throttling and rate limiting functionality."""

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from .models import Alert, AlertRule, AlertSeverity

logger = logging.getLogger(__name__)


class ThrottlingPolicy(BaseModel):
    """Policy for alert throttling."""

    # Rate limiting
    max_alerts_per_minute: int = Field(
        default=10, description="Maximum alerts per minute globally"
    )
    max_alerts_per_rule_per_minute: int = Field(
        default=5, description="Maximum alerts per rule per minute"
    )
    max_alerts_per_symbol_per_minute: int = Field(
        default=3, description="Maximum alerts per symbol per minute"
    )

    # Burst protection
    enable_burst_protection: bool = Field(
        default=True, description="Enable burst protection"
    )
    burst_window_seconds: int = Field(default=60, description="Burst detection window")
    burst_threshold: int = Field(
        default=5, description="Number of alerts to trigger burst protection"
    )
    burst_cooldown_seconds: int = Field(
        default=300, description="Cooldown period after burst"
    )

    # Duplicate suppression
    enable_duplicate_suppression: bool = Field(
        default=False, description="Suppress duplicate alerts"
    )
    duplicate_window_seconds: int = Field(
        default=300, description="Window for duplicate detection"
    )
    duplicate_similarity_threshold: float = Field(
        default=0.8, description="Similarity threshold for duplicates"
    )

    # Severity-based throttling
    severity_multipliers: dict[str, float] = Field(
        default={"low": 0.5, "medium": 1.0, "high": 2.0, "critical": 5.0},
        description="Rate multipliers by severity",
    )

    # Time-based throttling
    quiet_hours_enabled: bool = Field(default=False, description="Enable quiet hours")
    quiet_hours_start: str = Field(
        default="22:00", description="Quiet hours start time (HH:MM)"
    )
    quiet_hours_end: str = Field(
        default="08:00", description="Quiet hours end time (HH:MM)"
    )
    quiet_hours_multiplier: float = Field(
        default=0.1, description="Rate multiplier during quiet hours"
    )

    # Exponential backoff
    enable_exponential_backoff: bool = Field(
        default=True, description="Enable exponential backoff"
    )
    backoff_base_seconds: int = Field(
        default=60, description="Base backoff time in seconds"
    )
    backoff_multiplier: float = Field(default=2.0, description="Backoff multiplier")
    backoff_max_seconds: int = Field(default=3600, description="Maximum backoff time")


@dataclass
class ThrottleState:
    """State information for throttling decisions."""

    last_alert_time: float
    alert_count: int
    burst_detected: bool
    burst_start_time: float | None
    backoff_level: int
    suppressed_count: int


class AlertThrottler:
    """Manages alert throttling and rate limiting."""

    def __init__(self, policy: ThrottlingPolicy | None = None):
        """Initialize alert throttler.

        Args:
            policy: Throttling policy configuration
        """
        self.policy = policy or ThrottlingPolicy()

        # Rate limiting tracking
        self.global_alert_times: deque = deque(maxlen=1000)
        self.rule_alert_times: dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        self.symbol_alert_times: dict[str, deque] = defaultdict(
            lambda: deque(maxlen=100)
        )

        # Throttle states
        self.rule_states: dict[str, ThrottleState] = {}
        self.symbol_states: dict[str, ThrottleState] = {}

        # Duplicate tracking
        self.recent_alerts: deque = deque(maxlen=1000)

        # Burst detection
        self.burst_windows: dict[str, list[float]] = defaultdict(list)
        self.suppressed_rules: set[str] = set()

        logger.info(f"Initialized alert throttler with policy: {policy}")

    def should_allow_alert(self, alert: Alert, rule: AlertRule) -> tuple[bool, str]:
        """Determine if an alert should be allowed.

        Args:
            alert: Alert to evaluate
            rule: Rule that generated the alert

        Returns:
            Tuple of (should_allow, reason)
        """
        current_time = time.time()

        # Check quiet hours
        if self._is_quiet_hours():
            quiet_allowed = self._check_quiet_hours_rate(alert, rule, current_time)
            if not quiet_allowed:
                return False, "Suppressed due to quiet hours rate limiting"

        # Check global rate limit
        if not self._check_global_rate_limit(current_time):
            return False, "Global rate limit exceeded"

        # Check rule-specific rate limit
        if not self._check_rule_rate_limit(rule.rule_id, current_time):
            return False, f"Rate limit exceeded for rule {rule.name}"

        # Check symbol-specific rate limit
        if not self._check_symbol_rate_limit(alert.symbol, current_time):
            return False, f"Rate limit exceeded for symbol {alert.symbol}"

        # Check for burst conditions
        if self._is_burst_detected(rule.rule_id, current_time):
            return False, f"Burst protection active for rule {rule.name}"

        # Check for duplicates
        if self._is_duplicate_alert(alert):
            return False, "Duplicate alert suppressed"

        # Check exponential backoff
        if self._is_in_backoff(rule.rule_id, current_time):
            return False, f"Rule {rule.name} is in exponential backoff period"

        return True, "Alert allowed"

    def record_alert(self, alert: Alert, rule: AlertRule) -> None:
        """Record that an alert was sent.

        Args:
            alert: Alert that was sent
            rule: Rule that generated the alert
        """
        current_time = time.time()

        # Record in rate limiting structures
        self.global_alert_times.append(current_time)
        self.rule_alert_times[rule.rule_id].append(current_time)
        self.symbol_alert_times[alert.symbol].append(current_time)

        # Update throttle states
        self._update_rule_state(rule.rule_id, current_time)
        self._update_symbol_state(alert.symbol, current_time)

        # Record for duplicate detection
        alert_signature = self._create_alert_signature(alert)
        self.recent_alerts.append((current_time, alert_signature))

        # Update burst tracking
        self._update_burst_tracking(rule.rule_id, current_time)

        logger.debug(f"Recorded alert for rule {rule.name}, symbol {alert.symbol}")

    def record_suppressed_alert(
        self, alert: Alert, rule: AlertRule, reason: str
    ) -> None:
        """Record that an alert was suppressed.

        Args:
            alert: Alert that was suppressed
            rule: Rule that generated the alert
            reason: Reason for suppression
        """
        # Update suppression counters
        if rule.rule_id in self.rule_states:
            self.rule_states[rule.rule_id].suppressed_count += 1
        else:
            self.rule_states[rule.rule_id] = ThrottleState(
                last_alert_time=time.time(),
                alert_count=0,
                burst_detected=False,
                burst_start_time=None,
                backoff_level=0,
                suppressed_count=1,
            )

        logger.debug(f"Suppressed alert for rule {rule.name}: {reason}")

    def get_throttle_statistics(self) -> dict[str, any]:
        """Get throttling statistics.

        Returns:
            Dictionary of throttling statistics
        """
        current_time = time.time()

        # Calculate recent rates
        minute_ago = current_time - 60
        global_recent = sum(1 for t in self.global_alert_times if t > minute_ago)

        # Rule statistics
        rule_stats = {}
        for rule_id, times in self.rule_alert_times.items():
            recent_count = sum(1 for t in times if t > minute_ago)
            state = self.rule_states.get(
                rule_id, ThrottleState(0, 0, False, None, 0, 0)
            )

            rule_stats[rule_id] = {
                "recent_alerts_per_minute": recent_count,
                "total_alerts": len(times),
                "suppressed_count": state.suppressed_count,
                "is_in_burst": state.burst_detected,
                "backoff_level": state.backoff_level,
            }

        # Symbol statistics
        symbol_stats = {}
        for symbol, times in self.symbol_alert_times.items():
            recent_count = sum(1 for t in times if t > minute_ago)
            symbol_stats[symbol] = {
                "recent_alerts_per_minute": recent_count,
                "total_alerts": len(times),
            }

        return {
            "global_alerts_per_minute": global_recent,
            "total_global_alerts": len(self.global_alert_times),
            "rules": rule_stats,
            "symbols": symbol_stats,
            "suppressed_rules": list(self.suppressed_rules),
            "is_quiet_hours": self._is_quiet_hours(),
            "policy": self.policy.dict(),
        }

    def reset_throttling(self, rule_id: str | None = None) -> None:
        """Reset throttling state.

        Args:
            rule_id: Specific rule to reset, or None for global reset
        """
        if rule_id:
            # Reset specific rule
            if rule_id in self.rule_states:
                del self.rule_states[rule_id]
            if rule_id in self.rule_alert_times:
                self.rule_alert_times[rule_id].clear()
            if rule_id in self.burst_windows:
                del self.burst_windows[rule_id]
            self.recent_alerts = deque(
                [
                    (timestamp, signature)
                    for timestamp, signature in self.recent_alerts
                    if signature.split(":")[2] != rule_id
                ],
                maxlen=self.recent_alerts.maxlen,
            )
            self.suppressed_rules.discard(rule_id)
            logger.info(f"Reset throttling for rule {rule_id}")
        else:
            # Global reset
            self.global_alert_times.clear()
            self.rule_alert_times.clear()
            self.symbol_alert_times.clear()
            self.rule_states.clear()
            self.symbol_states.clear()
            self.recent_alerts.clear()
            self.burst_windows.clear()
            self.suppressed_rules.clear()
            logger.info("Reset all throttling state")

    def _check_global_rate_limit(self, current_time: float) -> bool:
        """Check global rate limit."""
        minute_ago = current_time - 60
        recent_count = sum(1 for t in self.global_alert_times if t > minute_ago)
        return recent_count < self.policy.max_alerts_per_minute

    def _check_rule_rate_limit(self, rule_id: str, current_time: float) -> bool:
        """Check rule-specific rate limit."""
        minute_ago = current_time - 60
        rule_times = self.rule_alert_times[rule_id]
        recent_count = sum(1 for t in rule_times if t > minute_ago)
        return recent_count < self.policy.max_alerts_per_rule_per_minute

    def _check_symbol_rate_limit(self, symbol: str, current_time: float) -> bool:
        """Check symbol-specific rate limit."""
        minute_ago = current_time - 60
        symbol_times = self.symbol_alert_times[symbol]
        recent_count = sum(1 for t in symbol_times if t > minute_ago)
        return recent_count < self.policy.max_alerts_per_symbol_per_minute

    def _is_burst_detected(self, rule_id: str, current_time: float) -> bool:
        """Check if burst conditions are detected."""
        if not self.policy.enable_burst_protection:
            return False

        # Check if rule is in cooldown
        if rule_id in self.suppressed_rules:
            state = self.rule_states.get(rule_id)
            if state and state.burst_start_time:
                if (
                    current_time - state.burst_start_time
                    < self.policy.burst_cooldown_seconds
                ):
                    return True
                else:
                    # Cooldown expired
                    self.suppressed_rules.discard(rule_id)
                    state.burst_detected = False
                    state.burst_start_time = None

        # Check for new burst
        window_start = current_time - self.policy.burst_window_seconds
        rule_times = self.rule_alert_times[rule_id]
        recent_count = sum(1 for t in rule_times if t > window_start)

        if recent_count >= self.policy.burst_threshold:
            # Burst detected
            self.suppressed_rules.add(rule_id)
            state = self.rule_states.setdefault(
                rule_id, ThrottleState(current_time, 0, False, None, 0, 0)
            )
            state.burst_detected = True
            state.burst_start_time = current_time
            logger.warning(f"Burst detected for rule {rule_id}, entering cooldown")
            return True

        return False

    def _is_duplicate_alert(self, alert: Alert) -> bool:
        """Check if alert is a duplicate."""
        if not self.policy.enable_duplicate_suppression:
            return False

        current_time = time.time()
        window_start = current_time - self.policy.duplicate_window_seconds
        alert_signature = self._create_alert_signature(alert)

        # Check against recent alerts
        for timestamp, signature in self.recent_alerts:
            if timestamp < window_start:
                continue

            similarity = self._calculate_signature_similarity(
                alert_signature, signature
            )
            if similarity >= self.policy.duplicate_similarity_threshold:
                return True

        return False

    def _is_in_backoff(self, rule_id: str, current_time: float) -> bool:
        """Check if rule is in exponential backoff."""
        if not self.policy.enable_exponential_backoff:
            return False

        state = self.rule_states.get(rule_id)
        if not state or state.backoff_level == 0:
            return False

        backoff_time = min(
            self.policy.backoff_base_seconds
            * (self.policy.backoff_multiplier**state.backoff_level),
            self.policy.backoff_max_seconds,
        )

        return current_time - state.last_alert_time < backoff_time

    def _is_quiet_hours(self) -> bool:
        """Check if currently in quiet hours."""
        if not self.policy.quiet_hours_enabled:
            return False

        now = datetime.now(UTC)
        current_time = now.strftime("%H:%M")

        start_time = self.policy.quiet_hours_start
        end_time = self.policy.quiet_hours_end

        if start_time <= end_time:
            # Same day quiet hours
            return start_time <= current_time <= end_time
        else:
            # Quiet hours span midnight
            return current_time >= start_time or current_time <= end_time

    def _check_quiet_hours_rate(
        self, alert: Alert, rule: AlertRule, current_time: float
    ) -> bool:
        """Check rate limits during quiet hours."""
        if not self._is_quiet_hours():
            return True

        # Apply reduced rate limits
        multiplier = self.policy.quiet_hours_multiplier
        severity_multiplier = self.policy.severity_multipliers.get(
            alert.severity.value, 1.0
        )

        # Only allow high/critical severity alerts during quiet hours
        if alert.severity in [AlertSeverity.LOW, AlertSeverity.MEDIUM]:
            return False

        # Check reduced rate limits for high/critical alerts
        adjusted_limit = max(
            1,
            int(
                self.policy.max_alerts_per_rule_per_minute
                * multiplier
                * severity_multiplier
            ),
        )

        minute_ago = current_time - 60
        rule_times = self.rule_alert_times[rule.rule_id]
        recent_count = sum(1 for t in rule_times if t > minute_ago)

        return recent_count < adjusted_limit

    def _update_rule_state(self, rule_id: str, current_time: float) -> None:
        """Update rule throttle state."""
        state = self.rule_states.setdefault(
            rule_id, ThrottleState(current_time, 0, False, None, 0, 0)
        )

        state.last_alert_time = current_time
        state.alert_count += 1

        # Reset backoff if alert was successful
        state.backoff_level = 0

    def _update_symbol_state(self, symbol: str, current_time: float) -> None:
        """Update symbol throttle state."""
        state = self.symbol_states.setdefault(
            symbol, ThrottleState(current_time, 0, False, None, 0, 0)
        )

        state.last_alert_time = current_time
        state.alert_count += 1

    def _update_burst_tracking(self, rule_id: str, current_time: float) -> None:
        """Update burst tracking for rule."""
        # Clean old entries
        window_start = current_time - self.policy.burst_window_seconds
        burst_times = self.burst_windows[rule_id]
        self.burst_windows[rule_id] = [t for t in burst_times if t > window_start]

        # Add current alert
        self.burst_windows[rule_id].append(current_time)

    def _create_alert_signature(self, alert: Alert) -> str:
        """Create signature for duplicate detection."""
        # Create signature based on key alert properties
        return f"{alert.symbol}:{alert.exchange}:{alert.rule_id}:{alert.severity.value}"

    def _calculate_signature_similarity(self, sig1: str, sig2: str) -> float:
        """Calculate similarity between alert signatures."""
        # Simple exact match for now - could be enhanced with fuzzy matching
        return 1.0 if sig1 == sig2 else 0.0
