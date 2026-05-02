"""
Watchlist manager for symbol monitoring and alerts.

Integrates with the alert engine to provide per-symbol
detection notifications and statistics tracking.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, UTC, timedelta
from pathlib import Path
from typing import Callable, Optional

from .models import Watchlist, WatchlistSymbol, AlertType
from ..models.detection import DetectionResult

logger = logging.getLogger(__name__)


# Type alias for notification callbacks
NotificationCallback = Callable[[WatchlistSymbol, DetectionResult], None]


class WatchlistManager:
    """
    Manages symbol watchlists with detection tracking and alert routing.
    
    Features:
    - Watchlist persistence to JSON file
    - Per-symbol detection counting
    - Alert threshold filtering
    - Notification grouping to prevent alert fatigue
    """
    
    def __init__(
        self,
        storage_path: Optional[Path] = None,
        watchlist: Optional[Watchlist] = None,
    ) -> None:
        """
        Initialize watchlist manager.
        
        Args:
            storage_path: Path to persist watchlist JSON
            watchlist: Pre-configured watchlist (optional)
        """
        self._storage_path = storage_path
        self._watchlist = watchlist or self._load_or_create()
        self._notification_callbacks: list[NotificationCallback] = []
        
        # Track recent notifications for grouping
        self._recent_notifications: dict[str, datetime] = {}
    
    @property
    def watchlist(self) -> Watchlist:
        """Get the current watchlist."""
        return self._watchlist
    
    def _load_or_create(self) -> Watchlist:
        """Load watchlist from storage or create new one."""
        if self._storage_path and self._storage_path.exists():
            try:
                with open(self._storage_path) as f:
                    data = json.load(f)
                return Watchlist.from_export_dict(data)
            except Exception as e:
                logger.warning(f"Failed to load watchlist: {e}")
        return Watchlist()
    
    def save(self) -> bool:
        """
        Persist watchlist to storage.
        
        Returns:
            True if saved successfully
        """
        if not self._storage_path:
            logger.debug("No storage path configured, skipping save")
            return False
            
        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._storage_path, "w") as f:
                json.dump(self._watchlist.to_export_dict(), f, indent=2)
            logger.info(f"Watchlist saved to {self._storage_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save watchlist: {e}")
            return False
    
    def add_symbol(
        self,
        symbol: str,
        exchange: str,
        display_name: Optional[str] = None,
        alerts_enabled: bool = True,
        min_confidence: float = 0.7,
    ) -> tuple[bool, str]:
        """
        Add a symbol to the watchlist.
        
        Returns:
            Tuple of (success, message)
        """
        if len(self._watchlist.symbols) >= self._watchlist.max_symbols:
            return False, f"Watchlist is full (max {self._watchlist.max_symbols} symbols)"
        
        ws = WatchlistSymbol(
            symbol=symbol.upper(),
            exchange=exchange.lower(),
            display_name=display_name,
            alerts_enabled=alerts_enabled,
            min_confidence_threshold=min_confidence,
        )
        
        if self._watchlist.add_symbol(ws):
            self.save()
            return True, f"Added {ws.unique_key()} to watchlist"
        return False, f"{ws.unique_key()} is already in watchlist"
    
    def remove_symbol(self, exchange: str, symbol: str) -> tuple[bool, str]:
        """
        Remove a symbol from the watchlist.
        
        Returns:
            Tuple of (success, message)
        """
        unique_key = f"{exchange.lower()}:{symbol.upper()}"
        if self._watchlist.remove_symbol(unique_key):
            self.save()
            return True, f"Removed {unique_key} from watchlist"
        return False, f"{unique_key} not found in watchlist"
    
    def update_symbol_alerts(
        self,
        exchange: str,
        symbol: str,
        enabled: Optional[bool] = None,
        min_confidence: Optional[float] = None,
        alert_types: Optional[list[AlertType]] = None,
    ) -> tuple[bool, str]:
        """
        Update alert configuration for a symbol.
        
        Returns:
            Tuple of (success, message)
        """
        unique_key = f"{exchange.lower()}:{symbol.upper()}"
        ws = self._watchlist.get_symbol(unique_key)
        
        if not ws:
            return False, f"{unique_key} not found in watchlist"
        
        if enabled is not None:
            ws.alerts_enabled = enabled
        if min_confidence is not None:
            ws.min_confidence_threshold = min_confidence
        if alert_types is not None:
            ws.alert_types = alert_types
            
        self._watchlist.updated_at = datetime.now(UTC)
        self.save()
        return True, f"Updated alerts for {unique_key}"
    
    def reorder_symbol(
        self,
        exchange: str,
        symbol: str,
        new_index: int,
    ) -> tuple[bool, str]:
        """
        Move a symbol to a new position.
        
        Returns:
            Tuple of (success, message)
        """
        unique_key = f"{exchange.lower()}:{symbol.upper()}"
        if self._watchlist.reorder(unique_key, new_index):
            self.save()
            return True, f"Moved {unique_key} to position {new_index}"
        return False, f"Failed to reorder {unique_key}"
    
    def on_detection(
        self,
        callback: NotificationCallback,
    ) -> None:
        """Register a callback for detection notifications."""
        self._notification_callbacks.append(callback)
    
    def process_detection(
        self,
        result: DetectionResult,
    ) -> Optional[WatchlistSymbol]:
        """
        Process a detection result for watchlist symbols.
        
        Updates statistics and triggers notifications if:
        - Symbol is in watchlist
        - Alerts are enabled for the symbol
        - Confidence meets threshold
        - Not within notification grouping window
        
        Returns:
            The matched symbol if found and alerted, None otherwise
        """
        # Build unique key from detection result
        exchange = getattr(result, "exchange", "unknown").lower()
        symbol = getattr(result, "symbol", "").upper()
        unique_key = f"{exchange}:{symbol}"
        
        ws = self._watchlist.get_symbol(unique_key)
        if not ws:
            return None
        
        # Always update statistics
        confidence = getattr(result, "confidence", 0.0)
        price = getattr(result, "price_level", None)
        ws.increment_detection(confidence, price)
        
        # Check if we should alert
        if not ws.alerts_enabled:
            return None
            
        if confidence < ws.min_confidence_threshold:
            logger.debug(
                f"Detection below threshold for {unique_key}: "
                f"{confidence:.2f} < {ws.min_confidence_threshold:.2f}"
            )
            return None
        
        # Check notification grouping
        if self._is_within_grouping_window(unique_key):
            logger.debug(f"Notification grouped for {unique_key}")
            return None
        
        # Trigger notifications
        self._recent_notifications[unique_key] = datetime.now(UTC)
        
        for callback in self._notification_callbacks:
            try:
                callback(ws, result)
            except Exception as e:
                logger.error(f"Notification callback error: {e}")
        
        return ws
    
    def _is_within_grouping_window(self, unique_key: str) -> bool:
        """Check if a symbol is within the notification grouping window."""
        last_notification = self._recent_notifications.get(unique_key)
        if not last_notification:
            return False
            
        window = timedelta(seconds=self._watchlist.notification_grouping_seconds)
        return datetime.now(UTC) - last_notification < window
    
    def get_symbols_list(self) -> list[dict]:
        """Get list of watchlist symbols for display."""
        return [
            {
                "symbol": s.symbol,
                "exchange": s.exchange,
                "display_name": s.display_name or s.symbol,
                "unique_key": s.unique_key(),
                "alerts_enabled": s.alerts_enabled,
                "min_confidence": s.min_confidence_threshold,
                "detection_count_24h": s.detection_count_24h,
                "detection_count_session": s.detection_count_session,
                "last_detection": s.last_detection.isoformat() if s.last_detection else None,
                "last_confidence": s.last_detection_confidence,
                "order_index": s.order_index,
            }
            for s in sorted(self._watchlist.symbols, key=lambda x: x.order_index)
        ]
    
    def export_json(self) -> str:
        """Export watchlist as JSON string."""
        return json.dumps(self._watchlist.to_export_dict(), indent=2)
    
    def import_json(self, json_str: str) -> tuple[bool, str]:
        """
        Import watchlist from JSON string.
        
        Returns:
            Tuple of (success, message)
        """
        try:
            data = json.loads(json_str)
            self._watchlist = Watchlist.from_export_dict(data)
            self.save()
            return True, f"Imported watchlist with {len(self._watchlist.symbols)} symbols"
        except json.JSONDecodeError as e:
            return False, f"Invalid JSON: {e}"
        except Exception as e:
            return False, f"Import failed: {e}"
    
    def reset_24h_counts(self) -> None:
        """Reset 24-hour detection counts for all symbols."""
        for s in self._watchlist.symbols:
            s.detection_count_24h = 0
        self.save()
    
    def reset_session_counts(self) -> None:
        """Reset session detection counts for all symbols."""
        self._watchlist.reset_session_counts()
