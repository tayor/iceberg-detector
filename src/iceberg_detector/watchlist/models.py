"""
Watchlist data models for symbol monitoring.

Provides dataclasses and Pydantic models for:
- Watchlist symbols with per-symbol configuration
- Alert preferences and thresholds
- Detection statistics
"""

from __future__ import annotations

from datetime import datetime, UTC
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class AlertType(str, Enum):
    """Types of alerts for watchlist symbols."""
    
    BROWSER = "browser"
    SOUND = "sound"
    DESKTOP = "desktop"
    

class WatchlistSymbol(BaseModel):
    """A symbol in the watchlist with its configuration."""
    
    symbol: str = Field(description="Trading symbol (e.g., BTC-USDT)")
    exchange: str = Field(description="Exchange name (e.g., binance, coinbase)")
    display_name: Optional[str] = Field(default=None, description="Custom display name")
    
    # Alert configuration
    alerts_enabled: bool = Field(default=True, description="Enable alerts for this symbol")
    alert_types: list[AlertType] = Field(
        default_factory=lambda: [AlertType.BROWSER],
        description="Types of alerts enabled",
    )
    min_confidence_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for alerts (0-1)",
    )
    
    # Statistics
    detection_count_24h: int = Field(default=0, description="Detections in last 24 hours")
    detection_count_session: int = Field(default=0, description="Detections this session")
    last_detection: Optional[datetime] = Field(default=None, description="Timestamp of last detection")
    last_detection_confidence: Optional[float] = Field(default=None)
    last_detection_price: Optional[float] = Field(default=None)
    
    # Ordering
    order_index: int = Field(default=0, description="Display order in watchlist")
    added_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    
    def unique_key(self) -> str:
        """Get unique key for this symbol (exchange:symbol)."""
        return f"{self.exchange.lower()}:{self.symbol.upper()}"
    
    def increment_detection(
        self,
        confidence: float,
        price: Optional[float] = None,
    ) -> None:
        """Record a new detection."""
        self.detection_count_24h += 1
        self.detection_count_session += 1
        self.last_detection = datetime.now(UTC)
        self.last_detection_confidence = confidence
        self.last_detection_price = price


class Watchlist(BaseModel):
    """User's symbol watchlist."""
    
    name: str = Field(default="Default", description="Watchlist name")
    symbols: list[WatchlistSymbol] = Field(default_factory=list)
    max_symbols: int = Field(default=20, ge=1, le=100)
    
    # Global settings
    sound_enabled: bool = Field(default=True, description="Enable sound alerts globally")
    browser_notifications_enabled: bool = Field(default=True)
    notification_grouping_seconds: int = Field(
        default=30,
        ge=1,
        description="Group notifications within this window to avoid alert fatigue",
    )
    
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    
    def add_symbol(self, symbol: WatchlistSymbol) -> bool:
        """
        Add a symbol to the watchlist.
        
        Returns:
            True if added, False if at capacity or already exists
        """
        if len(self.symbols) >= self.max_symbols:
            return False
            
        # Check for duplicates
        if any(s.unique_key() == symbol.unique_key() for s in self.symbols):
            return False
            
        symbol.order_index = len(self.symbols)
        self.symbols.append(symbol)
        self.updated_at = datetime.now(UTC)
        return True
    
    def remove_symbol(self, unique_key: str) -> bool:
        """
        Remove a symbol by its unique key.
        
        Returns:
            True if removed, False if not found
        """
        for i, s in enumerate(self.symbols):
            if s.unique_key() == unique_key:
                self.symbols.pop(i)
                # Reindex remaining symbols
                for j, remaining in enumerate(self.symbols):
                    remaining.order_index = j
                self.updated_at = datetime.now(UTC)
                return True
        return False
    
    def get_symbol(self, unique_key: str) -> Optional[WatchlistSymbol]:
        """Get a symbol by its unique key."""
        for s in self.symbols:
            if s.unique_key() == unique_key:
                return s
        return None
    
    def reorder(self, unique_key: str, new_index: int) -> bool:
        """
        Move a symbol to a new position.
        
        Returns:
            True if reordered, False if symbol not found or invalid index
        """
        if new_index < 0 or new_index >= len(self.symbols):
            return False
            
        # Find and remove the symbol
        symbol = None
        old_index = -1
        for i, s in enumerate(self.symbols):
            if s.unique_key() == unique_key:
                symbol = s
                old_index = i
                break
                
        if symbol is None:
            return False
            
        self.symbols.pop(old_index)
        self.symbols.insert(new_index, symbol)
        
        # Reindex all symbols
        for i, s in enumerate(self.symbols):
            s.order_index = i
            
        self.updated_at = datetime.now(UTC)
        return True
    
    def get_alerted_symbols(self) -> list[WatchlistSymbol]:
        """Get all symbols with alerts enabled."""
        return [s for s in self.symbols if s.alerts_enabled]
    
    def reset_session_counts(self) -> None:
        """Reset all session detection counts."""
        for s in self.symbols:
            s.detection_count_session = 0
    
    def to_export_dict(self) -> dict:
        """Export watchlist for import/export functionality."""
        return {
            "name": self.name,
            "symbols": [
                {
                    "symbol": s.symbol,
                    "exchange": s.exchange,
                    "display_name": s.display_name,
                    "alerts_enabled": s.alerts_enabled,
                    "min_confidence_threshold": s.min_confidence_threshold,
                    "order_index": s.order_index,
                }
                for s in self.symbols
            ],
            "settings": {
                "sound_enabled": self.sound_enabled,
                "browser_notifications_enabled": self.browser_notifications_enabled,
                "notification_grouping_seconds": self.notification_grouping_seconds,
            },
            "exported_at": datetime.now(UTC).isoformat(),
        }
    
    @classmethod
    def from_export_dict(cls, data: dict) -> "Watchlist":
        """Import watchlist from exported data."""
        watchlist = cls(
            name=data.get("name", "Imported"),
            sound_enabled=data.get("settings", {}).get("sound_enabled", True),
            browser_notifications_enabled=data.get("settings", {}).get(
                "browser_notifications_enabled", True
            ),
            notification_grouping_seconds=data.get("settings", {}).get(
                "notification_grouping_seconds", 30
            ),
        )
        
        for symbol_data in data.get("symbols", []):
            symbol = WatchlistSymbol(
                symbol=symbol_data["symbol"],
                exchange=symbol_data["exchange"],
                display_name=symbol_data.get("display_name"),
                alerts_enabled=symbol_data.get("alerts_enabled", True),
                min_confidence_threshold=symbol_data.get("min_confidence_threshold", 0.7),
                order_index=symbol_data.get("order_index", len(watchlist.symbols)),
            )
            watchlist.symbols.append(symbol)
            
        return watchlist
