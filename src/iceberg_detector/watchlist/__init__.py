"""
Watchlist module for symbol monitoring.

Provides:
- Watchlist data models with per-symbol configuration
- WatchlistManager for detection tracking and alerts
"""

from .models import AlertType, Watchlist, WatchlistSymbol
from .manager import WatchlistManager

__all__ = [
    "AlertType",
    "Watchlist",
    "WatchlistSymbol",
    "WatchlistManager",
]
