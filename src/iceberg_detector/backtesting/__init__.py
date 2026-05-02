"""Backtesting framework for iceberg detection validation.

This module provides comprehensive backtesting capabilities including historical
data replay, performance evaluation, and accuracy analysis for iceberg detection models.
"""

from .engine import BacktestEngine
from .metrics import BacktestResults, PerformanceMetrics
from .replay import HistoricalDataReplay
from .validation import ValidationFramework

__all__ = [
    "BacktestEngine",
    "PerformanceMetrics",
    "BacktestResults",
    "HistoricalDataReplay",
    "ValidationFramework",
]
