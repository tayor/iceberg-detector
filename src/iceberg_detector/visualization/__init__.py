"""Visualization modules for order book analysis and detection results.

This package provides comprehensive visualization tools for analyzing limit order book
data, iceberg detection performance, real-time monitoring, and historical analysis.

Main components:
- LOBDashboard: Interactive order book depth charts and visualizations
- MetricsVisualizer: Performance metrics and model evaluation charts
- RealTimeMonitor: Live monitoring dashboard for detection systems  
- HistoricalAnalyzer: Tools for pattern analysis and backtesting visualization

Example:
    >>> from iceberg_detector.visualization import LOBDashboard, MetricsVisualizer
    >>> 
    >>> # Create order book visualization
    >>> dashboard = LOBDashboard()
    >>> fig = dashboard.create_depth_chart(order_book)
    >>> fig.show()
    >>> 
    >>> # Analyze model performance
    >>> metrics = MetricsVisualizer()
    >>> fig = metrics.create_confusion_matrix(y_true, y_pred)
    >>> fig.show()
"""

from .dashboard import LOBDashboard
from .metrics import MetricsVisualizer  
from .monitoring import RealTimeMonitor
from .analysis import HistoricalAnalyzer

__all__ = [
    "LOBDashboard",
    "MetricsVisualizer", 
    "RealTimeMonitor",
    "HistoricalAnalyzer",
]
