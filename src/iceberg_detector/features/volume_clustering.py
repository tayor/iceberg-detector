"""Volume clustering analysis for iceberg detection.

This module implements volume clustering algorithms to identify patterns
in order and trade sizes that may indicate iceberg order activity.
"""

from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np

from ..data.models import OrderBook, Trade, TradeType


class VolumeClusteringAnalyzer:
    """Analyzer for volume clustering patterns.

    Identifies clustering in trade sizes and order book volumes that may
    indicate coordinated trading activity or iceberg order execution.
    """

    def __init__(
        self,
        min_cluster_size: int = 3,
        size_tolerance: float = 0.05,
        time_window_seconds: int = 300,
    ):
        """Initialize volume clustering analyzer.

        Args:
            min_cluster_size: Minimum number of trades to form a cluster
            size_tolerance: Relative tolerance for size similarity (5% = 0.05)
            time_window_seconds: Time window for clustering analysis
        """
        self.min_cluster_size = min_cluster_size
        self.size_tolerance = size_tolerance
        self.time_window_seconds = time_window_seconds

        self._trade_history: list[Trade] = []
        self._orderbook_history: list[tuple[datetime, OrderBook]] = []

    def add_trade(self, trade: Trade) -> None:
        """Add trade to history for clustering analysis."""
        self._trade_history.append(trade)
        self._cleanup_old_trades()

    def add_orderbook(self, orderbook: OrderBook) -> None:
        """Add order book snapshot to history."""
        self._orderbook_history.append((orderbook.timestamp, orderbook))
        self._cleanup_old_orderbooks()

    def _cleanup_old_trades(self) -> None:
        """Remove trades older than time window."""
        if not self._trade_history:
            return

        cutoff_time = datetime.utcnow().replace(tzinfo=None) - timedelta(
            seconds=self.time_window_seconds * 2
        )
        self._trade_history = [
            trade
            for trade in self._trade_history
            if trade.timestamp.replace(tzinfo=None) >= cutoff_time
        ]

    def _cleanup_old_orderbooks(self) -> None:
        """Remove orderbook snapshots older than time window."""
        if not self._orderbook_history:
            return

        cutoff_time = datetime.utcnow().replace(tzinfo=None) - timedelta(
            seconds=self.time_window_seconds * 2
        )
        self._orderbook_history = [
            (ts, ob)
            for ts, ob in self._orderbook_history
            if ts.replace(tzinfo=None) >= cutoff_time
        ]

    def _get_recent_trades(self, lookback_seconds: int | None = None) -> list[Trade]:
        """Get trades within specified time window."""
        if lookback_seconds is None:
            lookback_seconds = self.time_window_seconds

        cutoff_time = datetime.utcnow().replace(tzinfo=None) - timedelta(
            seconds=lookback_seconds
        )
        return [
            trade
            for trade in self._trade_history
            if trade.timestamp.replace(tzinfo=None) >= cutoff_time
        ]

    def _are_sizes_similar(self, size1: Decimal, size2: Decimal) -> bool:
        """Check if two sizes are similar within tolerance."""
        if size1 == 0 or size2 == 0:
            return size1 == size2

        larger = max(size1, size2)
        smaller = min(size1, size2)
        relative_diff = float((larger - smaller) / larger)

        return relative_diff <= self.size_tolerance

    def identify_trade_size_clusters(
        self, lookback_seconds: int | None = None
    ) -> list[dict]:
        """Identify clusters of trades with similar sizes.

        Args:
            lookback_seconds: Time window for analysis

        Returns:
            List of cluster dictionaries with metadata
        """
        recent_trades = self._get_recent_trades(lookback_seconds)
        if len(recent_trades) < self.min_cluster_size:
            return []

        clusters = []
        used_trades = set()

        for i, base_trade in enumerate(recent_trades):
            if i in used_trades:
                continue

            # Find trades with similar sizes
            cluster_trades = [base_trade]
            cluster_indices = {i}

            for j, other_trade in enumerate(recent_trades):
                if j in used_trades or j == i:
                    continue

                if self._are_sizes_similar(base_trade.size, other_trade.size):
                    cluster_trades.append(other_trade)
                    cluster_indices.add(j)

            # Check if cluster meets minimum size requirement
            if len(cluster_trades) >= self.min_cluster_size:
                used_trades.update(cluster_indices)

                cluster_info = self._analyze_cluster(cluster_trades)
                clusters.append(cluster_info)

        return clusters

    def _analyze_cluster(self, trades: list[Trade]) -> dict:
        """Analyze a cluster of trades with similar sizes."""
        if not trades:
            return {}

        sizes = [float(trade.size) for trade in trades]
        prices = [float(trade.price) for trade in trades]
        timestamps = [trade.timestamp for trade in trades]

        # Basic statistics
        avg_size = np.mean(sizes)
        std_size = np.std(sizes)
        avg_price = np.mean(prices)
        std_price = np.std(prices)

        # Time span
        time_span_seconds = (max(timestamps) - min(timestamps)).total_seconds()

        # Side distribution
        buy_trades = sum(1 for trade in trades if trade.side == TradeType.BUY)
        sell_trades = len(trades) - buy_trades

        # Calculate regularity metrics
        time_intervals = []
        for i in range(1, len(timestamps)):
            interval = (timestamps[i] - timestamps[i - 1]).total_seconds()
            time_intervals.append(interval)

        avg_interval = np.mean(time_intervals) if time_intervals else 0
        std_interval = np.std(time_intervals) if time_intervals else 0

        return {
            "trade_count": len(trades),
            "avg_size": avg_size,
            "std_size": std_size,
            "size_cv": (
                std_size / avg_size if avg_size > 0 else 0
            ),  # Coefficient of variation
            "avg_price": avg_price,
            "std_price": std_price,
            "time_span_seconds": time_span_seconds,
            "buy_trades": buy_trades,
            "sell_trades": sell_trades,
            "side_imbalance": (buy_trades - sell_trades) / len(trades),
            "avg_interval": avg_interval,
            "std_interval": std_interval,
            "interval_regularity": (
                1 - (std_interval / avg_interval) if avg_interval > 0 else 0
            ),
            "total_volume": sum(sizes),
            "start_time": min(timestamps),
            "end_time": max(timestamps),
        }

    def calculate_volume_concentration(
        self, orderbook: OrderBook, levels: int = 10
    ) -> dict[str, float]:
        """Calculate volume concentration metrics in order book.

        Args:
            orderbook: Current order book snapshot
            levels: Number of levels to analyze

        Returns:
            Dictionary with concentration metrics
        """
        # Analyze bid side
        bid_sizes = [float(level.size) for level in orderbook.bids.levels[:levels]]
        bid_total = sum(bid_sizes) if bid_sizes else 0

        # Analyze ask side
        ask_sizes = [float(level.size) for level in orderbook.asks.levels[:levels]]
        ask_total = sum(ask_sizes) if ask_sizes else 0

        def calculate_concentration_metrics(
            sizes: list[float], total: float
        ) -> dict[str, float]:
            if not sizes or total == 0:
                return {
                    "gini_coefficient": 0.0,
                    "top_level_ratio": 0.0,
                    "top_3_ratio": 0.0,
                    "herfindahl_index": 0.0,
                }

            # Gini coefficient
            sorted_sizes = sorted(sizes)
            n = len(sorted_sizes)
            gini = (2 * sum((i + 1) * size for i, size in enumerate(sorted_sizes))) / (
                n * total
            ) - (n + 1) / n

            # Top level concentration
            top_level_ratio = max(sizes) / total if total > 0 else 0

            # Top 3 levels concentration
            top_3_sizes = sorted(sizes, reverse=True)[:3]
            top_3_ratio = sum(top_3_sizes) / total if total > 0 else 0

            # Herfindahl-Hirschman Index
            proportions = [size / total for size in sizes if total > 0]
            hhi = sum(p * p for p in proportions)

            return {
                "gini_coefficient": gini,
                "top_level_ratio": top_level_ratio,
                "top_3_ratio": top_3_ratio,
                "herfindahl_index": hhi,
            }

        bid_metrics = calculate_concentration_metrics(bid_sizes, bid_total)
        ask_metrics = calculate_concentration_metrics(ask_sizes, ask_total)

        return {
            "bid_gini": bid_metrics["gini_coefficient"],
            "bid_top_level_ratio": bid_metrics["top_level_ratio"],
            "bid_top_3_ratio": bid_metrics["top_3_ratio"],
            "bid_hhi": bid_metrics["herfindahl_index"],
            "ask_gini": ask_metrics["gini_coefficient"],
            "ask_top_level_ratio": ask_metrics["top_level_ratio"],
            "ask_top_3_ratio": ask_metrics["top_3_ratio"],
            "ask_hhi": ask_metrics["herfindahl_index"],
            "gini_asymmetry": bid_metrics["gini_coefficient"]
            - ask_metrics["gini_coefficient"],
            "concentration_asymmetry": bid_metrics["top_level_ratio"]
            - ask_metrics["top_level_ratio"],
        }

    def detect_iceberg_patterns(
        self, lookback_seconds: int | None = None
    ) -> dict[str, float]:
        """Detect patterns indicative of iceberg orders.

        Args:
            lookback_seconds: Time window for analysis

        Returns:
            Dictionary with iceberg detection metrics
        """
        clusters = self.identify_trade_size_clusters(lookback_seconds)

        if not clusters:
            return {
                "iceberg_cluster_count": 0.0,
                "avg_cluster_regularity": 0.0,
                "max_cluster_size": 0.0,
                "iceberg_probability": 0.0,
            }

        # Analyze clusters for iceberg characteristics
        regular_clusters = 0
        total_regularity = 0.0
        max_cluster_size = 0
        iceberg_score = 0.0

        for cluster in clusters:
            # Check for iceberg characteristics:
            # 1. High regularity in timing
            # 2. Consistent size
            # 3. Multiple trades
            # 4. Reasonable time span

            regularity = cluster.get("interval_regularity", 0)
            size_consistency = 1 - cluster.get(
                "size_cv", 1
            )  # Lower CV = higher consistency
            trade_count = cluster.get("trade_count", 0)
            time_span = cluster.get("time_span_seconds", 0)

            total_regularity += regularity
            max_cluster_size = max(max_cluster_size, trade_count)

            # Score iceberg likelihood
            if (
                regularity > 0.7  # High time regularity
                and size_consistency > 0.9  # Very consistent sizes
                and trade_count >= self.min_cluster_size  # Sufficient trades
                and time_span > 30
            ):  # Reasonable duration

                regular_clusters += 1
                iceberg_score += (
                    regularity * size_consistency * min(trade_count / 10, 1.0)
                )

        avg_regularity = total_regularity / len(clusters) if clusters else 0.0

        # Normalize iceberg probability
        iceberg_probability = (
            min(iceberg_score / len(clusters), 1.0) if clusters else 0.0
        )

        return {
            "iceberg_cluster_count": float(regular_clusters),
            "avg_cluster_regularity": avg_regularity,
            "max_cluster_size": float(max_cluster_size),
            "iceberg_probability": iceberg_probability,
        }

    def calculate_volume_profile(
        self, lookback_seconds: int | None = None
    ) -> dict[str, float]:
        """Calculate volume profile statistics.

        Args:
            lookback_seconds: Time window for analysis

        Returns:
            Dictionary with volume profile metrics
        """
        recent_trades = self._get_recent_trades(lookback_seconds)

        if not recent_trades:
            return {
                "avg_trade_size": 0.0,
                "median_trade_size": 0.0,
                "trade_size_std": 0.0,
                "trade_size_skewness": 0.0,
                "large_trade_ratio": 0.0,
                "small_trade_ratio": 0.0,
            }

        sizes = [float(trade.size) for trade in recent_trades]

        # Basic statistics
        avg_size = np.mean(sizes)
        median_size = np.median(sizes)
        std_size = np.std(sizes)

        # Skewness (measure of asymmetry)
        skewness = (
            np.mean([(x - avg_size) ** 3 for x in sizes]) / (std_size**3)
            if std_size > 0
            else 0
        )

        # Size distribution analysis
        # Define large trades as top 10% and small trades as bottom 10%
        size_percentiles = np.percentile(sizes, [10, 90])
        small_threshold = size_percentiles[0]
        large_threshold = size_percentiles[1]

        large_trades = sum(1 for size in sizes if size >= large_threshold)
        small_trades = sum(1 for size in sizes if size <= small_threshold)

        large_trade_ratio = large_trades / len(sizes)
        small_trade_ratio = small_trades / len(sizes)

        return {
            "avg_trade_size": avg_size,
            "median_trade_size": median_size,
            "trade_size_std": std_size,
            "trade_size_skewness": skewness,
            "large_trade_ratio": large_trade_ratio,
            "small_trade_ratio": small_trade_ratio,
        }

    def get_all_features(self, orderbook: OrderBook) -> dict[str, float]:
        """Calculate all volume clustering features.

        Args:
            orderbook: Current order book snapshot

        Returns:
            Dictionary with all calculated features
        """
        features = {}

        # Volume concentration in order book
        concentration = self.calculate_volume_concentration(orderbook)
        for key, value in concentration.items():
            features[f"volume_concentration_{key}"] = value

        # Iceberg detection patterns
        iceberg_metrics = self.detect_iceberg_patterns()
        for key, value in iceberg_metrics.items():
            features[f"volume_clustering_{key}"] = value

        # Volume profile analysis
        profile = self.calculate_volume_profile()
        for key, value in profile.items():
            features[f"volume_profile_{key}"] = value

        return features

    def clear_history(self) -> None:
        """Clear all historical data."""
        self._trade_history.clear()
        self._orderbook_history.clear()
