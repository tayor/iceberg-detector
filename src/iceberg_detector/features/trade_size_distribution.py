"""Trade size distribution analysis for iceberg detection.

This module analyzes the statistical distribution of trade sizes to identify
patterns that may indicate iceberg order execution strategies.
"""

from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
from scipy import stats

from ..data.models import Trade, TradeType


class TradeSizeDistributionAnalyzer:
    """Analyzer for trade size distribution patterns.

    Examines the statistical properties of trade size distributions
    to identify signatures of iceberg order execution.
    """

    def __init__(
        self,
        time_windows: list[int] | None = None,
        percentile_thresholds: list[float] | None = None,
    ):
        """Initialize trade size distribution analyzer.

        Args:
            time_windows: List of time windows in seconds for analysis
            percentile_thresholds: Percentile thresholds for size categorization
        """
        self.time_windows = time_windows or [60, 300, 900, 3600]  # 1m, 5m, 15m, 1h
        self.percentile_thresholds = percentile_thresholds or [
            10,
            25,
            50,
            75,
            90,
            95,
            99,
        ]

        self._trade_history: list[Trade] = []

    def add_trade(self, trade: Trade) -> None:
        """Add trade to history for distribution analysis."""
        self._trade_history.append(trade)
        self._cleanup_old_trades()

    def _cleanup_old_trades(self) -> None:
        """Remove trades older than maximum time window."""
        if not self._trade_history:
            return

        max_window = max(self.time_windows)
        cutoff_time = datetime.utcnow().replace(tzinfo=None) - timedelta(
            seconds=max_window * 2
        )

        self._trade_history = [
            trade
            for trade in self._trade_history
            if trade.timestamp.replace(tzinfo=None) >= cutoff_time
        ]

    def _get_trades_in_window(self, window_seconds: int) -> list[Trade]:
        """Get trades within specified time window."""
        cutoff_time = datetime.utcnow().replace(tzinfo=None) - timedelta(
            seconds=window_seconds
        )
        return [
            trade
            for trade in self._trade_history
            if trade.timestamp.replace(tzinfo=None) >= cutoff_time
        ]

    def calculate_basic_statistics(self, trades: list[Trade]) -> dict[str, float]:
        """Calculate basic statistical measures of trade sizes.

        Args:
            trades: List of trades to analyze

        Returns:
            Dictionary with basic statistics
        """
        if not trades:
            return {
                "count": 0.0,
                "mean": 0.0,
                "median": 0.0,
                "std": 0.0,
                "min": 0.0,
                "max": 0.0,
                "range": 0.0,
                "cv": 0.0,  # Coefficient of variation
                "total_volume": 0.0,
            }

        sizes = [float(trade.size) for trade in trades]

        mean_size = np.mean(sizes)
        median_size = np.median(sizes)
        std_size = np.std(sizes)
        min_size = np.min(sizes)
        max_size = np.max(sizes)

        return {
            "count": float(len(trades)),
            "mean": mean_size,
            "median": median_size,
            "std": std_size,
            "min": min_size,
            "max": max_size,
            "range": max_size - min_size,
            "cv": std_size / mean_size if mean_size > 0 else 0.0,
            "total_volume": sum(sizes),
        }

    def calculate_distribution_shape(self, trades: list[Trade]) -> dict[str, float]:
        """Calculate distribution shape measures.

        Args:
            trades: List of trades to analyze

        Returns:
            Dictionary with shape statistics
        """
        if len(trades) < 3:
            return {
                "skewness": 0.0,
                "kurtosis": 0.0,
                "entropy": 0.0,
                "gini_coefficient": 0.0,
            }

        sizes = [float(trade.size) for trade in trades]

        # Skewness and kurtosis
        skewness = stats.skew(sizes)
        kurtosis = stats.kurtosis(sizes)

        # Shannon entropy (requires binning)
        hist, _ = np.histogram(sizes, bins=min(20, len(sizes) // 2))
        hist = hist[hist > 0]  # Remove zero bins
        probabilities = hist / hist.sum()
        entropy = -np.sum(probabilities * np.log2(probabilities))

        # Gini coefficient
        sorted_sizes = sorted(sizes)
        n = len(sorted_sizes)
        total = sum(sorted_sizes)

        if total == 0:
            gini = 0.0
        else:
            gini = (2 * sum((i + 1) * size for i, size in enumerate(sorted_sizes))) / (
                n * total
            ) - (n + 1) / n

        return {
            "skewness": float(skewness) if not np.isnan(skewness) else 0.0,
            "kurtosis": float(kurtosis) if not np.isnan(kurtosis) else 0.0,
            "entropy": float(entropy) if not np.isnan(entropy) else 0.0,
            "gini_coefficient": float(gini),
        }

    def calculate_percentile_analysis(self, trades: list[Trade]) -> dict[str, float]:
        """Calculate percentile-based analysis.

        Args:
            trades: List of trades to analyze

        Returns:
            Dictionary with percentile statistics
        """
        if not trades:
            return {f"p{p}": 0.0 for p in self.percentile_thresholds}

        sizes = [float(trade.size) for trade in trades]
        percentiles = np.percentile(sizes, self.percentile_thresholds)

        result = {
            f"p{p}": float(pct)
            for p, pct in zip(self.percentile_thresholds, percentiles, strict=False)
        }

        # Add interquartile range
        q1, q3 = np.percentile(sizes, [25, 75])
        result["iqr"] = float(q3 - q1)
        result["iqr_ratio"] = (
            float((q3 - q1) / np.median(sizes)) if np.median(sizes) > 0 else 0.0
        )

        return result

    def analyze_size_clustering(
        self, trades: list[Trade], tolerance: float = 0.05
    ) -> dict[str, float]:
        """Analyze clustering of trade sizes.

        Args:
            trades: List of trades to analyze
            tolerance: Relative tolerance for size similarity

        Returns:
            Dictionary with clustering metrics
        """
        if len(trades) < 2:
            return {
                "cluster_count": 0.0,
                "largest_cluster_size": 0.0,
                "cluster_ratio": 0.0,
                "dominant_size_ratio": 0.0,
            }

        sizes = [float(trade.size) for trade in trades]

        # Group similar sizes
        size_groups = defaultdict(list)

        for i, size in enumerate(sizes):
            # Find existing group that this size fits into
            found_group = False
            for representative_size in size_groups.keys():
                if (
                    abs(size - representative_size) / max(size, representative_size)
                    <= tolerance
                ):
                    size_groups[representative_size].append(i)
                    found_group = True
                    break

            if not found_group:
                size_groups[size] = [i]

        # Analyze clusters
        cluster_sizes = [len(group) for group in size_groups.values()]
        largest_cluster = max(cluster_sizes) if cluster_sizes else 0
        cluster_count = len(size_groups)

        # Calculate ratios
        cluster_ratio = largest_cluster / len(trades) if trades else 0.0

        # Find most common size
        most_common_size = (
            max(size_groups.keys(), key=lambda k: len(size_groups[k]))
            if size_groups
            else 0
        )
        dominant_size_count = len(size_groups[most_common_size]) if size_groups else 0
        dominant_size_ratio = dominant_size_count / len(trades) if trades else 0.0

        return {
            "cluster_count": float(cluster_count),
            "largest_cluster_size": float(largest_cluster),
            "cluster_ratio": cluster_ratio,
            "dominant_size_ratio": dominant_size_ratio,
        }

    def detect_iceberg_patterns(self, trades: list[Trade]) -> dict[str, float]:
        """Detect patterns indicative of iceberg orders in trade sizes.

        Args:
            trades: List of trades to analyze

        Returns:
            Dictionary with iceberg detection metrics
        """
        if not trades:
            return {
                "uniform_size_score": 0.0,
                "regular_pattern_score": 0.0,
                "iceberg_probability": 0.0,
            }

        sizes = [float(trade.size) for trade in trades]

        # Check for uniform sizes (low coefficient of variation)
        cv = np.std(sizes) / np.mean(sizes) if np.mean(sizes) > 0 else float("inf")
        uniform_score = max(0.0, 1.0 - cv) if cv < float("inf") else 0.0

        # Check for regular patterns (common size ratios)
        clustering = self.analyze_size_clustering(trades)
        pattern_score = clustering["dominant_size_ratio"]

        # Combine scores for iceberg probability
        # High uniformity + high clustering = likely iceberg
        iceberg_probability = uniform_score * 0.6 + pattern_score * 0.4

        return {
            "uniform_size_score": uniform_score,
            "regular_pattern_score": pattern_score,
            "iceberg_probability": iceberg_probability,
        }

    def analyze_side_differences(self, trades: list[Trade]) -> dict[str, float]:
        """Analyze differences in size distributions between buy and sell trades.

        Args:
            trades: List of trades to analyze

        Returns:
            Dictionary with side comparison metrics
        """
        buy_trades = [trade for trade in trades if trade.side == TradeType.BUY]
        sell_trades = [trade for trade in trades if trade.side == TradeType.SELL]

        if not buy_trades or not sell_trades:
            return {
                "buy_sell_size_ratio": 1.0,
                "buy_sell_count_ratio": 1.0,
                "size_distribution_divergence": 0.0,
            }

        buy_sizes = [float(trade.size) for trade in buy_trades]
        sell_sizes = [float(trade.size) for trade in sell_trades]

        # Basic ratios
        buy_avg = np.mean(buy_sizes)
        sell_avg = np.mean(sell_sizes)
        size_ratio = buy_avg / sell_avg if sell_avg > 0 else 1.0
        count_ratio = len(buy_trades) / len(sell_trades)

        # Distribution divergence (Kullback-Leibler divergence approximation)
        try:
            # Create histograms for both sides
            all_sizes = buy_sizes + sell_sizes
            bins = np.histogram_bin_edges(all_sizes, bins="auto")

            buy_hist, _ = np.histogram(buy_sizes, bins=bins, density=True)
            sell_hist, _ = np.histogram(sell_sizes, bins=bins, density=True)

            # Add small epsilon to avoid log(0)
            epsilon = 1e-10
            buy_hist = buy_hist + epsilon
            sell_hist = sell_hist + epsilon

            # Normalize
            buy_hist = buy_hist / buy_hist.sum()
            sell_hist = sell_hist / sell_hist.sum()

            # Calculate KL divergence
            kl_div = np.sum(buy_hist * np.log(buy_hist / sell_hist))

        except (ValueError, ZeroDivisionError):
            kl_div = 0.0

        return {
            "buy_sell_size_ratio": float(size_ratio),
            "buy_sell_count_ratio": float(count_ratio),
            "size_distribution_divergence": (
                float(kl_div) if not np.isnan(kl_div) else 0.0
            ),
        }

    def calculate_temporal_patterns(self, trades: list[Trade]) -> dict[str, float]:
        """Analyze temporal patterns in trade sizes.

        Args:
            trades: List of trades to analyze

        Returns:
            Dictionary with temporal pattern metrics
        """
        if len(trades) < 3:
            return {
                "size_autocorrelation": 0.0,
                "trend_strength": 0.0,
                "volatility_clustering": 0.0,
            }

        # Sort by timestamp
        sorted_trades = sorted(trades, key=lambda t: t.timestamp)
        sizes = [float(trade.size) for trade in sorted_trades]

        # Autocorrelation (lag-1)
        if len(sizes) > 1:
            correlation = np.corrcoef(sizes[:-1], sizes[1:])[0, 1]
            autocorrelation = correlation if not np.isnan(correlation) else 0.0
        else:
            autocorrelation = 0.0

        # Trend strength (correlation with time)
        time_indices = list(range(len(sizes)))
        if len(sizes) > 2:
            trend_corr = np.corrcoef(time_indices, sizes)[0, 1]
            trend_strength = abs(trend_corr) if not np.isnan(trend_corr) else 0.0
        else:
            trend_strength = 0.0

        # Volatility clustering (ARCH effect)
        if len(sizes) > 3:
            returns = np.diff(np.log(np.array(sizes) + 1e-10))  # Log returns
            squared_returns = returns**2

            if len(squared_returns) > 1:
                vol_corr = np.corrcoef(squared_returns[:-1], squared_returns[1:])[0, 1]
                volatility_clustering = vol_corr if not np.isnan(vol_corr) else 0.0
            else:
                volatility_clustering = 0.0
        else:
            volatility_clustering = 0.0

        return {
            "size_autocorrelation": float(autocorrelation),
            "trend_strength": float(trend_strength),
            "volatility_clustering": float(volatility_clustering),
        }

    def get_all_features(
        self, window_seconds: int | None = None
    ) -> dict[str, float]:
        """Calculate all trade size distribution features.

        Args:
            window_seconds: Time window for analysis (if None, uses all windows)

        Returns:
            Dictionary with all calculated features
        """
        features = {}

        windows_to_analyze = [window_seconds] if window_seconds else self.time_windows

        for window in windows_to_analyze:
            trades = self._get_trades_in_window(window)
            window_name = f"{window}s"

            # Basic statistics
            basic_stats = self.calculate_basic_statistics(trades)
            for key, value in basic_stats.items():
                features[f"trade_size_{window_name}_{key}"] = value

            # Distribution shape
            shape_stats = self.calculate_distribution_shape(trades)
            for key, value in shape_stats.items():
                features[f"trade_size_{window_name}_{key}"] = value

            # Percentile analysis
            percentile_stats = self.calculate_percentile_analysis(trades)
            for key, value in percentile_stats.items():
                features[f"trade_size_{window_name}_{key}"] = value

            # Size clustering
            clustering_stats = self.analyze_size_clustering(trades)
            for key, value in clustering_stats.items():
                features[f"trade_size_{window_name}_{key}"] = value

            # Iceberg patterns
            iceberg_stats = self.detect_iceberg_patterns(trades)
            for key, value in iceberg_stats.items():
                features[f"trade_size_{window_name}_{key}"] = value

            # Side differences
            side_stats = self.analyze_side_differences(trades)
            for key, value in side_stats.items():
                features[f"trade_size_{window_name}_{key}"] = value

            # Temporal patterns
            temporal_stats = self.calculate_temporal_patterns(trades)
            for key, value in temporal_stats.items():
                features[f"trade_size_{window_name}_{key}"] = value

        return features

    def clear_history(self) -> None:
        """Clear all trade history."""
        self._trade_history.clear()
