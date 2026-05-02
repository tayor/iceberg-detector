"""Feature engineering pipeline for iceberg detection.

This module provides a unified interface for calculating all iceberg detection
features using the specialized feature calculators.
"""

import logging
from pathlib import Path

from ..data.models import OrderBook, Trade
from .cache import CachedFeatureCalculator, FeatureCache
from .order_flow import OrderFlowImbalanceCalculator
from .price_persistence import PricePersistenceAnalyzer
from .trade_size_distribution import TradeSizeDistributionAnalyzer
from .volume_clustering import VolumeClusteringAnalyzer

logger = logging.getLogger(__name__)


class FeatureEngineeringPipeline:
    """Complete feature engineering pipeline for iceberg detection.

    Combines all feature calculators and provides a unified interface
    for computing comprehensive feature sets.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        enable_caching: bool = True,
        cache_ttl_seconds: int = 3600,
    ):
        """Initialize feature engineering pipeline.

        Args:
            cache_dir: Directory for feature cache (None for default)
            enable_caching: Whether to enable feature caching
            cache_ttl_seconds: Cache time-to-live in seconds
        """
        self.enable_caching = enable_caching

        # Initialize feature calculators
        self.order_flow_calc = OrderFlowImbalanceCalculator()
        self.volume_clustering_calc = VolumeClusteringAnalyzer()
        self.price_persistence_calc = PricePersistenceAnalyzer()
        self.trade_size_calc = TradeSizeDistributionAnalyzer()

        # Initialize caching system
        if enable_caching:
            if cache_dir is None:
                cache_dir = Path.cwd() / "data" / "feature_cache"

            self.cache = FeatureCache(
                cache_dir=cache_dir, ttl_seconds=cache_ttl_seconds
            )
            self.cached_calc = CachedFeatureCalculator(self.cache)
        else:
            self.cache = None
            self.cached_calc = None

        logger.info(
            f"Initialized feature pipeline with caching {'enabled' if enable_caching else 'disabled'}"
        )

    def add_trade(self, trade: Trade) -> None:
        """Add trade to all feature calculators.

        Args:
            trade: Trade to add to calculators
        """
        self.order_flow_calc.add_trade(trade)
        self.volume_clustering_calc.add_trade(trade)
        self.trade_size_calc.add_trade(trade)

    def add_orderbook(self, orderbook: OrderBook) -> None:
        """Add order book snapshot to all feature calculators.

        Args:
            orderbook: Order book snapshot to add
        """
        self.order_flow_calc.add_orderbook(orderbook)
        self.volume_clustering_calc.add_orderbook(orderbook)
        self.price_persistence_calc.update_order_book(orderbook)

    def calculate_order_flow_features(self, orderbook: OrderBook) -> dict[str, float]:
        """Calculate order flow imbalance features.

        Args:
            orderbook: Current order book snapshot

        Returns:
            Dictionary with order flow features
        """
        if self.enable_caching and self.cached_calc:
            return self.cached_calc.get_cached_features(
                calculator_func=self.order_flow_calc.get_all_features,
                feature_type="order_flow",
                orderbook=orderbook,
            )
        else:
            return self.order_flow_calc.get_all_features(orderbook)

    def calculate_volume_clustering_features(
        self, orderbook: OrderBook
    ) -> dict[str, float]:
        """Calculate volume clustering features.

        Args:
            orderbook: Current order book snapshot

        Returns:
            Dictionary with volume clustering features
        """
        if self.enable_caching and self.cached_calc:
            return self.cached_calc.get_cached_features(
                calculator_func=self.volume_clustering_calc.get_all_features,
                feature_type="volume_clustering",
                orderbook=orderbook,
            )
        else:
            return self.volume_clustering_calc.get_all_features(orderbook)

    def calculate_price_persistence_features(self) -> dict[str, float]:
        """Calculate price persistence features.

        Returns:
            Dictionary with price persistence features
        """
        if self.enable_caching and self.cached_calc:
            return self.cached_calc.get_cached_features(
                calculator_func=self.price_persistence_calc.get_all_features,
                feature_type="price_persistence",
            )
        else:
            return self.price_persistence_calc.get_all_features()

    def calculate_trade_size_features(
        self, window_seconds: int | None = None
    ) -> dict[str, float]:
        """Calculate trade size distribution features.

        Args:
            window_seconds: Time window for analysis

        Returns:
            Dictionary with trade size features
        """
        if self.enable_caching and self.cached_calc:
            return self.cached_calc.get_cached_features(
                calculator_func=self.trade_size_calc.get_all_features,
                feature_type="trade_size",
                window_seconds=window_seconds,
            )
        else:
            return self.trade_size_calc.get_all_features(window_seconds)

    def calculate_all_features(self, orderbook: OrderBook) -> dict[str, float]:
        """Calculate complete feature set for iceberg detection.

        Args:
            orderbook: Current order book snapshot

        Returns:
            Dictionary with all calculated features
        """
        logger.debug(
            f"Calculating all features for {orderbook.symbol} at {orderbook.timestamp}"
        )

        all_features = {}

        try:
            # Order flow features
            order_flow_features = self.calculate_order_flow_features(orderbook)
            all_features.update(order_flow_features)
            logger.debug(f"Calculated {len(order_flow_features)} order flow features")

            # Volume clustering features
            volume_features = self.calculate_volume_clustering_features(orderbook)
            all_features.update(volume_features)
            logger.debug(
                f"Calculated {len(volume_features)} volume clustering features"
            )

            # Price persistence features
            persistence_features = self.calculate_price_persistence_features()
            all_features.update(persistence_features)
            logger.debug(
                f"Calculated {len(persistence_features)} price persistence features"
            )

            # Trade size distribution features
            trade_size_features = self.calculate_trade_size_features()
            all_features.update(trade_size_features)
            logger.debug(f"Calculated {len(trade_size_features)} trade size features")

            logger.info(f"Calculated total of {len(all_features)} features")

        except Exception as e:
            logger.error(f"Error calculating features: {e}")
            raise

        return all_features

    def get_feature_names(self) -> list[str]:
        """Get list of all possible feature names.

        Returns:
            List of feature names
        """
        # This would need to be updated when feature calculators change
        # For now, return a representative sample
        sample_features = [
            # Order flow features
            "imbalance_static_volume_imbalance",
            "imbalance_static_weighted_imbalance",
            "imbalance_static_order_count_imbalance",
            "imbalance_30s_volume_imbalance",
            "imbalance_60s_volume_imbalance",
            "imbalance_volume_momentum",
            # Volume clustering features
            "volume_concentration_bid_gini",
            "volume_concentration_ask_gini",
            "volume_clustering_iceberg_probability",
            "volume_profile_avg_trade_size",
            # Price persistence features
            "persistence_avg_lifetime",
            "persistence_max_lifetime",
            "persistence_iceberg_candidates",
            # Trade size distribution features
            "trade_size_60s_mean",
            "trade_size_300s_std",
            "trade_size_60s_iceberg_probability",
        ]

        return sample_features

    def get_feature_importance_groups(self) -> dict[str, list[str]]:
        """Get features grouped by importance for iceberg detection.

        Returns:
            Dictionary mapping importance level to feature names
        """
        return {
            "critical": [
                "volume_clustering_iceberg_probability",
                "trade_size_60s_iceberg_probability",
                "persistence_iceberg_candidates",
                "imbalance_volume_momentum",
            ],
            "important": [
                "volume_concentration_gini_asymmetry",
                "persistence_avg_replenishments",
                "trade_size_60s_cluster_ratio",
                "imbalance_static_volume_imbalance",
            ],
            "useful": [
                "volume_profile_large_trade_ratio",
                "persistence_lifetime_asymmetry",
                "trade_size_60s_skewness",
                "imbalance_30s_count_imbalance",
            ],
        }

    def invalidate_cache(self, pattern: str = "") -> int:
        """Invalidate cached features.

        Args:
            pattern: Pattern to match for selective invalidation

        Returns:
            Number of invalidated entries
        """
        if self.cache:
            return self.cache.invalidate(pattern)
        return 0

    def get_cache_stats(self) -> dict:
        """Get cache statistics.

        Returns:
            Cache statistics dictionary
        """
        if self.cache:
            return self.cache.get_cache_stats()
        return {"caching_disabled": True}

    def clear_all_history(self) -> None:
        """Clear all historical data from calculators."""
        self.order_flow_calc.clear_history()
        self.volume_clustering_calc.clear_history()
        self.price_persistence_calc.clear_history()
        self.trade_size_calc.clear_history()

        if self.cache:
            self.cache.invalidate()

        logger.info("Cleared all feature calculator history and cache")


def create_default_pipeline(
    cache_dir: Path | None = None,
) -> FeatureEngineeringPipeline:
    """Create a feature pipeline with default settings.

    Args:
        cache_dir: Optional cache directory

    Returns:
        Configured feature engineering pipeline
    """
    return FeatureEngineeringPipeline(
        cache_dir=cache_dir,
        enable_caching=True,
        cache_ttl_seconds=3600,  # 1 hour cache TTL
    )


# Alias for backward compatibility
FeaturePipeline = FeatureEngineeringPipeline
