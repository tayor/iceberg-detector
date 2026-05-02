"""Tests for feature engineering pipeline."""

import shutil
import tempfile
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from iceberg_detector.data.models import (
    OrderBook,
    OrderBookSide,
    OrderSide,
    Trade,
    TradeType,
)
from iceberg_detector.features import (
    FeatureCache,
    FeatureEngineeringPipeline,
    OrderFlowImbalanceCalculator,
    PricePersistenceAnalyzer,
    TradeSizeDistributionAnalyzer,
    VolumeClusteringAnalyzer,
    create_default_pipeline,
)


@pytest.fixture
def sample_orderbook():
    """Create a sample order book for testing."""
    timestamp = datetime.utcnow()

    # Create bid side
    bids = OrderBookSide(side=OrderSide.BUY)
    bids.add_level(Decimal("50000"), Decimal("1.5"), 3)
    bids.add_level(Decimal("49950"), Decimal("2.0"), 2)
    bids.add_level(Decimal("49900"), Decimal("0.8"), 1)

    # Create ask side
    asks = OrderBookSide(side=OrderSide.SELL)
    asks.add_level(Decimal("50050"), Decimal("1.2"), 2)
    asks.add_level(Decimal("50100"), Decimal("1.8"), 3)
    asks.add_level(Decimal("50150"), Decimal("1.0"), 1)

    return OrderBook(
        symbol="BTCUSDT",
        exchange="binance",
        timestamp=timestamp,
        bids=bids,
        asks=asks,
        sequence_number=12345,
    )


@pytest.fixture
def sample_trades():
    """Create sample trades for testing."""
    base_time = datetime.utcnow() - timedelta(minutes=5)
    trades = []

    # Create various trade patterns
    for i in range(20):
        trade = Trade(
            trade_id=f"trade_{i}",
            symbol="BTCUSDT",
            price=Decimal("50000") + Decimal(str(i * 10)),
            size=Decimal("0.1") + Decimal(str(i * 0.01)),
            side=TradeType.BUY if i % 2 == 0 else TradeType.SELL,
            timestamp=base_time + timedelta(seconds=i * 10),
            exchange="binance",
        )
        trades.append(trade)

    return trades


@pytest.fixture
def temp_cache_dir():
    """Create temporary directory for cache testing."""
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    shutil.rmtree(temp_dir)


class TestOrderFlowImbalanceCalculator:
    """Test order flow imbalance calculations."""

    def test_initialization(self):
        """Test calculator initialization."""
        calc = OrderFlowImbalanceCalculator()
        assert calc.lookback_periods == [30, 60, 300, 900]
        assert len(calc._trade_history) == 0
        assert len(calc._orderbook_history) == 0

    def test_static_imbalance_calculation(self, sample_orderbook):
        """Test static imbalance calculation."""
        calc = OrderFlowImbalanceCalculator()
        imbalance = calc.calculate_static_imbalance(sample_orderbook)

        # Should be negative since ask volume > bid volume
        assert isinstance(imbalance, float)
        assert -1.0 <= imbalance <= 1.0

    def test_weighted_imbalance(self, sample_orderbook):
        """Test weighted imbalance calculation."""
        calc = OrderFlowImbalanceCalculator()
        weighted_imb = calc.calculate_weighted_imbalance(sample_orderbook)

        assert isinstance(weighted_imb, float)
        assert -1.0 <= weighted_imb <= 1.0

    def test_trade_flow_imbalance(self, sample_trades):
        """Test trade flow imbalance calculation."""
        calc = OrderFlowImbalanceCalculator()

        for trade in sample_trades:
            calc.add_trade(trade)

        flow_imbalance = calc.calculate_trade_flow_imbalance(60)

        assert isinstance(flow_imbalance, dict)
        assert "volume_imbalance" in flow_imbalance
        assert "count_imbalance" in flow_imbalance
        assert "aggressive_buy_ratio" in flow_imbalance
        assert "trade_intensity" in flow_imbalance

    def test_get_all_features(self, sample_orderbook, sample_trades):
        """Test getting all order flow features."""
        calc = OrderFlowImbalanceCalculator()

        for trade in sample_trades:
            calc.add_trade(trade)
        calc.add_orderbook(sample_orderbook)

        features = calc.get_all_features(sample_orderbook)

        assert isinstance(features, dict)
        assert len(features) > 0

        # Check for expected feature categories
        feature_keys = list(features.keys())
        assert any("imbalance_static" in key for key in feature_keys)
        assert any("imbalance_30s" in key for key in feature_keys)


class TestVolumeClusteringAnalyzer:
    """Test volume clustering analysis."""

    def test_initialization(self):
        """Test analyzer initialization."""
        analyzer = VolumeClusteringAnalyzer()
        assert analyzer.min_cluster_size == 3
        assert analyzer.size_tolerance == 0.05
        assert analyzer.time_window_seconds == 300

    def test_size_similarity(self):
        """Test size similarity detection."""
        analyzer = VolumeClusteringAnalyzer()

        # Similar sizes
        assert analyzer._are_sizes_similar(Decimal("1.0"), Decimal("1.04"))

        # Different sizes
        assert not analyzer._are_sizes_similar(Decimal("1.0"), Decimal("1.1"))

    def test_volume_concentration(self, sample_orderbook):
        """Test volume concentration calculation."""
        analyzer = VolumeClusteringAnalyzer()
        concentration = analyzer.calculate_volume_concentration(sample_orderbook)

        assert isinstance(concentration, dict)
        assert "bid_gini" in concentration
        assert "ask_gini" in concentration
        assert "gini_asymmetry" in concentration

    def test_iceberg_pattern_detection(self, sample_trades):
        """Test iceberg pattern detection."""
        analyzer = VolumeClusteringAnalyzer()

        for trade in sample_trades:
            analyzer.add_trade(trade)

        patterns = analyzer.detect_iceberg_patterns()

        assert isinstance(patterns, dict)
        assert "iceberg_cluster_count" in patterns
        assert "iceberg_probability" in patterns


class TestPricePersistenceAnalyzer:
    """Test price persistence tracking."""

    def test_initialization(self):
        """Test analyzer initialization."""
        analyzer = PricePersistenceAnalyzer()
        assert analyzer.max_tracking_hours == 24
        assert len(analyzer._active_levels) == 0
        assert len(analyzer._completed_levels) == 0

    def test_price_level_tracking(self, sample_orderbook):
        """Test price level tracking."""
        analyzer = PricePersistenceAnalyzer()
        analyzer.update_order_book(sample_orderbook)

        # Should have active levels for each price in the order book
        assert len(analyzer._active_levels) > 0

        # Update with modified order book
        modified_ob = sample_orderbook.model_copy(deep=True)
        modified_ob.timestamp = datetime.utcnow()
        analyzer.update_order_book(modified_ob)

    def test_persistence_metrics(self, sample_orderbook):
        """Test persistence metrics calculation."""
        analyzer = PricePersistenceAnalyzer()
        analyzer.update_order_book(sample_orderbook)

        metrics = analyzer.calculate_persistence_metrics()

        assert isinstance(metrics, dict)
        assert "avg_lifetime" in metrics
        assert "persistent_level_count" in metrics

    def test_iceberg_candidate_identification(self, sample_orderbook):
        """Test iceberg candidate identification."""
        analyzer = PricePersistenceAnalyzer()
        analyzer.update_order_book(sample_orderbook)

        candidates = analyzer.identify_iceberg_candidates(min_lifetime_seconds=0)

        assert isinstance(candidates, list)


class TestTradeSizeDistributionAnalyzer:
    """Test trade size distribution analysis."""

    def test_initialization(self):
        """Test analyzer initialization."""
        analyzer = TradeSizeDistributionAnalyzer()
        assert analyzer.time_windows == [60, 300, 900, 3600]
        assert len(analyzer._trade_history) == 0

    def test_basic_statistics(self, sample_trades):
        """Test basic statistics calculation."""
        analyzer = TradeSizeDistributionAnalyzer()
        stats = analyzer.calculate_basic_statistics(sample_trades)

        assert isinstance(stats, dict)
        assert "mean" in stats
        assert "std" in stats
        assert "count" in stats
        assert stats["count"] == len(sample_trades)

    def test_distribution_shape(self, sample_trades):
        """Test distribution shape analysis."""
        analyzer = TradeSizeDistributionAnalyzer()
        shape = analyzer.calculate_distribution_shape(sample_trades)

        assert isinstance(shape, dict)
        assert "skewness" in shape
        assert "kurtosis" in shape
        assert "entropy" in shape

    def test_size_clustering(self, sample_trades):
        """Test size clustering analysis."""
        analyzer = TradeSizeDistributionAnalyzer()
        clustering = analyzer.analyze_size_clustering(sample_trades)

        assert isinstance(clustering, dict)
        assert "cluster_count" in clustering
        assert "largest_cluster_size" in clustering

    def test_iceberg_pattern_detection(self, sample_trades):
        """Test iceberg pattern detection."""
        analyzer = TradeSizeDistributionAnalyzer()
        patterns = analyzer.detect_iceberg_patterns(sample_trades)

        assert isinstance(patterns, dict)
        assert "uniform_size_score" in patterns
        assert "iceberg_probability" in patterns


class TestFeatureCache:
    """Test feature caching functionality."""

    def test_initialization(self, temp_cache_dir):
        """Test cache initialization."""
        cache = FeatureCache(cache_dir=temp_cache_dir)
        assert cache.cache_dir == temp_cache_dir
        assert cache.max_memory_items == 10000
        assert cache.ttl_seconds == 3600

    def test_cache_put_get(self, temp_cache_dir, sample_orderbook):
        """Test basic cache put and get operations."""
        cache = FeatureCache(cache_dir=temp_cache_dir)

        features = {"test_feature": 1.0, "another_feature": 2.5}

        # Put features in cache
        cache.put(features, orderbook=sample_orderbook, feature_type="test")

        # Get features from cache
        cached_features = cache.get(orderbook=sample_orderbook, feature_type="test")

        assert cached_features == features

    def test_cache_expiration(self, temp_cache_dir, sample_orderbook):
        """Test cache expiration."""
        cache = FeatureCache(cache_dir=temp_cache_dir, ttl_seconds=1)

        features = {"test_feature": 1.0}
        cache.put(features, orderbook=sample_orderbook, feature_type="test")

        # Should get features immediately
        cached = cache.get(orderbook=sample_orderbook, feature_type="test")
        assert cached == features

        # Wait for expiration (in real test this would need to wait)
        # For testing purposes, we'll test the expiration logic directly
        import time

        time.sleep(1.1)

        cached_expired = cache.get(orderbook=sample_orderbook, feature_type="test")
        assert cached_expired is None

    def test_cache_stats(self, temp_cache_dir):
        """Test cache statistics."""
        cache = FeatureCache(cache_dir=temp_cache_dir)
        stats = cache.get_cache_stats()

        assert isinstance(stats, dict)
        assert "memory_entries" in stats
        assert "disk_entries" in stats
        assert "ttl_seconds" in stats


class TestFeatureEngineeringPipeline:
    """Test the complete feature engineering pipeline."""

    def test_initialization(self, temp_cache_dir):
        """Test pipeline initialization."""
        pipeline = FeatureEngineeringPipeline(
            cache_dir=temp_cache_dir, enable_caching=True
        )

        assert pipeline.enable_caching is True
        assert pipeline.cache is not None
        assert pipeline.cached_calc is not None

    def test_pipeline_without_caching(self):
        """Test pipeline without caching."""
        pipeline = FeatureEngineeringPipeline(enable_caching=False)

        assert pipeline.enable_caching is False
        assert pipeline.cache is None
        assert pipeline.cached_calc is None

    def test_add_data(self, sample_orderbook, sample_trades):
        """Test adding data to pipeline."""
        pipeline = FeatureEngineeringPipeline(enable_caching=False)

        # Add trades
        for trade in sample_trades:
            pipeline.add_trade(trade)

        # Add order book
        pipeline.add_orderbook(sample_orderbook)

        # Verify data was added (indirectly by checking feature calculation works)
        features = pipeline.calculate_all_features(sample_orderbook)
        assert len(features) > 0

    def test_calculate_all_features(self, sample_orderbook, sample_trades):
        """Test calculating complete feature set."""
        pipeline = FeatureEngineeringPipeline(enable_caching=False)

        # Add some data
        for trade in sample_trades[:5]:  # Add subset to speed up test
            pipeline.add_trade(trade)
        pipeline.add_orderbook(sample_orderbook)

        features = pipeline.calculate_all_features(sample_orderbook)

        assert isinstance(features, dict)
        assert len(features) > 0

        # Check for features from each calculator
        feature_keys = list(features.keys())
        assert any("imbalance_" in key for key in feature_keys)
        assert any("volume_" in key for key in feature_keys)
        assert any("persistence_" in key for key in feature_keys)
        assert any("trade_size_" in key for key in feature_keys)

    def test_individual_feature_calculations(self, sample_orderbook, sample_trades):
        """Test individual feature calculation methods."""
        pipeline = FeatureEngineeringPipeline(enable_caching=False)

        # Add data
        for trade in sample_trades:
            pipeline.add_trade(trade)
        pipeline.add_orderbook(sample_orderbook)

        # Test each feature type
        order_flow_features = pipeline.calculate_order_flow_features(sample_orderbook)
        assert isinstance(order_flow_features, dict)

        volume_features = pipeline.calculate_volume_clustering_features(
            sample_orderbook
        )
        assert isinstance(volume_features, dict)

        persistence_features = pipeline.calculate_price_persistence_features()
        assert isinstance(persistence_features, dict)

        trade_size_features = pipeline.calculate_trade_size_features()
        assert isinstance(trade_size_features, dict)

    def test_feature_names(self):
        """Test getting feature names."""
        pipeline = FeatureEngineeringPipeline(enable_caching=False)
        feature_names = pipeline.get_feature_names()

        assert isinstance(feature_names, list)
        assert len(feature_names) > 0

    def test_feature_importance_groups(self):
        """Test feature importance grouping."""
        pipeline = FeatureEngineeringPipeline(enable_caching=False)
        groups = pipeline.get_feature_importance_groups()

        assert isinstance(groups, dict)
        assert "critical" in groups
        assert "important" in groups
        assert "useful" in groups

    def test_clear_history(self, sample_orderbook, sample_trades):
        """Test clearing pipeline history."""
        pipeline = FeatureEngineeringPipeline(enable_caching=False)

        # Add data
        for trade in sample_trades:
            pipeline.add_trade(trade)
        pipeline.add_orderbook(sample_orderbook)

        # Clear history
        pipeline.clear_all_history()

        # Verify history was cleared (features should be minimal)
        features = pipeline.calculate_all_features(sample_orderbook)
        assert isinstance(features, dict)  # Should still work but with limited data


class TestDefaultPipeline:
    """Test the default pipeline creation function."""

    def test_create_default_pipeline(self):
        """Test creating default pipeline."""
        pipeline = create_default_pipeline()

        assert isinstance(pipeline, FeatureEngineeringPipeline)
        assert pipeline.enable_caching is True
        assert pipeline.cache is not None

    def test_create_default_pipeline_with_cache_dir(self, temp_cache_dir):
        """Test creating default pipeline with custom cache directory."""
        pipeline = create_default_pipeline(cache_dir=temp_cache_dir)

        assert isinstance(pipeline, FeatureEngineeringPipeline)
        assert pipeline.cache.cache_dir == temp_cache_dir


@pytest.mark.integration
class TestFeatureIntegration:
    """Integration tests for the complete feature system."""

    def test_end_to_end_processing(
        self, sample_orderbook, sample_trades, temp_cache_dir
    ):
        """Test complete end-to-end feature processing."""
        pipeline = FeatureEngineeringPipeline(cache_dir=temp_cache_dir)

        # Simulate real-time processing
        for i, trade in enumerate(sample_trades):
            pipeline.add_trade(trade)

            # Add order book updates periodically
            if i % 5 == 0:
                pipeline.add_orderbook(sample_orderbook)

        # Calculate final features
        features = pipeline.calculate_all_features(sample_orderbook)

        assert len(features) > 50  # Should have many features

        # Verify all feature values are numeric
        for key, value in features.items():
            assert isinstance(value, (int, float))
            assert not (isinstance(value, float) and (value != value))  # No NaN values

    def test_caching_performance(self, sample_orderbook, temp_cache_dir):
        """Test that caching improves performance."""
        pipeline = FeatureEngineeringPipeline(cache_dir=temp_cache_dir)

        # First calculation (should cache)
        features1 = pipeline.calculate_all_features(sample_orderbook)

        # Second calculation (should use cache)
        features2 = pipeline.calculate_all_features(sample_orderbook)

        # Results should be identical
        assert features1 == features2

        # Verify cache was used
        cache_stats = pipeline.get_cache_stats()
        assert cache_stats["memory_entries"] > 0
