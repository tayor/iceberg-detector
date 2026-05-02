"""Example demonstrating rule-based iceberg detection.

This script shows how to use the rule-based detection engine to identify
iceberg orders in market data, including configuration, analysis, and
result interpretation.
"""

import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from iceberg_detector.config.models import (
    DetectionConfig, FeatureConfig, IcebergConfig, load_config
)
from iceberg_detector.data.models import Order, OrderBook, OrderSide, Trade, TradeType, OrderBookSide
from iceberg_detector.features.pipeline import create_default_pipeline
from iceberg_detector.models.detection import ThresholdConfig
from iceberg_detector.models.engine import create_detection_engine
from iceberg_detector.models.rule_based import RuleBasedDetector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_sample_market_data():
    """Create sample market data for demonstration."""
    timestamp = datetime.now(UTC)
    
    # Simulate iceberg on bid side at $50,000 with consistent refills
    iceberg_price = Decimal("50000")
    iceberg_size = Decimal("500")  # Small visible size suggesting iceberg
    
    # Create bid side
    bids = OrderBookSide(side=OrderSide.BUY)
    bids.add_level(iceberg_price, iceberg_size, 1)  # Potential iceberg level
    
    # Add other bid levels
    for i in range(1, 10):
        bids.add_level(
            price=iceberg_price - Decimal(i * 10),
            size=Decimal("1000") + Decimal(i * 100),
            order_count=1
        )
    
    # Create ask side  
    asks = OrderBookSide(side=OrderSide.SELL)
    for i in range(10):
        asks.add_level(
            price=Decimal("50020") + Decimal(i * 10),
            size=Decimal("800") + Decimal(i * 50),
            order_count=1
        )
    
    orderbook = OrderBook(
        symbol="BTCUSDT",
        exchange="binance",
        timestamp=timestamp,
        bids=bids,
        asks=asks
    )
    
    # Create trade history that suggests iceberg behavior
    trades = []
    base_time = timestamp - timedelta(minutes=30)
    
    # Simulate consistent trade sizes at iceberg level
    for i in range(20):
        trade_time = base_time + timedelta(seconds=i * 30)
        
        # Alternate between different trade sizes, with some consistency
        if i % 4 == 0:
            trade_size = Decimal("100")  # Consistent iceberg chunk size
        else:
            trade_size = Decimal("50") + Decimal(i % 3 * 25)
            
        trades.append(Trade(
            trade_id=f"trade_{i}",
            symbol="BTCUSDT",
            exchange="binance",
            price=iceberg_price + Decimal(str((i % 3) - 1)),  # Prices around iceberg level
            size=trade_size,
            side=TradeType.BUY if i % 2 == 0 else TradeType.SELL,
            timestamp=trade_time,
            buyer_order_id=f"buyer_{i}",
            seller_order_id=f"seller_{i}"
        ))
    
    return orderbook, trades


def demonstrate_threshold_configuration():
    """Demonstrate threshold configuration for detection sensitivity."""
    logger.info("=== Threshold Configuration Demo ===")
    
    # Conservative thresholds (fewer false positives)
    conservative_thresholds = ThresholdConfig(
        min_iceberg_size=Decimal("50000"),
        size_consistency_threshold=0.9,
        time_persistence_minutes=30,
        pattern_confidence_threshold=0.8,
        minimum_pattern_count=3
    )
    
    # Aggressive thresholds (more detections, higher false positives)
    aggressive_thresholds = ThresholdConfig(
        min_iceberg_size=Decimal("1000"),
        size_consistency_threshold=0.6,
        time_persistence_minutes=5,
        pattern_confidence_threshold=0.5,
        minimum_pattern_count=1
    )
    
    logger.info("Conservative thresholds:")
    logger.info(f"  Min iceberg size: {conservative_thresholds.min_iceberg_size}")
    logger.info(f"  Size consistency: {conservative_thresholds.size_consistency_threshold}")
    logger.info(f"  Pattern confidence: {conservative_thresholds.pattern_confidence_threshold}")
    
    logger.info("Aggressive thresholds:")
    logger.info(f"  Min iceberg size: {aggressive_thresholds.min_iceberg_size}")
    logger.info(f"  Size consistency: {aggressive_thresholds.size_consistency_threshold}")
    logger.info(f"  Pattern confidence: {aggressive_thresholds.pattern_confidence_threshold}")
    
    return conservative_thresholds, aggressive_thresholds


def demonstrate_rule_based_detection():
    """Demonstrate standalone rule-based detection."""
    logger.info("=== Rule-Based Detection Demo ===")
    
    # Get sample data
    orderbook, trades = create_sample_market_data()
    
    # Create detector with custom thresholds
    thresholds = ThresholdConfig(
        min_iceberg_size=Decimal("100"),  # Low threshold for demo
        pattern_confidence_threshold=0.3,  # Low threshold for demo
        minimum_pattern_count=1
    )
    
    detector = RuleBasedDetector(thresholds)
    
    # Create mock features (normally from feature pipeline)
    features = {
        "volume_clustering_iceberg_probability": 0.7,
        "trade_size_60s_iceberg_probability": 0.6,
        "persistence_iceberg_candidates": 1.5,
        "imbalance_volume_momentum": 0.4,
        "volume_concentration_gini_asymmetry": 0.3,
        "volume_concentration_bid_gini": 0.6,
        "volume_concentration_ask_gini": 0.5
    }
    
    # Run detection
    detections = detector.detect(orderbook, features, trades)
    
    logger.info(f"Found {len(detections)} potential icebergs")
    
    for i, detection in enumerate(detections):
        logger.info(f"Detection {i + 1}:")
        logger.info(f"  Side: {detection.side}")
        logger.info(f"  Price: ${detection.price_level}")
        logger.info(f"  Visible size: {detection.visible_size}")
        logger.info(f"  Estimated total size: {detection.estimated_size}")
        logger.info(f"  Hidden ratio: {detection.hidden_ratio:.2%}")
        logger.info(f"  Confidence: {detection.confidence} ({detection.confidence_score:.2f})")
        logger.info(f"  Patterns: {[p.value for p in detection.patterns]}")
        
        # Show pattern scores
        for pattern, score in detection.pattern_scores.items():
            logger.info(f"    {pattern}: {score:.3f}")
    
    # Get detection statistics
    stats = detector.get_detection_statistics()
    logger.info(f"Detection statistics: {stats}")
    
    return detections


def demonstrate_detection_engine():
    """Demonstrate the full detection engine."""
    logger.info("=== Detection Engine Demo ===")
    
    # Create feature pipeline
    feature_pipeline = create_default_pipeline(cache_dir=Path("./data/demo_cache"))
    
    # Create detection configuration
    detection_config = DetectionConfig(
        enable_rule_based=True,
        min_iceberg_size=Decimal("100"),
        pattern_confidence_threshold=0.3,
        enable_pattern_matching=True,
        enable_fp_reduction=True
    )
    
    # Create detection engine
    engine = create_detection_engine(feature_pipeline, detection_config)
    
    # Get sample data
    orderbook, trades = create_sample_market_data()
    
    # Analyze market data
    result = engine.analyze_market_data(orderbook, trades)
    
    logger.info(f"Analysis completed in {result.processing_time_ms:.2f}ms")
    logger.info(f"Memory usage: {result.memory_usage_mb:.2f}MB")
    logger.info(f"Features calculated: {result.feature_count}")
    logger.info(f"Icebergs detected: {result.detection_count}")
    
    if result.has_detections:
        logger.info("Detected icebergs:")
        for detection in result.icebergs_detected:
            logger.info(f"  {detection.side} ${detection.price_level}: "
                       f"{detection.estimated_size} (confidence: {detection.confidence_score:.2f})")
    
    # Show feature summary
    logger.info("Key features:")
    for feature, value in result.feature_summary.items():
        logger.info(f"  {feature}: {value:.3f}")
    
    return result


def demonstrate_historical_analysis():
    """Demonstrate historical data analysis."""
    logger.info("=== Historical Analysis Demo ===")
    
    # Create feature pipeline
    feature_pipeline = create_default_pipeline()
    
    # Create detection engine
    engine = create_detection_engine(feature_pipeline)
    
    # Generate historical data
    orderbooks = []
    all_trades = []
    base_time = datetime.now(UTC) - timedelta(hours=2)
    
    for i in range(10):  # 10 time points
        timestamp = base_time + timedelta(minutes=i * 10)
        
        # Create orderbook with slight variations
        bids = OrderBookSide(side=OrderSide.BUY)
        for j in range(5):
            bids.add_level(
                price=Decimal("50000") - Decimal(j * 10) + Decimal(i % 3),
                size=Decimal("500") + Decimal(i * 50),
                order_count=1
            )
        
        asks = OrderBookSide(side=OrderSide.SELL)
        for j in range(5):
            asks.add_level(
                price=Decimal("50020") + Decimal(j * 10) + Decimal(i % 3),
                size=Decimal("400") + Decimal(i * 40),
                order_count=1
            )
        
        orderbook = OrderBook(
            symbol="BTCUSDT",
            exchange="binance",
            timestamp=timestamp,
            bids=bids,
            asks=asks
        )
        orderbooks.append(orderbook)
        
        # Add trades for this period
        for j in range(5):
            trade_time = timestamp + timedelta(seconds=j * 30)
            trade = Trade(
                trade_id=f"trade_{i}_{j}",
                symbol="BTCUSDT",
                exchange="binance",
                price=Decimal("50000") + Decimal(j % 3),
                size=Decimal("100"),
                side=TradeType.BUY if j % 2 == 0 else TradeType.SELL,
                timestamp=trade_time,
                buyer_order_id=f"buyer_{i}_{j}",
                seller_order_id=f"seller_{i}_{j}"
            )
            all_trades.append(trade)
    
    # Run historical analysis
    results = engine.analyze_historical_data(orderbooks, all_trades)
    
    logger.info(f"Analyzed {len(results)} time periods")
    
    total_detections = sum(result.detection_count for result in results)
    avg_processing_time = sum(result.processing_time_ms for result in results) / len(results)
    
    logger.info(f"Total detections across all periods: {total_detections}")
    logger.info(f"Average processing time: {avg_processing_time:.2f}ms")
    
    # Show periods with detections
    periods_with_detections = [r for r in results if r.has_detections]
    logger.info(f"Periods with detections: {len(periods_with_detections)}")
    
    for result in periods_with_detections:
        logger.info(f"  {result.timestamp}: {result.detection_count} icebergs")
    
    return results


def demonstrate_pattern_analysis():
    """Demonstrate individual pattern analysis."""
    logger.info("=== Pattern Analysis Demo ===")
    
    from iceberg_detector.models.rule_based import OrderLevelTracker
    
    # Create order level tracker
    tracker = OrderLevelTracker()
    
    price = Decimal("50000")
    base_time = datetime.now(UTC) - timedelta(minutes=30)
    
    # Simulate iceberg behavior: consistent refills
    logger.info("Simulating iceberg refill pattern...")
    
    refill_times = []
    for i in range(8):
        # Order appears
        appear_time = base_time + timedelta(minutes=i * 3)
        tracker.update_price_level(price, Decimal("500"), appear_time)
        
        # Order gets executed (size goes to 0)
        execute_time = appear_time + timedelta(minutes=1)
        tracker.update_price_level(price, Decimal("0"), execute_time)
        
        # Order refills (iceberg reveals next chunk)
        refill_time = execute_time + timedelta(seconds=30)
        tracker.update_price_level(price, Decimal("500"), refill_time)
        refill_times.append(refill_time)
        
        # Add some trades
        tracker.update_trade_execution(price, Decimal("100"), execute_time)
    
    # Analyze patterns
    refill_signal = tracker.get_refill_pattern(price, window_minutes=30)
    persistence_signal = tracker.get_persistence_pattern(price, window_minutes=30)
    
    logger.info("Refill pattern analysis:")
    logger.info(f"  Strength: {refill_signal.strength:.3f}")
    logger.info(f"  Confidence: {refill_signal.confidence:.3f}")
    logger.info(f"  Supporting data: {refill_signal.supporting_data}")
    
    logger.info("Persistence pattern analysis:")
    logger.info(f"  Strength: {persistence_signal.strength:.3f}")
    logger.info(f"  Confidence: {persistence_signal.confidence:.3f}")
    logger.info(f"  Supporting data: {persistence_signal.supporting_data}")
    
    return refill_signal, persistence_signal


def main():
    """Main demonstration function."""
    logger.info("Starting Rule-Based Iceberg Detection Demonstration")
    logger.info("=" * 60)
    
    try:
        # 1. Threshold configuration
        demonstrate_threshold_configuration()
        print()
        
        # 2. Rule-based detection
        detections = demonstrate_rule_based_detection()
        print()
        
        # 3. Detection engine
        result = demonstrate_detection_engine()
        print()
        
        # 4. Historical analysis
        historical_results = demonstrate_historical_analysis()
        print()
        
        # 5. Pattern analysis
        pattern_signals = demonstrate_pattern_analysis()
        print()
        
        logger.info("=== Summary ===")
        logger.info(f"Standalone detection found: {len(detections)} icebergs")
        logger.info(f"Engine detection found: {result.detection_count} icebergs")
        logger.info(f"Historical analysis: {len(historical_results)} periods analyzed")
        
        if detections:
            max_confidence = max(d.confidence_score for d in detections)
            logger.info(f"Highest confidence detection: {max_confidence:.3f}")
            
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        raise


if __name__ == "__main__":
    main()