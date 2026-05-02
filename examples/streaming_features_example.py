"""Example demonstrating streaming feature computation with real-time data.

This example shows how to combine the Cryptofeed data source with the streaming
feature processor to compute iceberg detection features in real-time.
"""

import asyncio
import logging
from datetime import datetime

from iceberg_detector.data import (
    CryptofeedConfig,
    CryptofeedDataSource,
    OrderBookSnapshotEvent,
    TradeEvent,
)
from iceberg_detector.features import (
    StreamingFeatureConfig,
    StreamingFeatureProcessor,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def run_streaming_features_demo():
    """Demonstrate streaming feature computation with live data."""
    
    logger.info("=== Streaming Features Demo ===")
    
    # Configure Cryptofeed data source
    cryptofeed_config = CryptofeedConfig(
        name="binance_streaming",
        exchange="binance",
        symbols=["BTC-USDT"],  # Start with one symbol for demo
        buffer_size=1000,
        heartbeat_interval=30,
        subscription_types=["l2_book", "trades"]
    )
    
    # Configure streaming feature processor
    streaming_config = StreamingFeatureConfig(
        update_interval_ms=500,  # Update every 500ms
        window_sizes=[30, 60, 300],  # 30s, 1min, 5min windows
        max_history_items=5000,
        batch_processing=True,
        batch_size=10,
        only_changed_features=True,
        feature_change_threshold=0.01  # 1% change threshold
    )
    
    # Create data source and feature processor
    data_source = CryptofeedDataSource(cryptofeed_config)
    feature_processor = StreamingFeatureProcessor(streaming_config)
    
    try:
        # Start feature processor
        await feature_processor.start()
        logger.info("Started streaming feature processor")
        
        # Connect to data source
        logger.info("Connecting to Binance...")
        connected = await data_source.connect()
        
        if not connected:
            logger.error("Failed to connect to Binance")
            return
            
        logger.info("Connected! Starting streaming demo...")
        
        # Track statistics
        event_count = 0
        feature_result_count = 0
        max_events = 200  # Limit for demo
        
        # Start background task to consume feature results
        feature_consumer_task = asyncio.create_task(
            consume_feature_results(feature_processor)
        )
        
        # Stream market data and feed to feature processor
        async for event in data_source.subscribe_all(cryptofeed_config.symbols):
            event_count += 1
            
            # Add event to feature processor
            await feature_processor.add_event(event)
            
            # Log interesting events
            if isinstance(event, OrderBookSnapshotEvent):
                order_book = event.order_book
                logger.info(
                    f"Order Book Update: {event.symbol} - "
                    f"Bid: {order_book.bid_price}, Ask: {order_book.ask_price}, "
                    f"Spread: {order_book.spread}"
                )
                
            elif isinstance(event, TradeEvent):
                trade = event.trade
                logger.info(
                    f"Trade: {event.symbol} - "
                    f"{trade.side} {trade.size} @ {trade.price} "
                    f"(Value: ${trade.notional_value})"
                )
            
            # Stop after max events for demo
            if event_count >= max_events:
                logger.info(f"Processed {max_events} events, stopping demo...")
                break
                
        # Cancel feature consumer
        feature_consumer_task.cancel()
        try:
            await feature_consumer_task
        except asyncio.CancelledError:
            pass
            
    except KeyboardInterrupt:
        logger.info("Demo interrupted by user")
    except Exception as e:
        logger.error(f"Error in streaming demo: {e}")
    finally:
        # Cleanup
        await feature_processor.stop()
        await data_source.disconnect()
        
        # Print final statistics
        stats = feature_processor.get_processing_stats()
        logger.info("=== Final Statistics ===")
        logger.info(f"Events processed: {stats.get('events_processed', 0)}")
        logger.info(f"Batches processed: {stats.get('batches_processed', 0)}")
        logger.info(f"Errors: {stats.get('error_count', 0)}")
        logger.info(f"Symbols tracked: {stats.get('symbol_count', 0)}")
        

async def consume_feature_results(feature_processor: StreamingFeatureProcessor):
    """Background task to consume and display feature results.
    
    Args:
        feature_processor: The streaming feature processor
    """
    logger.info("Started feature result consumer")
    
    result_count = 0
    
    try:
        while True:
            # Get feature results
            result = await feature_processor.get_features()
            
            if result is None:
                await asyncio.sleep(0.1)
                continue
                
            result_count += 1
            
            # Display interesting features
            features = result.features
            symbol = result.symbol
            
            # Extract key iceberg-related features
            key_features = {}
            for feature_name, value in features.items():
                if any(keyword in feature_name.lower() for keyword in 
                      ['iceberg', 'imbalance', 'clustering', 'persistence']):
                    key_features[feature_name] = value
                    
            if key_features:
                logger.info(
                    f"Features [{symbol}] (#{result_count}): "
                    f"Computation: {result.computation_time_ms:.1f}ms, "
                    f"Events: {result.event_count}, "
                    f"Quality: {result.feature_quality_score:.2f}"
                )
                
                # Display top 5 features
                sorted_features = sorted(
                    key_features.items(), 
                    key=lambda x: abs(x[1]), 
                    reverse=True
                )[:5]
                
                for feature_name, value in sorted_features:
                    logger.info(f"  {feature_name}: {value:.4f}")
                    
    except asyncio.CancelledError:
        logger.info(f"Feature consumer stopped after {result_count} results")


async def run_feature_processor_only():
    """Demo the feature processor with simulated data."""
    
    logger.info("=== Feature Processor Only Demo ===")
    
    # Configure feature processor
    config = StreamingFeatureConfig(
        update_interval_ms=200,
        batch_processing=True,
        batch_size=5,
        only_changed_features=False
    )
    
    processor = StreamingFeatureProcessor(config)
    
    try:
        # Start processor
        await processor.start()
        logger.info("Started feature processor")
        
        # Simulate market data events
        from iceberg_detector.data import (
            OrderBook, 
            OrderBookSide, 
            OrderSide, 
            Trade, 
            TradeType
        )
        from decimal import Decimal
        from datetime import UTC
        
        # Create simulated events
        for i in range(20):
            # Create order book
            order_book = OrderBook(
                symbol="BTC-USDT",
                exchange="simulated",
                timestamp=datetime.now(UTC)
            )
            
            # Add some price levels
            order_book.bids.add_level(Decimal("50000"), Decimal("1.5"))
            order_book.bids.add_level(Decimal("49999"), Decimal("2.0"))
            order_book.asks.add_level(Decimal("50001"), Decimal("1.0"))
            order_book.asks.add_level(Decimal("50002"), Decimal("0.5"))
            
            # Create order book event
            orderbook_event = OrderBookSnapshotEvent(
                symbol="BTC-USDT",
                exchange="simulated",
                timestamp=datetime.now(UTC),
                order_book=order_book
            )
            
            # Create trade
            trade = Trade(
                trade_id=f"trade_{i}",
                symbol="BTC-USDT",
                exchange="simulated",
                price=Decimal("50000"),
                size=Decimal("0.1"),
                side=TradeType.BUY,
                timestamp=datetime.now(UTC)
            )
            
            # Create trade event
            trade_event = TradeEvent(
                symbol="BTC-USDT",
                exchange="simulated",
                timestamp=datetime.now(UTC),
                trade=trade
            )
            
            # Add events to processor
            await processor.add_event(orderbook_event)
            await processor.add_event(trade_event)
            
            logger.info(f"Added simulated events {i+1}/20")
            await asyncio.sleep(0.1)
            
        # Wait for processing and get results
        await asyncio.sleep(2)
        
        result_count = 0
        while True:
            result = await processor.get_features()
            if result is None:
                break
                
            result_count += 1
            logger.info(
                f"Result {result_count}: {len(result.features)} features, "
                f"Quality: {result.feature_quality_score:.2f}"
            )
            
        logger.info(f"Processed {result_count} feature results")
        
    except Exception as e:
        logger.error(f"Error in feature processor demo: {e}")
    finally:
        await processor.stop()


async def main():
    """Run streaming features examples."""
    logger.info("=== Streaming Features Examples ===")
    
    # Choose which example to run
    examples = {
        "1": ("Live streaming with Cryptofeed", run_streaming_features_demo),
        "2": ("Feature processor with simulated data", run_feature_processor_only),
    }
    
    print("\nAvailable examples:")
    for key, (description, _) in examples.items():
        print(f"{key}. {description}")
    
    choice = input("\nEnter example number (1-2): ").strip()
    
    if choice in examples:
        description, example_func = examples[choice]
        print(f"\nRunning: {description}")
        print("=" * 50)
        
        try:
            await example_func()
        except KeyboardInterrupt:
            print("\nExample interrupted by user")
        except Exception as e:
            logger.error(f"Example failed: {e}")
            
    else:
        print("Invalid choice. Running simulated demo...")
        await run_feature_processor_only()


if __name__ == "__main__":
    print("Streaming Feature Computation Example")
    print("=" * 50)
    print("This example demonstrates real-time feature computation")
    print("for iceberg detection using streaming market data.")
    print("Use Ctrl+C to stop the demo.")
    print()
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExample terminated by user")
    except Exception as e:
        print(f"Example failed: {e}")