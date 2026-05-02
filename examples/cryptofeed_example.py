"""Example demonstrating Cryptofeed integration for real-time data streaming.

This example shows how to set up and use the CryptofeedDataSource to stream
live order book updates and trades from cryptocurrency exchanges.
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

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def stream_binance_data():
    """Stream live data from Binance exchange."""
    
    # Configure Cryptofeed data source
    config = CryptofeedConfig(
        name="binance_live",
        exchange="binance",
        symbols=["BTC-USDT", "ETH-USDT"],
        buffer_size=1000,
        heartbeat_interval=30,
        subscription_types=["l2_book", "trades"]
    )
    
    # Create data source
    data_source = CryptofeedDataSource(config)
    
    try:
        # Connect to exchange
        logger.info("Connecting to Binance...")
        connected = await data_source.connect()
        
        if not connected:
            logger.error("Failed to connect to Binance")
            return
        
        logger.info("Connected! Starting data stream...")
        
        # Stream all market data
        event_count = 0
        max_events = 100  # Limit for demo
        
        async for event in data_source.subscribe_all(config.symbols):
            event_count += 1
            
            if isinstance(event, OrderBookSnapshotEvent):
                order_book = event.order_book
                logger.info(
                    f"Order Book {event.symbol}: "
                    f"Bid={order_book.bid_price}, Ask={order_book.ask_price}, "
                    f"Spread={order_book.spread}"
                )
                
            elif isinstance(event, TradeEvent):
                trade = event.trade
                logger.info(
                    f"Trade {event.symbol}: "
                    f"Price={trade.price}, Size={trade.size}, "
                    f"Side={trade.side}, Value={trade.notional_value}"
                )
            
            # Stop after max events for demo
            if event_count >= max_events:
                logger.info(f"Reached {max_events} events, stopping...")
                break
                
    except KeyboardInterrupt:
        logger.info("Stream interrupted by user")
    except Exception as e:
        logger.error(f"Error in data stream: {e}")
    finally:
        # Disconnect
        await data_source.disconnect()
        logger.info("Disconnected from Binance")


async def stream_order_books_only():
    """Stream only order book updates from Coinbase."""
    
    config = CryptofeedConfig(
        name="coinbase_books",
        exchange="coinbase",
        symbols=["BTC-USD", "ETH-USD"],
        subscription_types=["l2_book"]  # Only order books
    )
    
    data_source = CryptofeedDataSource(config)
    
    try:
        logger.info("Connecting to Coinbase for order book data...")
        connected = await data_source.connect()
        
        if not connected:
            logger.error("Failed to connect to Coinbase")
            return
        
        logger.info("Connected! Streaming order books...")
        
        event_count = 0
        async for event in data_source.subscribe_order_books(config.symbols):
            if isinstance(event, OrderBookSnapshotEvent):
                order_book = event.order_book
                
                # Calculate order book metrics
                total_bid_volume = order_book.bids.total_size
                total_ask_volume = order_book.asks.total_size
                
                logger.info(
                    f"[{event.symbol}] Bid Volume: {total_bid_volume}, "
                    f"Ask Volume: {total_ask_volume}, "
                    f"Mid Price: {order_book.mid_price}"
                )
                
                event_count += 1
                if event_count >= 50:  # Limit for demo
                    break
                    
    except Exception as e:
        logger.error(f"Error streaming order books: {e}")
    finally:
        await data_source.disconnect()


async def stream_trades_only():
    """Stream only trade executions from Kraken."""
    
    config = CryptofeedConfig(
        name="kraken_trades",
        exchange="kraken",
        symbols=["BTC-USD", "ETH-USD"],
        subscription_types=["trades"]  # Only trades
    )
    
    data_source = CryptofeedDataSource(config)
    
    try:
        logger.info("Connecting to Kraken for trade data...")
        connected = await data_source.connect()
        
        if not connected:
            logger.error("Failed to connect to Kraken")
            return
        
        logger.info("Connected! Streaming trades...")
        
        trade_count = 0
        volume_by_symbol = {}
        
        async for event in data_source.subscribe_trades(config.symbols):
            if isinstance(event, TradeEvent):
                trade = event.trade
                symbol = event.symbol
                
                # Track volume by symbol
                if symbol not in volume_by_symbol:
                    volume_by_symbol[symbol] = 0
                volume_by_symbol[symbol] += float(trade.notional_value)
                
                logger.info(
                    f"Trade: {symbol} - {trade.side} {trade.size} @ {trade.price} "
                    f"(Total volume: ${volume_by_symbol[symbol]:.2f})"
                )
                
                trade_count += 1
                if trade_count >= 30:  # Limit for demo
                    break
                    
    except Exception as e:
        logger.error(f"Error streaming trades: {e}")
    finally:
        await data_source.disconnect()


async def test_connection_handling():
    """Test connection error handling and status reporting."""
    
    # Use invalid exchange to test error handling
    config = CryptofeedConfig(
        name="test_invalid",
        exchange="invalid_exchange",
        symbols=["BTC-USD"]
    )
    
    data_source = CryptofeedDataSource(config)
    
    # Test connection failure
    logger.info("Testing connection to invalid exchange...")
    connected = await data_source.connect()
    
    if not connected:
        logger.info(f"Expected failure: {data_source.status.error_message}")
    
    # Test with valid exchange but invalid symbols
    config.exchange = "binance"
    config.symbols = ["INVALID-SYMBOL"]
    
    data_source = CryptofeedDataSource(config)
    logger.info("Testing with invalid symbols...")
    
    try:
        connected = await data_source.connect()
        if connected:
            logger.info("Connected, testing symbol validation...")
            
            # Test symbol validation
            valid = data_source.validate_symbol("BTC-USDT")
            invalid = data_source.validate_symbol("INVALID-SYMBOL")
            
            logger.info(f"BTC-USDT valid: {valid}")
            logger.info(f"INVALID-SYMBOL valid: {invalid}")
            
            # Test supported symbols
            supported = data_source.get_supported_symbols()
            logger.info(f"Supported symbols: {supported[:5]}...")  # Show first 5
            
    except Exception as e:
        logger.error(f"Expected error with invalid symbols: {e}")
    finally:
        await data_source.disconnect()


async def main():
    """Run Cryptofeed examples."""
    logger.info("=== Cryptofeed Integration Examples ===")
    
    # Choose which example to run
    examples = {
        "1": ("Stream from Binance (mixed data)", stream_binance_data),
        "2": ("Stream order books from Coinbase", stream_order_books_only),
        "3": ("Stream trades from Kraken", stream_trades_only),
        "4": ("Test connection handling", test_connection_handling),
    }
    
    print("\nAvailable examples:")
    for key, (description, _) in examples.items():
        print(f"{key}. {description}")
    
    choice = input("\nEnter example number (1-4): ").strip()
    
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
        print("Invalid choice. Running connection test...")
        await test_connection_handling()


if __name__ == "__main__":
    # Note: This example requires active internet connection and
    # may not work in all environments due to exchange API restrictions
    print("Cryptofeed Real-time Data Streaming Example")
    print("=" * 50)
    print("WARNING: This example requires internet connection and may")
    print("encounter rate limits or restrictions from exchanges.")
    print("Use Ctrl+C to stop streaming.")
    print()
    
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExample terminated by user")
    except Exception as e:
        print(f"Example failed: {e}")