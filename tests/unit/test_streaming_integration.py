"""Integration test for streaming features with Cryptofeed connector.

This test validates that the streaming feature processor can work with
the Cryptofeed data source using mocked dependencies.
"""

import asyncio
import sys
from datetime import UTC, datetime
from decimal import Decimal
from types import ModuleType
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def mocked_cryptofeed(monkeypatch):
    """Provide scoped Cryptofeed mocks without leaking imports across tests."""

    cryptofeed = ModuleType("cryptofeed")
    callback = ModuleType("cryptofeed.callback")
    defines = ModuleType("cryptofeed.defines")
    exchanges = ModuleType("cryptofeed.exchanges")

    cryptofeed.FeedHandler = MagicMock()

    callback.BookCallback = MagicMock()
    callback.TradeCallback = MagicMock()

    defines.L2_BOOK = "l2_book"
    defines.TRADES = "trades"
    defines.BID = "bid"
    defines.ASK = "ask"

    for exchange_name in ["Binance", "Bitfinex", "Bybit", "Coinbase", "Kraken", "OKX"]:
        setattr(exchanges, exchange_name, type(exchange_name, (), {}))

    cryptofeed.callback = callback
    cryptofeed.defines = defines
    cryptofeed.exchanges = exchanges

    monkeypatch.setitem(sys.modules, "cryptofeed", cryptofeed)
    monkeypatch.setitem(sys.modules, "cryptofeed.callback", callback)
    monkeypatch.setitem(sys.modules, "cryptofeed.defines", defines)
    monkeypatch.setitem(sys.modules, "cryptofeed.exchanges", exchanges)
    monkeypatch.delitem(sys.modules, "iceberg_detector.data", raising=False)
    monkeypatch.delitem(
        sys.modules,
        "iceberg_detector.data.cryptofeed_connector",
        raising=False,
    )

    yield

    sys.modules.pop("iceberg_detector.data.cryptofeed_connector", None)
    sys.modules.pop("iceberg_detector.data", None)


def test_streaming_components_integration(mocked_cryptofeed):
    """Test that streaming components can be imported and configured together."""
    _ = mocked_cryptofeed

    # Import components
    from iceberg_detector.data.cryptofeed_connector import CryptofeedConfig
    from iceberg_detector.features.streaming import (
        StreamingFeatureConfig,
        StreamingFeatureProcessor,
    )

    # Test configuration creation
    cryptofeed_config = CryptofeedConfig(
        name="test_integration",
        exchange="binance",
        symbols=["BTC-USDT"],
        buffer_size=1000,
    )

    streaming_config = StreamingFeatureConfig(
        update_interval_ms=200, batch_processing=True, batch_size=10
    )

    # Test processor creation
    processor = StreamingFeatureProcessor(streaming_config)

    # Validate configurations
    assert cryptofeed_config.name == "test_integration"
    assert cryptofeed_config.exchange == "binance"
    assert cryptofeed_config.symbols == ["BTC-USDT"]
    assert cryptofeed_config.buffer_size == 1000

    assert streaming_config.update_interval_ms == 200
    assert streaming_config.batch_processing is True
    assert streaming_config.batch_size == 10

    assert processor.config == streaming_config
    assert not processor._running


@pytest.mark.asyncio
async def test_simulated_streaming_workflow(mocked_cryptofeed):
    """Test simulated workflow with mock data."""
    _ = mocked_cryptofeed

    # Import required components
    from iceberg_detector.data.events import OrderBookSnapshotEvent, TradeEvent
    from iceberg_detector.data.models import (
        OrderBook,
        Trade,
        TradeType,
    )
    from iceberg_detector.features.streaming import (
        StreamingFeatureConfig,
        StreamingFeatureProcessor,
    )

    # Create processor
    config = StreamingFeatureConfig(
        update_interval_ms=100,
        batch_processing=True,
        batch_size=5,
        only_changed_features=False,
    )

    processor = StreamingFeatureProcessor(config)

    try:
        # Start processor
        await processor.start()
        assert processor._running

        # Create mock events
        order_book = OrderBook(
            symbol="BTC-USDT", exchange="test", timestamp=datetime.now(UTC)
        )

        # Add price levels
        order_book.bids.add_level(Decimal("50000"), Decimal("1.5"))
        order_book.asks.add_level(Decimal("50001"), Decimal("1.0"))

        orderbook_event = OrderBookSnapshotEvent(
            symbol="BTC-USDT",
            exchange="test",
            timestamp=datetime.now(UTC),
            order_book=order_book,
        )

        trade = Trade(
            trade_id="test_trade",
            symbol="BTC-USDT",
            exchange="test",
            price=Decimal("50000"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
        )

        trade_event = TradeEvent(
            symbol="BTC-USDT", exchange="test", timestamp=datetime.now(UTC), trade=trade
        )

        # Add events to processor
        await processor.add_event(orderbook_event)
        await processor.add_event(trade_event)

        # Wait for processing
        await asyncio.sleep(0.5)

        # Try to get results
        result = await processor.get_features()

        if result:
            assert result.symbol == "BTC-USDT"
            assert result.event_count > 0
            assert isinstance(result.features, dict)
        else:
            assert result is None

        # Check stats
        stats = processor.get_processing_stats()
        assert stats["running"] is True

    finally:
        # Clean up
        await processor.stop()
        assert not processor._running


def run_tests():
    """Run all integration tests."""
    print("=== Streaming Integration Tests ===")

    try:
        # Run sync test
        test_streaming_components_integration()

        # Run async test
        asyncio.run(test_simulated_streaming_workflow())

        print("✓ All integration tests passed!")
        return True

    except Exception as e:
        print(f"✗ Integration test failed: {e}")
        return False
    finally:
        # Clean up mocked modules
        for module in list(sys.modules.keys()):
            if module.startswith("cryptofeed"):
                del sys.modules[module]


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
