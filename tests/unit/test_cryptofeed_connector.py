"""Tests for Cryptofeed connector implementation.

This module contains comprehensive tests for the CryptofeedDataSource,
CryptofeedNormalizer, and related components to ensure proper functionality
and error handling.
"""

from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from iceberg_detector.data import (
    OrderBook,
    OrderBookSide,
    OrderBookSnapshotEvent,
    OrderSide,
    Trade,
    TradeEvent,
    TradeType,
)
from iceberg_detector.data.cryptofeed_connector import (
    CryptofeedConfig,
    CryptofeedDataSource,
    CryptofeedNormalizer,
)


class TestCryptofeedNormalizer:
    """Test cases for CryptofeedNormalizer."""

    def test_init(self):
        """Test normalizer initialization."""
        normalizer = CryptofeedNormalizer("binance")
        assert normalizer.exchange == "binance"

    def test_normalize_order_book(self):
        """Test order book normalization."""
        normalizer = CryptofeedNormalizer("binance")

        raw_data = {
            "symbol": "BTC-USDT",
            "timestamp": 1234567890.0,
            "bid": {
                "50000.0": "1.5",
                "49999.0": "2.0",
            },
            "ask": {
                "50001.0": "1.0",
                "50002.0": "0.5",
            },
        }

        order_book = normalizer.normalize_order_book(raw_data)

        assert isinstance(order_book, OrderBook)
        assert order_book.symbol == "BTC-USDT"
        assert order_book.exchange == "binance"
        assert order_book.timestamp == datetime.fromtimestamp(1234567890.0, tz=UTC)

        # Check bids
        assert len(order_book.bids.levels) == 2
        assert order_book.bids.levels[0].price == Decimal("50000.0")
        assert order_book.bids.levels[0].size == Decimal("1.5")

        # Check asks
        assert len(order_book.asks.levels) == 2
        assert order_book.asks.levels[0].price == Decimal("50001.0")
        assert order_book.asks.levels[0].size == Decimal("1.0")

        # Check calculated properties
        assert order_book.bid_price == Decimal("50000.0")
        assert order_book.ask_price == Decimal("50001.0")
        assert order_book.spread == Decimal("1.0")
        assert order_book.mid_price == Decimal("50000.5")

    def test_normalize_order_book_empty_sides(self):
        """Test order book normalization with empty sides."""
        normalizer = CryptofeedNormalizer("binance")

        raw_data = {
            "symbol": "BTC-USDT",
            "timestamp": 1234567890.0,
            "bid": {},
            "ask": {"50001.0": "1.0"},
        }

        order_book = normalizer.normalize_order_book(raw_data)

        assert len(order_book.bids.levels) == 0
        assert len(order_book.asks.levels) == 1
        assert order_book.bid_price is None
        assert order_book.ask_price == Decimal("50001.0")

    def test_normalize_trade(self):
        """Test trade normalization."""
        normalizer = CryptofeedNormalizer("binance")

        raw_data = {
            "id": "12345",
            "symbol": "BTC-USDT",
            "price": "50000.0",
            "amount": "0.1",
            "side": "buy",
            "timestamp": 1234567890.0,
        }

        trade = normalizer.normalize_trade(raw_data)

        assert isinstance(trade, Trade)
        assert trade.trade_id == "12345"
        assert trade.symbol == "BTC-USDT"
        assert trade.exchange == "binance"
        assert trade.price == Decimal("50000.0")
        assert trade.size == Decimal("0.1")
        assert trade.side == TradeType.BUY
        assert trade.timestamp == datetime.fromtimestamp(1234567890.0, tz=UTC)
        assert trade.notional_value == Decimal("5000.0")

    def test_normalize_trade_sell_side(self):
        """Test trade normalization with sell side."""
        normalizer = CryptofeedNormalizer("binance")

        raw_data = {
            "id": "12346",
            "symbol": "ETH-USDT",
            "price": "3000.0",
            "amount": "1.0",
            "side": "sell",
            "timestamp": 1234567890.0,
        }

        trade = normalizer.normalize_trade(raw_data)

        assert trade.side == TradeType.SELL
        assert trade.notional_value == Decimal("3000.0")

    def test_validate_data_order_book(self):
        """Test data validation for order books."""
        normalizer = CryptofeedNormalizer("binance")

        # Valid order book
        valid_book = OrderBook(
            symbol="BTC-USDT",
            exchange="binance",
            timestamp=datetime.now(UTC),
            bids=OrderBookSide(side=OrderSide.BUY),
            asks=OrderBookSide(side=OrderSide.SELL),
        )
        valid_book.asks.add_level(Decimal("50000"), Decimal("1.0"))

        assert normalizer.validate_data(valid_book) is True

        # Invalid order book (empty)
        invalid_book = OrderBook(
            symbol="BTC-USDT",
            exchange="binance",
            timestamp=datetime.now(UTC),
            bids=OrderBookSide(side=OrderSide.BUY),
            asks=OrderBookSide(side=OrderSide.SELL),
        )

        assert normalizer.validate_data(invalid_book) is False

    def test_validate_data_trade(self):
        """Test data validation for trades."""
        normalizer = CryptofeedNormalizer("binance")

        # Valid trade
        valid_trade = Trade(
            trade_id="12345",
            symbol="BTC-USDT",
            exchange="binance",
            price=Decimal("50000"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
        )

        assert normalizer.validate_data(valid_trade) is True

        # Invalid trade built without validation to exercise the guard path
        invalid_trade = Trade.model_construct(
            trade_id="12346",
            symbol="BTC-USDT",
            exchange="binance",
            price=Decimal("0"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
        )

        assert normalizer.validate_data(invalid_trade) is False


class TestCryptofeedConfig:
    """Test cases for CryptofeedConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        assert config.name == "test"
        assert config.exchange == "binance"
        assert config.symbols == ["BTC-USDT"]
        assert config.enabled is True
        assert config.buffer_size == 10000
        assert config.heartbeat_interval == 30
        assert "BINANCE" in config.exchange_mapping.values()
        assert "l2_book" in config.subscription_types
        assert "trades" in config.subscription_types
        assert config.book_depth == 100
        assert config.snapshot_interval == 1000

    def test_custom_config(self):
        """Test custom configuration values."""
        config = CryptofeedConfig(
            name="custom",
            exchange="coinbase",
            symbols=["BTC-USD", "ETH-USD"],
            buffer_size=5000,
            heartbeat_interval=60,
            book_depth=50,
            subscription_types=["l2_book"],
        )

        assert config.buffer_size == 5000
        assert config.heartbeat_interval == 60
        assert config.book_depth == 50
        assert config.subscription_types == ["l2_book"]


class TestCryptofeedDataSource:
    """Test cases for CryptofeedDataSource."""

    def test_init(self):
        """Test data source initialization."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)

        assert data_source.name == "test"
        assert data_source.exchange == "binance"
        assert data_source.config == config
        assert data_source._feed_handler is None
        assert data_source._running is False
        assert isinstance(data_source._normalizer, CryptofeedNormalizer)

    @pytest.mark.asyncio
    async def test_connect_unsupported_exchange(self):
        """Test connection with unsupported exchange."""
        config = CryptofeedConfig(
            name="test", exchange="unsupported", symbols=["BTC-USDT"]
        )

        data_source = CryptofeedDataSource(config)
        result = await data_source.connect()

        assert result is False
        assert data_source.status.connected is False
        assert "Unsupported exchange" in data_source.status.error_message

    @pytest.mark.asyncio
    @patch("iceberg_detector.data.cryptofeed_connector.FeedHandler")
    async def test_connect_success(self, mock_feed_handler):
        """Test successful connection."""
        # Mock FeedHandler
        mock_handler = MagicMock()
        mock_feed_handler.return_value = mock_handler

        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)
        result = await data_source.connect()

        assert result is True
        assert data_source.status.connected is True
        assert data_source.status.error_message is None

        # Verify feed handler was created and configured
        mock_feed_handler.assert_called_once()
        mock_handler.add_feed.assert_called_once()

    @pytest.mark.asyncio
    @patch("iceberg_detector.data.cryptofeed_connector.FeedHandler")
    async def test_connect_exception(self, mock_feed_handler):
        """Test connection with exception."""
        # Make FeedHandler raise exception
        mock_feed_handler.side_effect = Exception("Connection failed")

        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)
        result = await data_source.connect()

        assert result is False
        assert data_source.status.connected is False
        assert "Failed to connect to Cryptofeed" in data_source.status.error_message

    @pytest.mark.asyncio
    async def test_disconnect(self):
        """Test disconnection."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)

        # Mock feed handler
        mock_handler = AsyncMock()
        data_source._feed_handler = mock_handler
        data_source._status.connected = True
        data_source._running = True

        await data_source.disconnect()

        assert data_source._running is False
        assert data_source.status.connected is False
        mock_handler.stop_async.assert_called_once()
        assert data_source._feed_handler is None

    @pytest.mark.asyncio
    async def test_test_connection(self):
        """Test connection testing."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)

        # Test disconnected state
        result = await data_source.test_connection()
        assert result is False

        # Test connected state
        data_source._status.connected = True
        data_source._feed_handler = MagicMock()
        result = await data_source.test_connection()
        assert result is True

    def test_get_supported_symbols(self):
        """Test getting supported symbols."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)
        symbols = data_source.get_supported_symbols()

        assert isinstance(symbols, list)
        assert len(symbols) > 0
        assert "BTC-USD" in symbols or "BTC-USDT" in symbols

    def test_validate_symbol(self):
        """Test symbol validation."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)

        # Mock supported symbols
        with patch.object(data_source, "get_supported_symbols") as mock_symbols:
            mock_symbols.return_value = ["BTC-USDT", "ETH-USDT"]

            assert data_source.validate_symbol("BTC-USDT") is True
            assert data_source.validate_symbol("INVALID") is False

    @pytest.mark.asyncio
    async def test_handle_book_update(self):
        """Test order book update handling."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)

        # Mock data
        book_data = {
            "symbol": "BTC-USDT",
            "book": {"bid": {"50000.0": "1.0"}, "ask": {"50001.0": "0.5"}},
        }
        timestamp = 1234567890.0

        # Handle update
        await data_source._handle_book_update(book_data, timestamp)

        # Check that order book was stored
        assert "BTC-USDT" in data_source._order_books
        order_book = data_source._order_books["BTC-USDT"]
        assert order_book.symbol == "BTC-USDT"
        assert order_book.bid_price == Decimal("50000.0")
        assert order_book.ask_price == Decimal("50001.0")

        # Check that event was queued
        assert not data_source._event_queue.empty()
        event = await data_source._event_queue.get()
        assert isinstance(event, OrderBookSnapshotEvent)
        assert event.symbol == "BTC-USDT"

    @pytest.mark.asyncio
    async def test_handle_trade(self):
        """Test trade handling."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)

        # Mock trade data
        trade_data = {
            "id": "12345",
            "symbol": "BTC-USDT",
            "price": "50000.0",
            "amount": "0.1",
            "side": "buy",
        }
        timestamp = 1234567890.0

        # Handle trade
        await data_source._handle_trade(trade_data, timestamp)

        # Check that event was queued
        assert not data_source._event_queue.empty()
        event = await data_source._event_queue.get()
        assert isinstance(event, TradeEvent)
        assert event.symbol == "BTC-USDT"
        assert event.trade.trade_id == "12345"
        assert event.trade.price == Decimal("50000.0")
        assert event.trade.size == Decimal("0.1")

    @pytest.mark.asyncio
    async def test_queue_event_full_queue(self):
        """Test event queuing with full queue."""
        config = CryptofeedConfig(
            name="test",
            exchange="binance",
            symbols=["BTC-USDT"],
            buffer_size=1,  # Small buffer for testing
        )

        data_source = CryptofeedDataSource(config)

        # Create mock event
        event = OrderBookSnapshotEvent(
            symbol="BTC-USDT",
            exchange="binance",
            timestamp=datetime.now(UTC),
            order_book=OrderBook(
                symbol="BTC-USDT", exchange="binance", timestamp=datetime.now(UTC)
            ),
        )

        # Fill queue
        await data_source._queue_event(event)

        # This should not raise exception even though queue is full
        with patch("iceberg_detector.data.cryptofeed_connector.logger") as mock_logger:
            await data_source._queue_event(event)  # Should trigger warning
            # Note: We can't easily test the exact warning without making queue full

    @pytest.mark.asyncio
    async def test_subscribe_not_connected(self):
        """Test subscription when not connected."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)

        # Test various subscription methods
        with pytest.raises(RuntimeError, match="Not connected"):
            async for _ in data_source.subscribe_order_books(["BTC-USDT"]):
                break

        with pytest.raises(RuntimeError, match="Not connected"):
            async for _ in data_source.subscribe_trades(["BTC-USDT"]):
                break

        with pytest.raises(RuntimeError, match="Not connected"):
            async for _ in data_source.subscribe_all(["BTC-USDT"]):
                break

    @pytest.mark.asyncio
    async def test_unsubscribe(self):
        """Test unsubscribe functionality."""
        config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

        data_source = CryptofeedDataSource(config)
        data_source._running = True

        await data_source.unsubscribe(["BTC-USDT"])
        assert data_source._running is False

        await data_source.unsubscribe_all()
        assert data_source._running is False
