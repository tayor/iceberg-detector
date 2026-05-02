"""Unit tests for core data models."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from iceberg_detector.data import (
    Order,
    OrderBook,
    OrderBookSide,
    OrderSide,
    PriceLevel,
    Trade,
    TradeType,
)


class TestOrder:
    """Test cases for Order model."""

    def test_order_creation_valid(self):
        """Test valid order creation."""
        order = Order(
            order_id="12345",
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            price=Decimal("50000.00"),
            size=Decimal("0.1"),
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

        assert order.order_id == "12345"
        assert order.symbol == "BTCUSDT"
        assert order.side == OrderSide.BUY
        assert order.price == Decimal("50000.00")
        assert order.size == Decimal("0.1")
        assert order.remaining_size == Decimal("0.1")
        assert not order.is_fully_filled
        assert order.fill_ratio == 0.0

    def test_order_with_fill(self):
        """Test order with partial fill."""
        order = Order(
            order_id="12345",
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            price=Decimal("50000.00"),
            size=Decimal("0.1"),
            filled_size=Decimal("0.05"),
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

        assert order.remaining_size == Decimal("0.05")
        assert not order.is_fully_filled
        assert order.fill_ratio == 0.5

    def test_order_fully_filled(self):
        """Test fully filled order."""
        order = Order(
            order_id="12345",
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            price=Decimal("50000.00"),
            size=Decimal("0.1"),
            filled_size=Decimal("0.1"),
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

        assert order.remaining_size == Decimal("0")
        assert order.is_fully_filled
        assert order.fill_ratio == 1.0

    def test_order_invalid_price(self):
        """Test order with invalid price."""
        with pytest.raises(ValidationError):
            Order(
                order_id="12345",
                symbol="BTCUSDT",
                side=OrderSide.BUY,
                price=Decimal("0"),  # Invalid: must be > 0
                size=Decimal("0.1"),
                timestamp=datetime.now(UTC),
                exchange="binance",
            )

    def test_order_invalid_size(self):
        """Test order with invalid size."""
        with pytest.raises(ValidationError):
            Order(
                order_id="12345",
                symbol="BTCUSDT",
                side=OrderSide.BUY,
                price=Decimal("50000.00"),
                size=Decimal("-0.1"),  # Invalid: must be > 0
                timestamp=datetime.now(UTC),
                exchange="binance",
            )

    def test_timestamp_timezone_handling(self):
        """Test timestamp timezone handling."""
        naive_time = datetime(2023, 1, 1, 12, 0, 0)
        order = Order(
            order_id="12345",
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            price=Decimal("50000.00"),
            size=Decimal("0.1"),
            timestamp=naive_time,
            exchange="binance",
        )

        # Should be converted to UTC
        assert order.timestamp.tzinfo == UTC


class TestTrade:
    """Test cases for Trade model."""

    def test_trade_creation_valid(self):
        """Test valid trade creation."""
        trade = Trade(
            trade_id="67890",
            symbol="BTCUSDT",
            price=Decimal("50000.00"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

        assert trade.trade_id == "67890"
        assert trade.symbol == "BTCUSDT"
        assert trade.notional_value == Decimal("5000.00")

    def test_trade_with_order_ids(self):
        """Test trade with order IDs."""
        trade = Trade(
            trade_id="67890",
            symbol="BTCUSDT",
            price=Decimal("50000.00"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
            exchange="binance",
            buyer_order_id="buy123",
            seller_order_id="sell456",
        )

        assert trade.buyer_order_id == "buy123"
        assert trade.seller_order_id == "sell456"


class TestPriceLevel:
    """Test cases for PriceLevel model."""

    def test_price_level_creation(self):
        """Test price level creation."""
        level = PriceLevel(
            price=Decimal("50000.00"), size=Decimal("0.5"), order_count=3
        )

        assert level.price == Decimal("50000.00")
        assert level.size == Decimal("0.5")
        assert level.order_count == 3
        assert not level.is_empty

    def test_empty_price_level(self):
        """Test empty price level detection."""
        level = PriceLevel(price=Decimal("50000.00"), size=Decimal("0"), order_count=0)

        assert level.is_empty


class TestOrderBookSide:
    """Test cases for OrderBookSide model."""

    def test_order_book_side_creation(self):
        """Test order book side creation."""
        side = OrderBookSide(side=OrderSide.BUY)

        assert side.side == OrderSide.BUY
        assert len(side.levels) == 0
        assert side.best_price is None
        assert side.total_size == Decimal("0")
        assert side.total_orders == 0

    def test_add_level_bid_side(self):
        """Test adding levels to bid side (sorted descending)."""
        side = OrderBookSide(side=OrderSide.BUY)

        side.add_level(Decimal("49000"), Decimal("0.1"), 1)
        side.add_level(Decimal("50000"), Decimal("0.2"), 2)
        side.add_level(Decimal("48000"), Decimal("0.3"), 1)

        assert len(side.levels) == 3
        assert side.best_price == Decimal("50000")  # Highest price first for bids
        assert side.levels[0].price == Decimal("50000")
        assert side.levels[1].price == Decimal("49000")
        assert side.levels[2].price == Decimal("48000")

    def test_add_level_ask_side(self):
        """Test adding levels to ask side (sorted ascending)."""
        side = OrderBookSide(side=OrderSide.SELL)

        side.add_level(Decimal("51000"), Decimal("0.1"), 1)
        side.add_level(Decimal("50000"), Decimal("0.2"), 2)
        side.add_level(Decimal("52000"), Decimal("0.3"), 1)

        assert len(side.levels) == 3
        assert side.best_price == Decimal("50000")  # Lowest price first for asks
        assert side.levels[0].price == Decimal("50000")
        assert side.levels[1].price == Decimal("51000")
        assert side.levels[2].price == Decimal("52000")

    def test_update_existing_level(self):
        """Test updating existing price level."""
        side = OrderBookSide(side=OrderSide.BUY)

        side.add_level(Decimal("50000"), Decimal("0.1"), 1)
        side.add_level(Decimal("50000"), Decimal("0.2"), 2)  # Update same price

        assert len(side.levels) == 1
        assert side.levels[0].size == Decimal("0.2")
        assert side.levels[0].order_count == 2

    def test_remove_level(self):
        """Test removing price level."""
        side = OrderBookSide(side=OrderSide.BUY)

        side.add_level(Decimal("50000"), Decimal("0.1"), 1)
        side.add_level(Decimal("49000"), Decimal("0.2"), 2)

        removed = side.remove_level(Decimal("50000"))
        assert removed is True
        assert len(side.levels) == 1
        assert side.best_price == Decimal("49000")

        # Try to remove non-existent level
        removed = side.remove_level(Decimal("48000"))
        assert removed is False

    def test_get_level(self):
        """Test getting specific price level."""
        side = OrderBookSide(side=OrderSide.BUY)

        side.add_level(Decimal("50000"), Decimal("0.1"), 1)

        level = side.get_level(Decimal("50000"))
        assert level is not None
        assert level.price == Decimal("50000")

        level = side.get_level(Decimal("49000"))
        assert level is None

    def test_total_calculations(self):
        """Test total size and order calculations."""
        side = OrderBookSide(side=OrderSide.BUY)

        side.add_level(Decimal("50000"), Decimal("0.1"), 1)
        side.add_level(Decimal("49000"), Decimal("0.2"), 2)
        side.add_level(Decimal("48000"), Decimal("0.3"), 1)

        assert side.total_size == Decimal("0.6")
        assert side.total_orders == 4


class TestOrderBook:
    """Test cases for OrderBook model."""

    def test_order_book_creation(self):
        """Test order book creation."""
        order_book = OrderBook(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )

        assert order_book.symbol == "BTCUSDT"
        assert order_book.exchange == "binance"
        assert order_book.bid_price is None
        assert order_book.ask_price is None
        assert order_book.spread is None
        assert order_book.mid_price is None

    def test_order_book_with_levels(self):
        """Test order book with bid/ask levels."""
        order_book = OrderBook(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )

        # Add bid levels
        order_book.bids.add_level(Decimal("49000"), Decimal("0.1"), 1)
        order_book.bids.add_level(Decimal("48000"), Decimal("0.2"), 1)

        # Add ask levels
        order_book.asks.add_level(Decimal("51000"), Decimal("0.1"), 1)
        order_book.asks.add_level(Decimal("52000"), Decimal("0.2"), 1)

        assert order_book.bid_price == Decimal("49000")
        assert order_book.ask_price == Decimal("51000")
        assert order_book.spread == Decimal("2000")
        assert order_book.mid_price == Decimal("50000")

    def test_get_depth(self):
        """Test order book depth retrieval."""
        order_book = OrderBook(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )

        # Add levels
        order_book.bids.add_level(Decimal("49000"), Decimal("0.1"), 1)
        order_book.asks.add_level(Decimal("51000"), Decimal("0.2"), 2)

        depth = order_book.get_depth(levels=5)

        assert "bids" in depth
        assert "asks" in depth
        assert len(depth["bids"]) == 1
        assert len(depth["asks"]) == 1

        assert depth["bids"][0]["price"] == "49000"
        assert depth["bids"][0]["size"] == "0.1"
        assert depth["bids"][0]["orders"] == 1

        assert depth["asks"][0]["price"] == "51000"
        assert depth["asks"][0]["size"] == "0.2"
        assert depth["asks"][0]["orders"] == 2
