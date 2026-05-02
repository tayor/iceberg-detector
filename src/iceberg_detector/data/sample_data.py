"""Sample data generators for testing and development.

This module provides utilities for generating realistic sample market data
that can be used for testing the data ingestion and normalization pipelines.
"""

import random
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any

from .events import (
    HeartbeatEvent,
    MarketDataEvent,
    OrderBookSnapshotEvent,
    OrderBookUpdateEvent,
    TradeEvent,
)
from .models import OrderBook, OrderSide, Trade, TradeType


class SampleDataType(str, Enum):
    """Types of sample data that can be generated."""

    ORDER_BOOK_SNAPSHOT = "order_book_snapshot"
    ORDER_BOOK_UPDATE = "order_book_update"
    TRADE = "trade"
    HEARTBEAT = "heartbeat"


class SampleDataConfig:
    """Configuration for sample data generation."""

    def __init__(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        base_price: float = 50000.0,
        price_volatility: float = 0.02,  # 2% price volatility
        spread_bps: int = 5,  # 5 basis points spread
        order_book_depth: int = 10,
        min_order_size: float = 0.001,
        max_order_size: float = 10.0,
        trade_frequency_seconds: float = 1.0,
        update_frequency_seconds: float = 0.1,
        random_seed: int | None = None,
    ):
        """Initialize sample data configuration.

        Args:
            symbol: Trading symbol to generate data for
            exchange: Exchange name
            base_price: Base price around which to generate data
            price_volatility: Price volatility as a percentage (0.02 = 2%)
            spread_bps: Bid-ask spread in basis points
            order_book_depth: Number of price levels per side
            min_order_size: Minimum order size
            max_order_size: Maximum order size
            trade_frequency_seconds: Average time between trades
            update_frequency_seconds: Average time between order book updates
            random_seed: Random seed for reproducible data
        """
        self.symbol = symbol
        self.exchange = exchange
        self.base_price = base_price
        self.price_volatility = price_volatility
        self.spread_bps = spread_bps
        self.order_book_depth = order_book_depth
        self.min_order_size = min_order_size
        self.max_order_size = max_order_size
        self.trade_frequency_seconds = trade_frequency_seconds
        self.update_frequency_seconds = update_frequency_seconds

        self.random_seed = random_seed


class SampleDataGenerator:
    """Generator for realistic sample market data."""

    def __init__(self, config: SampleDataConfig):
        """Initialize sample data generator.

        Args:
            config: Configuration for data generation
        """
        self.config = config
        self.current_price = config.base_price
        self.sequence_number = 0
        self.trade_id_counter = 0

        # Create instance-specific random number generator
        self.rng = random.Random(config.random_seed)

    def generate_order_book(self, timestamp: datetime | None = None) -> OrderBook:
        """Generate a realistic order book snapshot.

        Args:
            timestamp: Timestamp for the order book (None for current time)

        Returns:
            Generated order book
        """
        if timestamp is None:
            timestamp = datetime.now(UTC)

        # Calculate current spread
        spread = self.current_price * (self.config.spread_bps / 10000.0)
        bid_price = self.current_price - spread / 2
        ask_price = self.current_price + spread / 2

        order_book = OrderBook(
            symbol=self.config.symbol,
            exchange=self.config.exchange,
            timestamp=timestamp,
            sequence_number=self.sequence_number,
        )

        # Generate bid levels (decreasing prices)
        for i in range(self.config.order_book_depth):
            price_offset = i * (spread / 4) + self.rng.uniform(0, spread / 8)
            level_price = Decimal(str(bid_price - price_offset)).quantize(
                Decimal("0.01")
            )
            level_size = Decimal(str(self._generate_order_size())).quantize(
                Decimal("0.00001")
            )

            if level_price > 0 and level_size > 0:
                order_book.bids.add_level(level_price, level_size)

        # Generate ask levels (increasing prices)
        for i in range(self.config.order_book_depth):
            price_offset = i * (spread / 4) + self.rng.uniform(0, spread / 8)
            level_price = Decimal(str(ask_price + price_offset)).quantize(
                Decimal("0.01")
            )
            level_size = Decimal(str(self._generate_order_size())).quantize(
                Decimal("0.00001")
            )

            if level_price > 0 and level_size > 0:
                order_book.asks.add_level(level_price, level_size)

        self.sequence_number += 1
        return order_book

    def generate_trade(self, timestamp: datetime | None = None) -> Trade:
        """Generate a realistic trade execution.

        Args:
            timestamp: Timestamp for the trade (None for current time)

        Returns:
            Generated trade
        """
        if timestamp is None:
            timestamp = datetime.now(UTC)

        self.trade_id_counter += 1

        # Random walk for price
        price_change = self.rng.uniform(
            -self.config.price_volatility, self.config.price_volatility
        )
        self.current_price *= 1 + price_change

        # Ensure price doesn't go too low
        if self.current_price < self.config.base_price * 0.5:
            self.current_price = self.config.base_price * 0.5
        elif self.current_price > self.config.base_price * 2.0:
            self.current_price = self.config.base_price * 2.0

        return Trade(
            trade_id=str(self.trade_id_counter),
            symbol=self.config.symbol,
            price=Decimal(str(self.current_price)).quantize(Decimal("0.01")),
            size=Decimal(str(self._generate_trade_size())).quantize(Decimal("0.00001")),
            side=self.rng.choice([TradeType.BUY, TradeType.SELL]),
            timestamp=timestamp,
            exchange=self.config.exchange,
        )

    def generate_order_book_update(
        self, timestamp: datetime | None = None
    ) -> OrderBookUpdateEvent:
        """Generate an order book update event.

        Args:
            timestamp: Timestamp for the update (None for current time)

        Returns:
            Generated order book update event
        """
        if timestamp is None:
            timestamp = datetime.now(UTC)

        side = self.rng.choice([OrderSide.BUY, OrderSide.SELL])

        # Generate price near current market price
        price_range = self.current_price * 0.01  # 1% range
        if side == OrderSide.BUY:
            price = self.current_price - self.rng.uniform(0, price_range)
        else:
            price = self.current_price + self.rng.uniform(0, price_range)

        # Sometimes generate removal (size = 0)
        if self.rng.random() < 0.3:  # 30% chance of removal
            size = Decimal("0")
        else:
            size = Decimal(str(self._generate_order_size())).quantize(
                Decimal("0.00001")
            )

        self.sequence_number += 1

        return OrderBookUpdateEvent(
            symbol=self.config.symbol,
            exchange=self.config.exchange,
            timestamp=timestamp,
            sequence_number=self.sequence_number,
            side=side,
            price=Decimal(str(price)).quantize(Decimal("0.01")),
            size=size,
        )

    def generate_heartbeat(self, timestamp: datetime | None = None) -> HeartbeatEvent:
        """Generate a heartbeat event.

        Args:
            timestamp: Timestamp for the heartbeat (None for current time)

        Returns:
            Generated heartbeat event
        """
        if timestamp is None:
            timestamp = datetime.now(UTC)

        return HeartbeatEvent(
            symbol=self.config.symbol,
            exchange=self.config.exchange,
            timestamp=timestamp,
            sequence_number=self.sequence_number,
        )

    def generate_event_stream(
        self, duration_minutes: int = 60, start_time: datetime | None = None
    ) -> Iterator[MarketDataEvent]:
        """Generate a stream of market data events over a time period.

        Args:
            duration_minutes: Duration of the stream in minutes
            start_time: Start time for the stream (None for current time)

        Yields:
            Market data events in chronological order
        """
        if start_time is None:
            start_time = datetime.now(UTC)

        end_time = start_time + timedelta(minutes=duration_minutes)
        current_time = start_time

        # Event probabilities per second
        trade_prob = 1.0 / self.config.trade_frequency_seconds
        update_prob = 1.0 / self.config.update_frequency_seconds
        heartbeat_prob = 1.0 / 30.0  # Every 30 seconds on average

        # Generate initial order book snapshot
        yield OrderBookSnapshotEvent(
            symbol=self.config.symbol,
            exchange=self.config.exchange,
            timestamp=current_time,
            sequence_number=self.sequence_number,
            order_book=self.generate_order_book(current_time),
        )

        # Generate events
        while current_time < end_time:
            current_time += timedelta(seconds=0.1)  # 100ms increments

            # Determine what events to generate
            events_to_generate = []

            if self.rng.random() < trade_prob * 0.1:
                events_to_generate.append(SampleDataType.TRADE)

            if self.rng.random() < update_prob * 0.1:
                events_to_generate.append(SampleDataType.ORDER_BOOK_UPDATE)

            if self.rng.random() < heartbeat_prob * 0.1:
                events_to_generate.append(SampleDataType.HEARTBEAT)

            # Generate snapshot every few minutes
            if (
                current_time - start_time
            ).total_seconds() % 300 < 0.1:  # Every 5 minutes
                events_to_generate.append(SampleDataType.ORDER_BOOK_SNAPSHOT)

            # Generate events
            for event_type in events_to_generate:
                if event_type == SampleDataType.TRADE:
                    trade = self.generate_trade(current_time)
                    yield TradeEvent(
                        symbol=self.config.symbol,
                        exchange=self.config.exchange,
                        timestamp=current_time,
                        sequence_number=self.sequence_number,
                        trade=trade,
                    )

                elif event_type == SampleDataType.ORDER_BOOK_UPDATE:
                    yield self.generate_order_book_update(current_time)

                elif event_type == SampleDataType.ORDER_BOOK_SNAPSHOT:
                    order_book = self.generate_order_book(current_time)
                    yield OrderBookSnapshotEvent(
                        symbol=self.config.symbol,
                        exchange=self.config.exchange,
                        timestamp=current_time,
                        sequence_number=self.sequence_number,
                        order_book=order_book,
                    )

                elif event_type == SampleDataType.HEARTBEAT:
                    yield self.generate_heartbeat(current_time)

    def _generate_order_size(self) -> float:
        """Generate a realistic order size using exponential distribution."""
        # Use exponential distribution for realistic size distribution
        # Most orders are small, few orders are large
        lambda_param = 3.0
        size = self.rng.expovariate(lambda_param) * self.config.max_order_size
        return max(self.config.min_order_size, min(size, self.config.max_order_size))

    def _generate_trade_size(self) -> float:
        """Generate a realistic trade size."""
        # Trade sizes tend to be smaller than order sizes
        return self._generate_order_size() * self.rng.uniform(0.3, 1.0)


def create_sample_raw_data() -> list[dict[str, Any]]:
    """Create sample raw data in various exchange formats for testing.

    Returns:
        List of raw data dictionaries in different exchange formats
    """
    raw_data = []

    # Binance-style order book
    raw_data.append(
        {
            "stream": "btcusdt@depth",
            "data": {
                "e": "depthUpdate",
                "E": 1672574400000,
                "s": "BTCUSDT",
                "U": 123456789,
                "u": 123456790,
                "b": [
                    ["50000.00", "0.12345"],
                    ["49999.50", "0.23456"],
                    ["49999.00", "0.34567"],
                ],
                "a": [
                    ["50001.00", "0.15432"],
                    ["50001.50", "0.25432"],
                    ["50002.00", "0.35432"],
                ],
            },
        }
    )

    # Binance-style trade
    raw_data.append(
        {
            "stream": "btcusdt@trade",
            "data": {
                "e": "trade",
                "E": 1672574401000,
                "s": "BTCUSDT",
                "t": 12345,
                "p": "50000.50",
                "q": "0.12345",
                "b": 88,
                "a": 50,
                "T": 1672574401000,
                "m": True,
                "M": True,
            },
        }
    )

    # Coinbase-style order book
    raw_data.append(
        {
            "type": "l2update",
            "product_id": "BTC-USD",
            "time": "2023-01-01T12:00:02.000000Z",
            "changes": [
                ["buy", "50000.00", "0.12345"],
                ["sell", "50001.00", "0.15432"],
                ["buy", "49999.50", "0.00000"],  # Remove level
            ],
        }
    )

    # Coinbase-style trade
    raw_data.append(
        {
            "type": "match",
            "trade_id": 12346,
            "maker_order_id": "abc-123",
            "taker_order_id": "def-456",
            "side": "buy",
            "size": "0.12345",
            "price": "50000.75",
            "product_id": "BTC-USD",
            "sequence": 123456791,
            "time": "2023-01-01T12:00:03.000000Z",
        }
    )

    # Kraken-style order book
    raw_data.append(
        {
            "channelID": 1234,
            "channelName": "book-10",
            "event": "update",
            "pair": "XBT/USD",
            "data": {
                "bids": [
                    ["50000.00", "0.12345", "1672574402.123456"],
                    ["49999.50", "0.23456", "1672574402.234567"],
                ],
                "asks": [
                    ["50001.00", "0.15432", "1672574402.345678"],
                    ["50001.50", "0.25432", "1672574402.456789"],
                ],
            },
        }
    )

    # Kraken-style trade
    raw_data.append(
        {
            "channelID": 5678,
            "channelName": "trade",
            "event": "update",
            "pair": "XBT/USD",
            "data": [
                ["50000.25", "0.12345", "1672574403.123456", "b", "l", ""],
                ["50000.75", "0.23456", "1672574403.234567", "s", "m", ""],
            ],
        }
    )

    return raw_data


def create_sample_normalized_data() -> dict[str, list[Any]]:
    """Create sample normalized data for testing pipelines.

    Returns:
        Dictionary with lists of normalized data by type
    """
    config = SampleDataConfig(random_seed=42)
    generator = SampleDataGenerator(config)

    # Generate sample data
    order_books = [generator.generate_order_book() for _ in range(5)]
    trades = [generator.generate_trade() for _ in range(10)]

    # Generate some events
    events = []
    for event in generator.generate_event_stream(duration_minutes=1):
        events.append(event)
        if len(events) >= 20:  # Limit for testing
            break

    return {"order_books": order_books, "trades": trades, "events": events}


def save_sample_data_to_json(file_path: str, duration_minutes: int = 10) -> None:
    """Save sample data to JSON file for testing.

    Args:
        file_path: Path to save the JSON file
        duration_minutes: Duration of sample data to generate
    """
    import json

    config = SampleDataConfig(random_seed=42)
    generator = SampleDataGenerator(config)

    # Generate events and convert to JSON serializable format
    events_data = []
    for event in generator.generate_event_stream(duration_minutes=duration_minutes):
        event_dict = event.model_dump()
        # Convert Decimal to string for JSON serialization
        events_data.append(_convert_decimals_to_strings(event_dict))

        if len(events_data) >= 1000:  # Limit for reasonable file size
            break

    # Create sample data structure
    sample_data = {
        "metadata": {
            "symbol": config.symbol,
            "exchange": config.exchange,
            "generated_at": datetime.now(UTC).isoformat(),
            "duration_minutes": duration_minutes,
            "event_count": len(events_data),
        },
        "events": events_data,
        "raw_samples": create_sample_raw_data(),
    }

    with open(file_path, "w") as f:
        json.dump(sample_data, f, indent=2, default=str)


def _convert_decimals_to_strings(obj):
    """Convert Decimal objects to strings for JSON serialization."""
    if isinstance(obj, Decimal):
        return str(obj)
    elif isinstance(obj, dict):
        return {key: _convert_decimals_to_strings(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [_convert_decimals_to_strings(item) for item in obj]
    else:
        return obj
