"""Unit tests for sample data generation."""

import json
import os
import tempfile
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from iceberg_detector.data import (
    HeartbeatEvent,
    MarketDataEvent,
    OrderBook,
    OrderBookSnapshotEvent,
    OrderBookUpdateEvent,
    Trade,
)
from iceberg_detector.data.sample_data import (
    SampleDataConfig,
    SampleDataGenerator,
    create_sample_normalized_data,
    create_sample_raw_data,
    save_sample_data_to_json,
)


class TestSampleDataConfig:
    """Test sample data configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = SampleDataConfig()

        assert config.symbol == "BTCUSDT"
        assert config.exchange == "binance"
        assert config.base_price == 50000.0
        assert config.price_volatility == 0.02
        assert config.spread_bps == 5
        assert config.order_book_depth == 10
        assert config.min_order_size == 0.001
        assert config.max_order_size == 10.0
        assert config.trade_frequency_seconds == 1.0
        assert config.update_frequency_seconds == 0.1

    def test_custom_config(self):
        """Test custom configuration values."""
        config = SampleDataConfig(
            symbol="ETHUSDT",
            exchange="coinbase",
            base_price=3000.0,
            price_volatility=0.03,
            spread_bps=10,
            order_book_depth=5,
            random_seed=12345,
        )

        assert config.symbol == "ETHUSDT"
        assert config.exchange == "coinbase"
        assert config.base_price == 3000.0
        assert config.price_volatility == 0.03
        assert config.spread_bps == 10
        assert config.order_book_depth == 5


class TestSampleDataGenerator:
    """Test sample data generator."""

    @pytest.fixture
    def config(self):
        """Create test configuration with fixed seed."""
        return SampleDataConfig(random_seed=42)

    @pytest.fixture
    def generator(self, config):
        """Create sample data generator."""
        return SampleDataGenerator(config)

    def test_generator_initialization(self, generator, config):
        """Test generator initialization."""
        assert generator.config == config
        assert generator.current_price == config.base_price
        assert generator.sequence_number == 0
        assert generator.trade_id_counter == 0

    def test_generate_order_book(self, generator):
        """Test order book generation."""
        order_book = generator.generate_order_book()

        assert isinstance(order_book, OrderBook)
        assert order_book.symbol == "BTCUSDT"
        assert order_book.exchange == "binance"
        assert order_book.timestamp is not None
        assert order_book.sequence_number == 0  # Initial value, increments after

        # Should have bid and ask levels
        assert len(order_book.bids.levels) > 0
        assert len(order_book.asks.levels) > 0

        # Bids should be sorted descending, asks ascending
        bid_prices = [level.price for level in order_book.bids.levels]
        ask_prices = [level.price for level in order_book.asks.levels]

        assert bid_prices == sorted(bid_prices, reverse=True)
        assert ask_prices == sorted(ask_prices)

        # All prices and sizes should be positive
        for level in order_book.bids.levels + order_book.asks.levels:
            assert level.price > 0
            assert level.size > 0

    def test_generate_order_book_spread(self, generator):
        """Test that generated order book has reasonable spread."""
        order_book = generator.generate_order_book()

        best_bid = order_book.bid_price
        best_ask = order_book.ask_price

        assert best_bid is not None
        assert best_ask is not None
        assert best_ask > best_bid  # No crossed book

        # Check spread is reasonable (around configured spread)
        spread = best_ask - best_bid
        mid_price = (best_bid + best_ask) / Decimal("2")
        spread_bps = (spread / mid_price) * 10000

        # Should be close to configured spread (allowing some randomness)
        assert spread_bps < 20  # Should be less than 20 bps

    def test_generate_trade(self, generator):
        """Test trade generation."""
        trade = generator.generate_trade()

        assert isinstance(trade, Trade)
        assert trade.symbol == "BTCUSDT"
        assert trade.exchange == "binance"
        assert trade.trade_id == "1"
        assert trade.price > 0
        assert trade.size > 0
        assert trade.side in ["buy", "sell"]
        assert trade.timestamp is not None

    def test_generate_multiple_trades_price_evolution(self, generator):
        """Test that multiple trades show price evolution."""
        initial_price = generator.current_price
        trades = [generator.generate_trade() for _ in range(10)]

        # Price should have evolved
        final_price = generator.current_price
        assert final_price != initial_price

        # All trades should have reasonable prices
        for trade in trades:
            assert trade.price > initial_price * 0.8  # Within 20% range
            assert trade.price < initial_price * 1.2

    def test_generate_order_book_update(self, generator):
        """Test order book update generation."""
        update = generator.generate_order_book_update()

        assert isinstance(update, OrderBookUpdateEvent)
        assert update.symbol == "BTCUSDT"
        assert update.exchange == "binance"
        assert update.side in ["buy", "sell"]
        assert update.price > 0
        assert update.size >= 0  # Can be 0 for removal
        assert update.sequence_number > 0

    def test_generate_heartbeat(self, generator):
        """Test heartbeat generation."""
        heartbeat = generator.generate_heartbeat()

        assert isinstance(heartbeat, HeartbeatEvent)
        assert heartbeat.symbol == "BTCUSDT"
        assert heartbeat.exchange == "binance"
        assert heartbeat.timestamp is not None

    def test_generate_event_stream(self, generator):
        """Test event stream generation."""
        events = list(generator.generate_event_stream(duration_minutes=1))

        assert len(events) > 0

        # Should start with order book snapshot
        first_event = events[0]
        assert isinstance(first_event, OrderBookSnapshotEvent)

        # Should have different types of events
        event_types = set(type(event) for event in events)
        assert len(event_types) > 1  # Should have multiple event types

        # Events should be chronologically ordered
        timestamps = [event.timestamp for event in events]
        assert timestamps == sorted(timestamps)

    def test_event_stream_duration(self, generator):
        """Test that event stream respects duration parameter."""
        start_time = datetime(2023, 1, 1, 12, 0, 0, tzinfo=UTC)
        duration_minutes = 2

        events = list(
            generator.generate_event_stream(
                duration_minutes=duration_minutes, start_time=start_time
            )
        )

        assert len(events) > 0

        # All events should be within the time range
        end_time = start_time.replace(minute=2)  # 12:02:00

        for event in events:
            assert event.timestamp >= start_time
            assert event.timestamp <= end_time

    def test_reproducible_generation(self):
        """Test that generation is reproducible with same seed."""
        config1 = SampleDataConfig(random_seed=123)
        config2 = SampleDataConfig(random_seed=123)

        gen1 = SampleDataGenerator(config1)
        gen2 = SampleDataGenerator(config2)

        # Generate same type of data
        book1 = gen1.generate_order_book()
        book2 = gen2.generate_order_book()

        # Should be identical (same seed)
        assert book1.bids.levels[0].price == book2.bids.levels[0].price
        assert book1.asks.levels[0].price == book2.asks.levels[0].price

    def test_order_size_distribution(self, generator):
        """Test that order sizes follow expected distribution."""
        sizes = [generator._generate_order_size() for _ in range(100)]

        # All sizes should be within configured range
        for size in sizes:
            assert (
                generator.config.min_order_size
                <= size
                <= generator.config.max_order_size
            )

        # Should have variety in sizes
        unique_sizes = set(sizes)
        assert len(unique_sizes) > 10  # Should have good variety

        # Most sizes should be on the smaller side (exponential distribution)
        small_sizes = [s for s in sizes if s < generator.config.max_order_size * 0.5]
        assert len(small_sizes) > len(sizes) * 0.6  # At least 60% should be small

    def test_trade_size_distribution(self, generator):
        """Test that trade sizes are reasonable."""
        sizes = [generator._generate_trade_size() for _ in range(100)]

        # All sizes should be within reasonable range
        for size in sizes:
            assert (
                generator.config.min_order_size
                <= size
                <= generator.config.max_order_size
            )

        # Trade sizes should generally be smaller than max order sizes
        avg_trade_size = sum(sizes) / len(sizes)
        assert avg_trade_size < generator.config.max_order_size * 0.8


class TestSampleDataFunctions:
    """Test standalone sample data functions."""

    def test_create_sample_raw_data(self):
        """Test creating sample raw data."""
        raw_data = create_sample_raw_data()

        assert isinstance(raw_data, list)
        assert len(raw_data) > 0

        # Should have data for different exchanges
        exchanges_found = set()
        for item in raw_data:
            if "stream" in item:  # Binance style
                exchanges_found.add("binance")
            elif "product_id" in item:  # Coinbase style
                exchanges_found.add("coinbase")
            elif "pair" in item:  # Kraken style
                exchanges_found.add("kraken")

        assert len(exchanges_found) >= 2  # Should have multiple exchange formats

        # Each item should be a valid dictionary
        for item in raw_data:
            assert isinstance(item, dict)
            assert len(item) > 0

    def test_create_sample_normalized_data(self):
        """Test creating sample normalized data."""
        data = create_sample_normalized_data()

        assert isinstance(data, dict)
        assert "order_books" in data
        assert "trades" in data
        assert "events" in data

        # Check order books
        order_books = data["order_books"]
        assert len(order_books) > 0
        for book in order_books:
            assert isinstance(book, OrderBook)

        # Check trades
        trades = data["trades"]
        assert len(trades) > 0
        for trade in trades:
            assert isinstance(trade, Trade)

        # Check events
        events = data["events"]
        assert len(events) > 0
        for event in events:
            assert isinstance(event, MarketDataEvent)

    def test_save_sample_data_to_json(self):
        """Test saving sample data to JSON file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_file = f.name

        try:
            save_sample_data_to_json(temp_file, duration_minutes=1)

            # File should exist
            assert os.path.exists(temp_file)

            # Should be valid JSON
            with open(temp_file) as f:
                data = json.load(f)

            # Should have expected structure
            assert "metadata" in data
            assert "events" in data
            assert "raw_samples" in data

            # Metadata should have required fields
            metadata = data["metadata"]
            assert "symbol" in metadata
            assert "exchange" in metadata
            assert "generated_at" in metadata
            assert "duration_minutes" in metadata
            assert "event_count" in metadata

            # Events should be a list
            events = data["events"]
            assert isinstance(events, list)
            assert len(events) > 0

            # Raw samples should be a list
            raw_samples = data["raw_samples"]
            assert isinstance(raw_samples, list)
            assert len(raw_samples) > 0

        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.unlink(temp_file)
