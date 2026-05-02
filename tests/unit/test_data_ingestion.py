"""Unit tests for data ingestion interfaces."""

from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from iceberg_detector.data import MarketDataEvent, OrderBook, Trade
from iceberg_detector.data.ingestion import (
    DataNormalizer,
    DataQuality,
    DataSource,
    DataSourceConfig,
    DataSourceRegistry,
    DataSourceStatus,
    HistoricalDataConfig,
    HistoricalDataSource,
    RealTimeDataConfig,
    RealTimeDataSource,
)


class TestDataSourceConfig:
    """Test data source configuration classes."""

    def test_data_source_config_creation(self):
        """Test basic data source configuration creation."""
        config = DataSourceConfig(
            name="test_source",
            exchange="binance",
            symbols=["BTCUSDT", "ETHUSDT"],
            enabled=True,
        )

        assert config.name == "test_source"
        assert config.exchange == "binance"
        assert config.symbols == ["BTCUSDT", "ETHUSDT"]
        assert config.enabled is True
        assert config.timeout_seconds == 30  # default value

    def test_historical_data_config_creation(self):
        """Test historical data configuration creation."""
        start_date = datetime(2023, 1, 1, tzinfo=UTC)
        end_date = datetime(2023, 1, 31, tzinfo=UTC)

        config = HistoricalDataConfig(
            name="tardis",
            exchange="binance",
            symbols=["BTCUSDT"],
            start_date=start_date,
            end_date=end_date,
            batch_size=500,
        )

        assert config.start_date == start_date
        assert config.end_date == end_date
        assert config.batch_size == 500
        assert config.data_types == ["order_book_updates", "trades"]  # default

    def test_realtime_data_config_creation(self):
        """Test real-time data configuration creation."""
        config = RealTimeDataConfig(
            name="cryptofeed",
            exchange="coinbase",
            symbols=["BTC-USD"],
            buffer_size=5000,
            heartbeat_interval=15,
        )

        assert config.buffer_size == 5000
        assert config.heartbeat_interval == 15
        assert config.reconnect_attempts == 5  # default


class TestDataQuality:
    """Test data quality metrics."""

    def test_data_quality_metrics(self):
        """Test data quality metrics calculation."""
        quality = DataQuality(
            total_messages=1000,
            valid_messages=980,
            error_messages=20,
            duplicate_messages=5,
            out_of_order_messages=3,
        )

        assert quality.total_messages == 1000
        assert quality.valid_messages == 980
        assert quality.error_messages == 20
        assert quality.error_rate == 2.0  # 20/1000 * 100
        assert quality.validity_rate == 98.0  # 980/1000 * 100

    def test_data_quality_zero_messages(self):
        """Test data quality with zero messages."""
        quality = DataQuality(total_messages=0, valid_messages=0, error_messages=0)

        assert quality.error_rate == 0.0
        assert quality.validity_rate == 0.0


class TestDataSourceStatus:
    """Test data source status."""

    def test_data_source_status_creation(self):
        """Test data source status creation."""
        now = datetime.now(UTC)
        quality = DataQuality(total_messages=100, valid_messages=95, error_messages=5)

        status = DataSourceStatus(
            connected=True,
            last_update=now,
            error_message=None,
            quality_metrics=quality,
            metadata={"version": "1.0"},
        )

        assert status.connected is True
        assert status.last_update == now
        assert status.error_message is None
        assert status.quality_metrics == quality
        assert status.metadata == {"version": "1.0"}


# Mock implementations for testing
class MockDataSource(DataSource):
    """Mock data source for testing."""

    async def connect(self) -> bool:
        self._status.connected = True
        return True

    async def disconnect(self) -> None:
        self._status.connected = False

    async def test_connection(self) -> bool:
        return self._status.connected

    def get_supported_symbols(self) -> list[str]:
        return ["BTCUSDT", "ETHUSDT", "ADAUSDT"]

    def validate_symbol(self, symbol: str) -> bool:
        return symbol in self.get_supported_symbols()


class MockHistoricalDataSource(HistoricalDataSource):
    """Mock historical data source for testing."""

    async def connect(self) -> bool:
        self._status.connected = True
        return True

    async def disconnect(self) -> None:
        self._status.connected = False

    async def test_connection(self) -> bool:
        return self._status.connected

    def get_supported_symbols(self) -> list[str]:
        return ["BTCUSDT", "ETHUSDT"]

    def validate_symbol(self, symbol: str) -> bool:
        return symbol in self.get_supported_symbols()

    async def fetch_order_books(
        self, symbol: str, start_date: datetime, end_date: datetime, **kwargs
    ) -> AsyncGenerator[OrderBook, None]:
        # Mock implementation
        yield OrderBook(
            symbol=symbol, exchange=self.config.exchange, timestamp=start_date
        )

    async def fetch_trades(
        self, symbol: str, start_date: datetime, end_date: datetime, **kwargs
    ) -> AsyncGenerator[Trade, None]:
        # Mock implementation
        yield Trade(
            trade_id="mock_trade_1",
            symbol=symbol,
            price=Decimal("50000"),
            size=Decimal("0.1"),
            side="buy",
            timestamp=start_date,
            exchange=self.config.exchange,
        )

    async def fetch_events(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        event_types=None,
        **kwargs,
    ) -> AsyncGenerator[MarketDataEvent, None]:
        # Mock implementation - would yield actual events in real implementation
        return
        yield  # Make this an async generator

    async def get_available_date_range(
        self, symbol: str
    ) -> tuple[datetime | None, datetime | None]:
        return (datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 12, 31, tzinfo=UTC))


class MockRealTimeDataSource(RealTimeDataSource):
    """Mock real-time data source for testing."""

    async def connect(self) -> bool:
        self._status.connected = True
        return True

    async def disconnect(self) -> None:
        self._status.connected = False

    async def test_connection(self) -> bool:
        return self._status.connected

    def get_supported_symbols(self) -> list[str]:
        return ["BTCUSDT", "ETHUSDT"]

    def validate_symbol(self, symbol: str) -> bool:
        return symbol in self.get_supported_symbols()

    async def subscribe_order_books(
        self, symbols: list[str], **kwargs
    ) -> AsyncGenerator[MarketDataEvent, None]:
        # Mock implementation
        return
        yield  # Make this an async generator

    async def subscribe_trades(
        self, symbols: list[str], **kwargs
    ) -> AsyncGenerator[MarketDataEvent, None]:
        # Mock implementation
        return
        yield  # Make this an async generator

    async def subscribe_all(
        self, symbols: list[str], **kwargs
    ) -> AsyncGenerator[MarketDataEvent, None]:
        # Mock implementation
        return
        yield  # Make this an async generator

    async def unsubscribe(self, symbols: list[str]) -> None:
        pass

    async def unsubscribe_all(self) -> None:
        pass


class MockDataNormalizer(DataNormalizer):
    """Mock data normalizer for testing."""

    def normalize_order_book(self, raw_data: dict) -> OrderBook:
        return OrderBook(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )

    def normalize_trade(self, raw_data: dict) -> Trade:
        return Trade(
            trade_id="normalized_trade",
            symbol="BTCUSDT",
            price=Decimal("50000"),
            size=Decimal("0.1"),
            side="buy",
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

    def normalize_event(self, raw_data: dict) -> MarketDataEvent:
        # Mock implementation - would return actual normalized event
        from iceberg_detector.data import HeartbeatEvent

        return HeartbeatEvent(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )

    def validate_data(self, data) -> bool:
        return True


class TestDataSource:
    """Test abstract data source functionality."""

    def test_data_source_initialization(self):
        """Test data source initialization."""
        config = DataSourceConfig(
            name="test_source", exchange="binance", symbols=["BTCUSDT"]
        )

        source = MockDataSource(config)

        assert source.name == "test_source"
        assert source.exchange == "binance"
        assert isinstance(source.status, DataSourceStatus)
        assert source.status.connected is False

    @pytest.mark.asyncio
    async def test_data_source_connection_lifecycle(self):
        """Test data source connection lifecycle."""
        config = DataSourceConfig(name="test", exchange="binance")
        source = MockDataSource(config)

        # Initially disconnected
        assert source.status.connected is False

        # Connect
        result = await source.connect()
        assert result is True
        assert source.status.connected is True

        # Test connection
        is_healthy = await source.test_connection()
        assert is_healthy is True

        # Disconnect
        await source.disconnect()
        assert source.status.connected is False

    def test_data_source_symbol_validation(self):
        """Test symbol validation."""
        config = DataSourceConfig(name="test", exchange="binance")
        source = MockDataSource(config)

        assert source.validate_symbol("BTCUSDT") is True
        assert source.validate_symbol("INVALID") is False

        supported = source.get_supported_symbols()
        assert "BTCUSDT" in supported
        assert "ETHUSDT" in supported


class TestHistoricalDataSource:
    """Test historical data source functionality."""

    @pytest.mark.asyncio
    async def test_fetch_order_books(self):
        """Test fetching historical order books."""
        config = HistoricalDataConfig(
            name="historical",
            exchange="binance",
            start_date=datetime(2023, 1, 1, tzinfo=UTC),
            end_date=datetime(2023, 1, 31, tzinfo=UTC),
        )

        source = MockHistoricalDataSource(config)

        order_books = []
        async for book in source.fetch_order_books(
            "BTCUSDT", config.start_date, config.end_date
        ):
            order_books.append(book)
            break  # Just test one

        assert len(order_books) == 1
        assert order_books[0].symbol == "BTCUSDT"
        assert order_books[0].exchange == "binance"

    @pytest.mark.asyncio
    async def test_fetch_trades(self):
        """Test fetching historical trades."""
        config = HistoricalDataConfig(
            name="historical",
            exchange="binance",
            start_date=datetime(2023, 1, 1, tzinfo=UTC),
            end_date=datetime(2023, 1, 31, tzinfo=UTC),
        )

        source = MockHistoricalDataSource(config)

        trades = []
        async for trade in source.fetch_trades(
            "BTCUSDT", config.start_date, config.end_date
        ):
            trades.append(trade)
            break  # Just test one

        assert len(trades) == 1
        assert trades[0].symbol == "BTCUSDT"
        assert trades[0].price == Decimal("50000")

    @pytest.mark.asyncio
    async def test_get_available_date_range(self):
        """Test getting available date range."""
        config = HistoricalDataConfig(
            name="historical",
            exchange="binance",
            start_date=datetime(2023, 1, 1, tzinfo=UTC),
            end_date=datetime(2023, 1, 31, tzinfo=UTC),
        )

        source = MockHistoricalDataSource(config)
        start, end = await source.get_available_date_range("BTCUSDT")

        assert start is not None
        assert end is not None
        assert start < end


class TestDataSourceRegistry:
    """Test data source registry functionality."""

    def test_registry_initialization(self):
        """Test registry initialization."""
        registry = DataSourceRegistry()

        assert registry.list_sources() == []
        assert registry.list_normalizers() == []

    def test_register_and_retrieve_source(self):
        """Test registering and retrieving data sources."""
        registry = DataSourceRegistry()
        config = DataSourceConfig(name="test", exchange="binance")
        source = MockDataSource(config)

        registry.register_source(source)

        assert "test" in registry.list_sources()
        retrieved = registry.get_source("test")
        assert retrieved is source
        assert registry.get_source("nonexistent") is None

    def test_register_and_retrieve_normalizer(self):
        """Test registering and retrieving normalizers."""
        registry = DataSourceRegistry()
        normalizer = MockDataNormalizer()

        registry.register_normalizer("binance", normalizer)

        assert "binance" in registry.list_normalizers()
        retrieved = registry.get_normalizer("binance")
        assert retrieved is normalizer
        assert registry.get_normalizer("nonexistent") is None

    @pytest.mark.asyncio
    async def test_connect_all(self):
        """Test connecting to all sources."""
        registry = DataSourceRegistry()

        config1 = DataSourceConfig(name="source1", exchange="binance")
        config2 = DataSourceConfig(name="source2", exchange="coinbase")

        source1 = MockDataSource(config1)
        source2 = MockDataSource(config2)

        registry.register_source(source1)
        registry.register_source(source2)

        results = await registry.connect_all()

        assert results["source1"] is True
        assert results["source2"] is True
        assert source1.status.connected is True
        assert source2.status.connected is True

    @pytest.mark.asyncio
    async def test_disconnect_all(self):
        """Test disconnecting from all sources."""
        registry = DataSourceRegistry()

        config = DataSourceConfig(name="test", exchange="binance")
        source = MockDataSource(config)

        registry.register_source(source)
        await source.connect()

        assert source.status.connected is True

        await registry.disconnect_all()

        assert source.status.connected is False

    def test_get_status_summary(self):
        """Test getting status summary."""
        registry = DataSourceRegistry()

        config = DataSourceConfig(name="test", exchange="binance")
        source = MockDataSource(config)

        registry.register_source(source)

        summary = registry.get_status_summary()

        assert "test" in summary
        assert isinstance(summary["test"], DataSourceStatus)
        assert summary["test"].connected is False


class TestDataNormalizer:
    """Test data normalizer functionality."""

    def test_normalizer_methods(self):
        """Test normalizer method signatures."""
        normalizer = MockDataNormalizer()

        # Test order book normalization
        raw_book = {"symbol": "BTCUSDT", "bids": [], "asks": []}
        book = normalizer.normalize_order_book(raw_book)
        assert isinstance(book, OrderBook)

        # Test trade normalization
        raw_trade = {"id": "123", "price": "50000", "size": "0.1"}
        trade = normalizer.normalize_trade(raw_trade)
        assert isinstance(trade, Trade)

        # Test event normalization
        raw_event = {"type": "heartbeat"}
        event = normalizer.normalize_event(raw_event)
        assert isinstance(event, MarketDataEvent)

        # Test validation
        assert normalizer.validate_data(book) is True
