"""Unit tests for Tardis.dev connector."""

import sys
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from iceberg_detector.data import OrderBook, Trade, TradeType
from iceberg_detector.data.tardis_connector import (
    TardisConfig,
    TardisConnector,
    TardisNormalizer,
)


class TestTardisConfig:
    """Test Tardis configuration class."""

    def test_tardis_config_creation(self):
        """Test Tardis configuration creation with defaults."""
        config = TardisConfig(
            name="tardis_binance",
            exchange="binance",
            start_date=datetime(2023, 1, 1, tzinfo=UTC),
            end_date=datetime(2023, 1, 31, tzinfo=UTC),
            api_key="test_key",
        )

        assert config.name == "tardis_binance"
        assert config.exchange == "binance"
        assert config.api_key == "test_key"
        assert config.base_url == "https://api.tardis.dev/v1"
        assert config.max_workers == 4
        assert config.rate_limit_delay == 0.1
        assert config.cache_enabled is True
        assert config.with_disconnect_messages is False
        assert config.normalize_symbols is True

    def test_tardis_config_custom_values(self):
        """Test Tardis configuration with custom values."""
        config = TardisConfig(
            name="tardis_custom",
            exchange="coinbase",
            start_date=datetime(2023, 1, 1, tzinfo=UTC),
            end_date=datetime(2023, 1, 31, tzinfo=UTC),
            max_workers=8,
            rate_limit_delay=0.05,
            with_disconnect_messages=True,
            normalize_symbols=False,
        )

        assert config.max_workers == 8
        assert config.rate_limit_delay == 0.05
        assert config.with_disconnect_messages is True
        assert config.normalize_symbols is False


class TestTardisNormalizer:
    """Test Tardis data normalizer."""

    @pytest.fixture
    def normalizer(self):
        """Create a Tardis normalizer for testing."""
        return TardisNormalizer("binance")

    def test_normalizer_initialization(self, normalizer):
        """Test normalizer initialization."""
        assert normalizer.exchange == "binance"

    def test_normalize_symbol_binance(self, normalizer):
        """Test symbol normalization for Binance."""
        assert normalizer._normalize_symbol("BTCUSDT") == "BTCUSDT"
        assert normalizer._normalize_symbol("btcusdt") == "BTCUSDT"
        assert normalizer._normalize_symbol("") == ""

    def test_normalize_symbol_coinbase(self):
        """Test symbol normalization for Coinbase."""
        normalizer = TardisNormalizer("coinbase")
        assert normalizer._normalize_symbol("BTC-USD") == "BTCUSD"
        assert normalizer._normalize_symbol("ETH-USD") == "ETHUSD"
        assert normalizer._normalize_symbol("BTCUSD") == "BTCUSD"

    def test_normalize_symbol_kraken(self):
        """Test symbol normalization for Kraken."""
        normalizer = TardisNormalizer("kraken")
        assert normalizer._normalize_symbol("XBTUSD") == "BTUSD"
        assert normalizer._normalize_symbol("ETHUSD") == "ETHUSD"

    def test_parse_timestamp_iso(self, normalizer):
        """Test parsing ISO format timestamps."""
        iso_timestamp = "2023-01-01T12:00:00.000Z"
        result = normalizer._parse_timestamp(iso_timestamp)

        expected = datetime(2023, 1, 1, 12, 0, 0, tzinfo=UTC)
        assert result == expected

    def test_parse_timestamp_unix_seconds(self, normalizer):
        """Test parsing Unix timestamp in seconds."""
        unix_timestamp = 1672574400  # 2023-01-01 12:00:00 UTC
        result = normalizer._parse_timestamp(unix_timestamp)

        expected = datetime(2023, 1, 1, 12, 0, 0, tzinfo=UTC)
        assert result == expected

    def test_parse_timestamp_unix_milliseconds(self, normalizer):
        """Test parsing Unix timestamp in milliseconds."""
        unix_timestamp_ms = 1672574400000  # 2023-01-01 12:00:00 UTC
        result = normalizer._parse_timestamp(unix_timestamp_ms)

        expected = datetime(2023, 1, 1, 12, 0, 0, tzinfo=UTC)
        assert result == expected

    def test_parse_timestamp_string_number(self, normalizer):
        """Test parsing timestamp as string number."""
        timestamp_str = "1672574400"
        result = normalizer._parse_timestamp(timestamp_str)

        expected = datetime(2023, 1, 1, 12, 0, 0, tzinfo=UTC)
        assert result == expected

    def test_parse_timestamp_none(self, normalizer):
        """Test parsing None timestamp returns current time."""
        result = normalizer._parse_timestamp(None)

        # Should be close to current time
        now = datetime.now(UTC)
        assert abs((result - now).total_seconds()) < 1

    def test_normalize_order_book(self, normalizer):
        """Test normalizing order book data."""
        raw_data = {
            "symbol": "BTCUSDT",
            "timestamp": "2023-01-01T12:00:00.000Z",
            "localTimestamp": 123456789,
            "bids": [
                [50000.0, 0.1],
                [49999.0, 0.2],
            ],
            "asks": [
                [50001.0, 0.15],
                [50002.0, 0.25],
            ],
        }

        order_book = normalizer.normalize_order_book(raw_data)

        assert order_book.symbol == "BTCUSDT"
        assert order_book.exchange == "binance"
        assert order_book.sequence_number == 123456789
        assert len(order_book.bids.levels) == 2
        assert len(order_book.asks.levels) == 2

        # Check bid levels
        assert order_book.bids.levels[0].price == Decimal("50000.0")
        assert order_book.bids.levels[0].size == Decimal("0.1")

        # Check ask levels
        assert order_book.asks.levels[0].price == Decimal("50001.0")
        assert order_book.asks.levels[0].size == Decimal("0.15")

    def test_normalize_order_book_empty_levels(self, normalizer):
        """Test normalizing order book with empty levels."""
        raw_data = {
            "symbol": "BTCUSDT",
            "timestamp": "2023-01-01T12:00:00.000Z",
            "bids": [
                [50000.0, 0.0],  # Zero size should be ignored
                [49999.0, 0.2],
            ],
            "asks": [],
        }

        order_book = normalizer.normalize_order_book(raw_data)

        # Only non-zero levels should be included
        assert len(order_book.bids.levels) == 1
        assert len(order_book.asks.levels) == 0
        assert order_book.bids.levels[0].price == Decimal("49999.0")

    def test_normalize_trade(self, normalizer):
        """Test normalizing trade data."""
        raw_data = {
            "id": "12345",
            "symbol": "BTCUSDT",
            "timestamp": "2023-01-01T12:00:00.000Z",
            "price": 50000.0,
            "amount": 0.1,
            "side": "buy",
            "buyOrderId": "buyer123",
            "sellOrderId": "seller456",
        }

        trade = normalizer.normalize_trade(raw_data)

        assert trade.trade_id == "12345"
        assert trade.symbol == "BTCUSDT"
        assert trade.exchange == "binance"
        assert trade.price == Decimal("50000.0")
        assert trade.size == Decimal("0.1")
        assert trade.side == TradeType.BUY
        assert trade.buyer_order_id == "buyer123"
        assert trade.seller_order_id == "seller456"

    def test_normalize_trade_sell_side(self, normalizer):
        """Test normalizing sell trade."""
        raw_data = {
            "id": "12346",
            "symbol": "BTCUSDT",
            "timestamp": "2023-01-01T12:00:00.000Z",
            "price": 49999.0,
            "amount": 0.2,
            "side": "sell",
        }

        trade = normalizer.normalize_trade(raw_data)

        assert trade.side == TradeType.SELL
        assert trade.price == Decimal("49999.0")
        assert trade.size == Decimal("0.2")

    def test_validate_data_order_book(self, normalizer):
        """Test validating order book data."""
        # Valid order book
        order_book = OrderBook(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )
        order_book.bids.add_level(Decimal("50000"), Decimal("0.1"))

        assert normalizer.validate_data(order_book) is True

        # Invalid order book (empty symbol)
        invalid_book = OrderBook(
            symbol="", exchange="binance", timestamp=datetime.now(UTC)
        )

        assert normalizer.validate_data(invalid_book) is False

    def test_validate_data_trade(self, normalizer):
        """Test validating trade data."""
        # Valid trade
        trade = Trade(
            trade_id="123",
            symbol="BTCUSDT",
            price=Decimal("50000"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

        assert normalizer.validate_data(trade) is True

        # Test with invalid trade (empty trade_id) - can't create Trade with price=0 due to validation
        invalid_trade = Trade(
            trade_id="",  # Empty trade_id
            symbol="BTCUSDT",
            price=Decimal("50000"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

        assert normalizer.validate_data(invalid_trade) is False

    def test_normalize_order_book_invalid_data(self, normalizer):
        """Test normalizing invalid order book data."""
        # Missing required fields - this should actually work since symbol and timestamp
        # are provided with defaults, but let's test with completely invalid data
        raw_data = {}  # Completely empty data

        # This should succeed but create an order book with empty symbol
        order_book = normalizer.normalize_order_book(raw_data)
        assert order_book.symbol == ""
        assert len(order_book.bids.levels) == 0
        assert len(order_book.asks.levels) == 0

    def test_normalize_trade_invalid_data(self, normalizer):
        """Test normalizing invalid trade data."""
        # Missing required fields
        raw_data = {"symbol": "BTCUSDT"}

        with pytest.raises(ValueError, match="Failed to normalize trade data"):
            normalizer.normalize_trade(raw_data)


class TestTardisConnector:
    """Test Tardis connector functionality."""

    @pytest.fixture
    def config(self):
        """Create a test Tardis configuration."""
        return TardisConfig(
            name="test_tardis",
            exchange="binance",
            start_date=datetime(2023, 1, 1, tzinfo=UTC),
            end_date=datetime(2023, 1, 31, tzinfo=UTC),
            api_key="test_key",
            max_workers=2,
            rate_limit_delay=0.01,
        )

    @pytest.fixture
    def connector(self, config):
        """Create a test Tardis connector."""
        return TardisConnector(config)

    def test_connector_initialization(self, connector, config):
        """Test connector initialization."""
        assert connector.name == "test_tardis"
        assert connector.exchange == "binance"
        assert isinstance(connector._normalizer, TardisNormalizer)
        assert connector._normalizer.exchange == "binance"
        assert connector.config == config

    @pytest.mark.asyncio
    async def test_connect_success(self, connector):
        """Test successful connection to Tardis API."""
        # Mock the tardis_dev module
        mock_tardis = MagicMock()
        mock_tardis.init = MagicMock()
        mock_tardis.get_exchanges.return_value = [
            {"id": "binance", "name": "Binance"},
            {"id": "coinbase", "name": "Coinbase"},
        ]

        with patch.dict("sys.modules", {"tardis_dev": mock_tardis}):
            result = await connector.connect()

            assert result is True
            assert connector.status.connected is True
            assert connector.status.error_message is None
            assert connector._semaphore is not None

    @pytest.mark.asyncio
    async def test_connect_import_error(self, connector):
        """Test connection failure due to missing tardis-dev package."""
        # Ensure tardis_dev is not in sys.modules
        if "tardis_dev" in sys.modules:
            del sys.modules["tardis_dev"]

        result = await connector.connect()

        assert result is False
        assert connector.status.connected is False
        assert "tardis-dev package not installed" in connector.status.error_message

    @pytest.mark.asyncio
    async def test_disconnect(self, connector):
        """Test disconnection from Tardis API."""
        # Set up connected state
        connector._status.connected = True

        await connector.disconnect()

        assert connector.status.connected is False
        assert connector._session is None
        assert connector._semaphore is None

    @pytest.mark.asyncio
    async def test_test_connection(self, connector):
        """Test connection testing."""
        mock_tardis = MagicMock()
        mock_tardis.get_exchanges.return_value = [{"id": "binance", "name": "Binance"}]

        with patch.dict("sys.modules", {"tardis_dev": mock_tardis}):
            result = await connector.test_connection()

            assert result is True

    @pytest.mark.asyncio
    async def test_test_connection_exchange_not_found(self, connector):
        """Test connection testing when exchange is not found."""
        mock_tardis = MagicMock()
        mock_tardis.get_exchanges.return_value = [
            {"id": "coinbase", "name": "Coinbase"}
        ]

        with patch.dict("sys.modules", {"tardis_dev": mock_tardis}):
            result = await connector.test_connection()

            assert result is False

    def test_get_supported_symbols(self, connector):
        """Test getting supported symbols."""
        mock_tardis = MagicMock()
        mock_tardis.get_exchanges.return_value = [
            {
                "id": "binance",
                "availableSymbols": [
                    {"id": "BTCUSDT"},
                    {"id": "ETHUSDT"},
                    {"id": "ADAUSDT"},
                ],
            }
        ]

        with patch.dict("sys.modules", {"tardis_dev": mock_tardis}):
            symbols = connector.get_supported_symbols()

            assert symbols == ["BTCUSDT", "ETHUSDT", "ADAUSDT"]

    def test_get_supported_symbols_exchange_not_found(self, connector):
        """Test getting symbols when exchange is not found."""
        mock_tardis = MagicMock()
        mock_tardis.get_exchanges.return_value = [
            {"id": "coinbase", "availableSymbols": []}
        ]

        with patch.dict("sys.modules", {"tardis_dev": mock_tardis}):
            symbols = connector.get_supported_symbols()

            assert symbols == []

    def test_validate_symbol(self, connector):
        """Test symbol validation."""
        assert connector.validate_symbol("BTCUSDT") is True
        assert connector.validate_symbol("ETH") is True
        assert connector.validate_symbol("BT") is False  # Too short
        assert connector.validate_symbol("") is False

    @pytest.mark.asyncio
    async def test_fetch_order_books_not_connected(self, connector):
        """Test fetching order books when not connected."""
        start_date = datetime(2023, 1, 1, tzinfo=UTC)
        end_date = datetime(2023, 1, 2, tzinfo=UTC)

        with pytest.raises(RuntimeError, match="Not connected to Tardis API"):
            async for _ in connector.fetch_order_books("BTCUSDT", start_date, end_date):
                break

    @pytest.mark.asyncio
    async def test_fetch_trades_not_connected(self, connector):
        """Test fetching trades when not connected."""
        start_date = datetime(2023, 1, 1, tzinfo=UTC)
        end_date = datetime(2023, 1, 2, tzinfo=UTC)

        with pytest.raises(RuntimeError, match="Not connected to Tardis API"):
            async for _ in connector.fetch_trades("BTCUSDT", start_date, end_date):
                break

    @pytest.mark.asyncio
    async def test_fetch_events_not_connected(self, connector):
        """Test fetching events when not connected."""
        start_date = datetime(2023, 1, 1, tzinfo=UTC)
        end_date = datetime(2023, 1, 2, tzinfo=UTC)

        with pytest.raises(RuntimeError, match="Not connected to Tardis API"):
            async for _ in connector.fetch_events("BTCUSDT", start_date, end_date):
                break

    @pytest.mark.asyncio
    async def test_get_available_date_range(self, connector):
        """Test getting available date range for a symbol."""
        mock_tardis = MagicMock()
        mock_tardis.get_exchanges.return_value = [
            {
                "id": "binance",
                "availableSymbols": [
                    {
                        "id": "BTCUSDT",
                        "availableSince": "2023-01-01T00:00:00.000Z",
                        "availableTo": "2023-12-31T23:59:59.999Z",
                    }
                ],
            }
        ]

        with patch.dict("sys.modules", {"tardis_dev": mock_tardis}):
            start, end = await connector.get_available_date_range("BTCUSDT")

            assert start is not None
            assert end is not None
            assert start == datetime(2023, 1, 1, tzinfo=UTC)
            assert end == datetime(2023, 12, 31, 23, 59, 59, 999000, tzinfo=UTC)

    @pytest.mark.asyncio
    async def test_get_available_date_range_no_end_date(self, connector):
        """Test getting available date range when no end date is specified."""
        mock_tardis = MagicMock()
        mock_tardis.get_exchanges.return_value = [
            {
                "id": "binance",
                "availableSymbols": [
                    {
                        "id": "BTCUSDT",
                        "availableSince": "2023-01-01T00:00:00.000Z",
                        # No availableTo field
                    }
                ],
            }
        ]

        with patch.dict("sys.modules", {"tardis_dev": mock_tardis}):
            start, end = await connector.get_available_date_range("BTCUSDT")

            assert start is not None
            assert end is not None
            assert start == datetime(2023, 1, 1, tzinfo=UTC)
            # End date should be close to current time
            now = datetime.now(UTC)
            assert abs((end - now).total_seconds()) < 60

    @pytest.mark.asyncio
    async def test_get_available_date_range_symbol_not_found(self, connector):
        """Test getting date range for non-existent symbol."""
        mock_tardis = MagicMock()
        mock_tardis.get_exchanges.return_value = [
            {
                "id": "binance",
                "availableSymbols": [
                    {"id": "ETHUSDT", "availableSince": "2023-01-01T00:00:00.000Z"}
                ],
            }
        ]

        with patch.dict("sys.modules", {"tardis_dev": mock_tardis}):
            start, end = await connector.get_available_date_range("BTCUSDT")

            assert start is None
            assert end is None
