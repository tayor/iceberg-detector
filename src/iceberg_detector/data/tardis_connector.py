"""Tardis.dev historical data connector.

This module provides a concrete implementation of the HistoricalDataSource
interface for fetching market data from Tardis.dev API.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from pydantic import ConfigDict, Field

from .events import (
    MarketDataEvent,
    OrderBookSnapshotEvent,
    OrderBookUpdateEvent,
    TradeEvent,
)
from .ingestion import DataNormalizer, HistoricalDataConfig, HistoricalDataSource
from .models import OrderBook, OrderSide, Trade, TradeType

logger = logging.getLogger(__name__)


class TardisConfig(HistoricalDataConfig):
    """Configuration for Tardis.dev data source."""

    model_config = ConfigDict(validate_assignment=True)

    api_key: str | None = Field(None, description="Tardis.dev API key")
    base_url: str = Field(
        default="https://api.tardis.dev/v1", description="Tardis API base URL"
    )
    max_workers: int = Field(default=4, description="Maximum concurrent workers")
    rate_limit_delay: float = Field(default=0.1, description="Delay between requests")
    cache_enabled: bool = Field(default=True, description="Enable response caching")

    # Tardis-specific options
    with_disconnect_messages: bool = Field(
        default=False, description="Include disconnect messages in data"
    )
    normalize_symbols: bool = Field(
        default=True, description="Normalize symbol names to standardized format"
    )


class TardisNormalizer(DataNormalizer):
    """Data normalizer for Tardis.dev market data."""

    def __init__(self, exchange: str):
        """Initialize normalizer for specific exchange."""
        self.exchange = exchange.lower()

    def normalize_order_book(self, raw_data: dict[str, Any]) -> OrderBook:
        """Normalize Tardis order book snapshot to internal format."""
        try:
            symbol = self._normalize_symbol(raw_data.get("symbol", ""))
            timestamp = self._parse_timestamp(raw_data.get("timestamp"))

            # Create order book
            order_book = OrderBook(
                symbol=symbol,
                exchange=self.exchange,
                timestamp=timestamp,
                sequence_number=raw_data.get("localTimestamp"),
            )

            # Process bids
            if "bids" in raw_data and raw_data["bids"]:
                for bid_data in raw_data["bids"]:
                    price = Decimal(str(bid_data[0]))
                    size = Decimal(str(bid_data[1]))
                    if size > 0:
                        order_book.bids.add_level(price, size)

            # Process asks
            if "asks" in raw_data and raw_data["asks"]:
                for ask_data in raw_data["asks"]:
                    price = Decimal(str(ask_data[0]))
                    size = Decimal(str(ask_data[1]))
                    if size > 0:
                        order_book.asks.add_level(price, size)

            return order_book

        except (KeyError, ValueError, TypeError) as e:
            raise ValueError(f"Failed to normalize order book data: {e}") from e

    def normalize_trade(self, raw_data: dict[str, Any]) -> Trade:
        """Normalize Tardis trade data to internal format."""
        try:
            symbol = self._normalize_symbol(raw_data.get("symbol", ""))
            timestamp = self._parse_timestamp(raw_data.get("timestamp"))

            # Determine trade side
            side = TradeType.BUY if raw_data.get("side") == "buy" else TradeType.SELL

            return Trade(
                trade_id=str(raw_data.get("id", raw_data.get("tradeId", ""))),
                symbol=symbol,
                price=Decimal(str(raw_data["price"])),
                size=Decimal(str(raw_data["amount"])),
                side=side,
                timestamp=timestamp,
                exchange=self.exchange,
                buyer_order_id=raw_data.get("buyOrderId"),
                seller_order_id=raw_data.get("sellOrderId"),
            )

        except (KeyError, ValueError, TypeError) as e:
            raise ValueError(f"Failed to normalize trade data: {e}") from e

    def normalize_event(self, raw_data: dict[str, Any]) -> MarketDataEvent:
        """Normalize Tardis market data event to internal format."""
        try:
            event_type = raw_data.get("type", "").lower()
            symbol = self._normalize_symbol(raw_data.get("symbol", ""))
            timestamp = self._parse_timestamp(raw_data.get("timestamp"))

            if event_type == "trade":
                trade = self.normalize_trade(raw_data)
                return TradeEvent(
                    symbol=symbol,
                    exchange=self.exchange,
                    timestamp=timestamp,
                    trade=trade,
                    sequence_number=raw_data.get("localTimestamp"),
                )

            elif event_type in ("book_snapshot", "book_change"):
                if event_type == "book_snapshot":
                    order_book = self.normalize_order_book(raw_data)
                    return OrderBookSnapshotEvent(
                        symbol=symbol,
                        exchange=self.exchange,
                        timestamp=timestamp,
                        order_book=order_book,
                        sequence_number=raw_data.get("localTimestamp"),
                    )
                else:
                    # Book change/update
                    side = (
                        OrderSide.BUY
                        if raw_data.get("side") == "bid"
                        else OrderSide.SELL
                    )
                    price = Decimal(str(raw_data["price"]))
                    size = Decimal(str(raw_data["amount"]))

                    return OrderBookUpdateEvent(
                        symbol=symbol,
                        exchange=self.exchange,
                        timestamp=timestamp,
                        side=side,
                        price=price,
                        size=size,
                        sequence_number=raw_data.get("localTimestamp"),
                    )

            else:
                raise ValueError(f"Unknown event type: {event_type}")

        except (KeyError, ValueError, TypeError) as e:
            raise ValueError(f"Failed to normalize event data: {e}") from e

    def validate_data(self, data: OrderBook | Trade | MarketDataEvent) -> bool:
        """Validate normalized data for completeness and consistency."""
        try:
            if isinstance(data, OrderBook):
                return (
                    bool(data.symbol)
                    and bool(data.exchange)
                    and data.timestamp is not None
                    and (len(data.bids.levels) > 0 or len(data.asks.levels) > 0)
                )

            elif isinstance(data, Trade):
                return (
                    bool(data.trade_id)
                    and bool(data.symbol)
                    and bool(data.exchange)
                    and data.price > 0
                    and data.size > 0
                    and data.timestamp is not None
                )

            elif isinstance(data, MarketDataEvent):
                return (
                    bool(data.symbol)
                    and bool(data.exchange)
                    and data.timestamp is not None
                )

            return False

        except Exception:
            return False

    def _normalize_symbol(self, symbol: str) -> str:
        """Normalize symbol name to standardized format."""
        if not symbol:
            return ""

        # Remove common prefixes/suffixes and normalize case
        normalized = symbol.upper()

        # Exchange-specific normalization
        if self.exchange == "binance":
            # Binance uses symbols like BTCUSDT
            return normalized
        elif self.exchange == "coinbase":
            # Coinbase uses symbols like BTC-USD
            if "-" in normalized:
                return normalized.replace("-", "")
            return normalized
        elif self.exchange == "kraken":
            # Kraken uses symbols like XBTUSD
            if normalized.startswith("X"):
                normalized = normalized[1:]
            return normalized

        return normalized

    def _parse_timestamp(self, timestamp_data: str | int | float | None) -> datetime:
        """Parse timestamp from various formats to UTC datetime."""
        if timestamp_data is None:
            return datetime.now(UTC)

        try:
            if isinstance(timestamp_data, str):
                # Try ISO format first
                if "T" in timestamp_data:
                    dt = datetime.fromisoformat(timestamp_data.replace("Z", "+00:00"))
                else:
                    # Try parsing as float/int
                    timestamp_data = float(timestamp_data)

            if isinstance(timestamp_data, (int, float)):
                # Handle both seconds and milliseconds timestamps
                if timestamp_data > 1e12:  # Milliseconds
                    timestamp_data = timestamp_data / 1000

                dt = datetime.fromtimestamp(timestamp_data, tz=UTC)

            # Ensure timezone is UTC
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            elif dt.tzinfo != UTC:
                dt = dt.astimezone(UTC)

            return dt

        except (ValueError, TypeError, AttributeError) as e:
            logger.warning(f"Failed to parse timestamp {timestamp_data}: {e}")
            return datetime.now(UTC)


class TardisConnector(HistoricalDataSource):
    """Tardis.dev historical data connector.

    Provides access to historical cryptocurrency market data through
    the Tardis.dev API including order books, trades, and other market events.
    """

    def __init__(self, config: TardisConfig):
        """Initialize Tardis connector with configuration."""
        super().__init__(config)
        self.config: TardisConfig = config
        self._normalizer = TardisNormalizer(config.exchange)
        self._session: Any | None = None
        self._semaphore: asyncio.Semaphore | None = None

    def _load_tardis_module(self, require_init: bool = False) -> Any:
        """Import and validate the tardis-dev module interface."""
        try:
            import tardis_dev as tardis
        except ImportError as exc:
            raise ImportError("tardis-dev package not installed") from exc

        required_attrs = ["get_exchanges"]
        if require_init:
            required_attrs.append("init")

        if any(not hasattr(tardis, attr) for attr in required_attrs):
            raise ImportError("tardis-dev package not installed")

        return tardis

    async def connect(self) -> bool:
        """Establish connection to Tardis.dev API."""
        try:
            tardis = self._load_tardis_module(require_init=self.config.api_key is not None)

            # Initialize API client
            if self.config.api_key:
                tardis.init(api_key=self.config.api_key)

            # Create semaphore for rate limiting
            self._semaphore = asyncio.Semaphore(self.config.max_workers)

            # Test connection with a simple API call
            test_result = await self.test_connection()
            if test_result:
                self._status.connected = True
                self._status.last_update = datetime.now(UTC)
                self._status.error_message = None
                logger.info(f"Connected to Tardis.dev API for {self.config.exchange}")
                return True

            return False

        except ImportError:
            error_msg = "tardis-dev package not installed"
            logger.error(error_msg)
            self._status.error_message = error_msg
            return False
        except Exception as e:
            error_msg = f"Failed to connect to Tardis API: {e}"
            logger.error(error_msg)
            self._status.error_message = error_msg
            return False

    async def disconnect(self) -> None:
        """Close connection to Tardis.dev API."""
        self._status.connected = False
        self._session = None
        self._semaphore = None
        logger.info(f"Disconnected from Tardis.dev API for {self.config.exchange}")

    async def test_connection(self) -> bool:
        """Test if connection to Tardis.dev API is working."""
        try:
            tardis = self._load_tardis_module()

            # Simple test - get exchanges info
            exchanges = tardis.get_exchanges()
            if exchanges and self.config.exchange in [ex["id"] for ex in exchanges]:
                return True

            return False

        except Exception as e:
            logger.warning(f"Tardis connection test failed: {e}")
            return False

    def get_supported_symbols(self) -> list[str]:
        """Get list of supported trading symbols from Tardis.dev."""
        try:
            import tardis_dev as tardis

            # Get exchange info
            exchanges = tardis.get_exchanges()
            for exchange in exchanges:
                if exchange["id"] == self.config.exchange:
                    return [s["id"] for s in exchange.get("availableSymbols", [])]

            return []

        except Exception as e:
            logger.error(f"Failed to get supported symbols: {e}")
            return []

    def validate_symbol(self, symbol: str) -> bool:
        """Validate if symbol is supported by Tardis.dev for this exchange."""
        # For efficiency, we'll do a simple check rather than fetching all symbols
        # In production, this could be cached
        return bool(symbol and len(symbol) >= 3)

    async def fetch_order_books(
        self, symbol: str, start_date: datetime, end_date: datetime, **kwargs
    ) -> AsyncGenerator[OrderBook, None]:
        """Fetch historical order book snapshots from Tardis.dev."""
        if not self._status.connected:
            raise RuntimeError("Not connected to Tardis API")

        try:
            import tardis_dev as tardis

            async with self._semaphore:
                # Create replay options
                options = {
                    "exchange": self.config.exchange,
                    "symbols": [symbol],
                    "from": start_date.strftime("%Y-%m-%d"),
                    "to": end_date.strftime("%Y-%m-%d"),
                    "dataTypes": ["book_snapshot_25"],
                    "withDisconnectMessages": self.config.with_disconnect_messages,
                }

                # Add any additional options from kwargs
                options.update(kwargs)

                logger.info(
                    f"Fetching order books for {symbol} from {start_date} to {end_date}"
                )

                # Use tardis replay to get historical data
                async for message in tardis.replay(**options):
                    try:
                        if message.get("type") == "book_snapshot":
                            order_book = self._normalizer.normalize_order_book(message)
                            if self._normalizer.validate_data(order_book):
                                yield order_book

                        # Add small delay for rate limiting
                        await asyncio.sleep(self.config.rate_limit_delay)

                    except Exception as e:
                        logger.warning(f"Failed to process order book message: {e}")
                        continue

        except ImportError:
            raise RuntimeError("tardis-dev package not installed")
        except Exception as e:
            error_msg = f"Failed to fetch order books: {e}"
            logger.error(error_msg)
            self._status.error_message = error_msg
            raise

    async def fetch_trades(
        self, symbol: str, start_date: datetime, end_date: datetime, **kwargs
    ) -> AsyncGenerator[Trade, None]:
        """Fetch historical trade executions from Tardis.dev."""
        if not self._status.connected:
            raise RuntimeError("Not connected to Tardis API")

        try:
            import tardis_dev as tardis

            async with self._semaphore:
                # Create replay options
                options = {
                    "exchange": self.config.exchange,
                    "symbols": [symbol],
                    "from": start_date.strftime("%Y-%m-%d"),
                    "to": end_date.strftime("%Y-%m-%d"),
                    "dataTypes": ["trade"],
                    "withDisconnectMessages": self.config.with_disconnect_messages,
                }

                # Add any additional options from kwargs
                options.update(kwargs)

                logger.info(
                    f"Fetching trades for {symbol} from {start_date} to {end_date}"
                )

                # Use tardis replay to get historical data
                async for message in tardis.replay(**options):
                    try:
                        if message.get("type") == "trade":
                            trade = self._normalizer.normalize_trade(message)
                            if self._normalizer.validate_data(trade):
                                yield trade

                        # Add small delay for rate limiting
                        await asyncio.sleep(self.config.rate_limit_delay)

                    except Exception as e:
                        logger.warning(f"Failed to process trade message: {e}")
                        continue

        except ImportError:
            raise RuntimeError("tardis-dev package not installed")
        except Exception as e:
            error_msg = f"Failed to fetch trades: {e}"
            logger.error(error_msg)
            self._status.error_message = error_msg
            raise

    async def fetch_events(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        event_types: list[str] | None = None,
        **kwargs,
    ) -> AsyncGenerator[MarketDataEvent, None]:
        """Fetch historical market data events from Tardis.dev."""
        if not self._status.connected:
            raise RuntimeError("Not connected to Tardis API")

        # Default event types if not specified
        if event_types is None:
            event_types = ["trade", "book_snapshot_25", "book_change"]

        try:
            import tardis_dev as tardis

            async with self._semaphore:
                # Map event types to Tardis data types
                tardis_data_types = []
                for event_type in event_types:
                    if event_type in ["trade", "trades"]:
                        tardis_data_types.append("trade")
                    elif event_type in ["order_book", "book_snapshot"]:
                        tardis_data_types.append("book_snapshot_25")
                    elif event_type in ["order_book_updates", "book_change"]:
                        tardis_data_types.append("book_change")

                options = {
                    "exchange": self.config.exchange,
                    "symbols": [symbol],
                    "from": start_date.strftime("%Y-%m-%d"),
                    "to": end_date.strftime("%Y-%m-%d"),
                    "dataTypes": tardis_data_types,
                    "withDisconnectMessages": self.config.with_disconnect_messages,
                }

                # Add any additional options from kwargs
                options.update(kwargs)

                logger.info(
                    f"Fetching events for {symbol} from {start_date} to {end_date}"
                )

                # Use tardis replay to get historical data
                async for message in tardis.replay(**options):
                    try:
                        event = self._normalizer.normalize_event(message)
                        if self._normalizer.validate_data(event):
                            yield event

                        # Add small delay for rate limiting
                        await asyncio.sleep(self.config.rate_limit_delay)

                    except Exception as e:
                        logger.warning(f"Failed to process event message: {e}")
                        continue

        except ImportError:
            raise RuntimeError("tardis-dev package not installed")
        except Exception as e:
            error_msg = f"Failed to fetch events: {e}"
            logger.error(error_msg)
            self._status.error_message = error_msg
            raise

    async def get_available_date_range(
        self, symbol: str
    ) -> tuple[datetime | None, datetime | None]:
        """Get available date range for a symbol from Tardis.dev."""
        try:
            import tardis_dev as tardis

            # Get exchange information
            exchanges = tardis.get_exchanges()
            for exchange in exchanges:
                if exchange["id"] == self.config.exchange:
                    for sym_info in exchange.get("availableSymbols", []):
                        if sym_info["id"] == symbol:
                            available_since = sym_info.get("availableSince")
                            available_to = sym_info.get("availableTo")

                            start_date = None
                            end_date = None

                            if available_since:
                                start_date = datetime.fromisoformat(
                                    available_since.replace("Z", "+00:00")
                                )

                            if available_to:
                                end_date = datetime.fromisoformat(
                                    available_to.replace("Z", "+00:00")
                                )
                            else:
                                # If no end date, assume data is available up to now
                                end_date = datetime.now(UTC)

                            return (start_date, end_date)

            return (None, None)

        except Exception as e:
            logger.error(f"Failed to get available date range for {symbol}: {e}")
            return (None, None)
