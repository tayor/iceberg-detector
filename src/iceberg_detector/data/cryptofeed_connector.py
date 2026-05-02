"""Cryptofeed integration for real-time market data streaming.

This module provides a real-time data source implementation using the Cryptofeed
library to stream live order book updates, trades, and other market data from
various cryptocurrency exchanges.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from cryptofeed import FeedHandler
from cryptofeed.callback import BookCallback, TradeCallback
from cryptofeed.defines import ASK, BID, L2_BOOK, TRADES
from cryptofeed.exchanges import OKX, Binance, Bitfinex, Bybit, Coinbase, Kraken
from pydantic import Field

from .events import (
    ConnectionStatus,
    ConnectionStatusEvent,
    MarketDataEvent,
    OrderBookSnapshotEvent,
    OrderBookUpdateEvent,
    TradeEvent,
)
from .ingestion import RealTimeDataConfig, RealTimeDataSource
from .models import OrderBook, OrderBookSide, OrderSide, Trade, TradeType
from .normalization import DataNormalizer

logger = logging.getLogger(__name__)


class CryptofeedConfig(RealTimeDataConfig):
    """Configuration for Cryptofeed real-time data source."""

    exchange_mapping: dict[str, str] = Field(
        default_factory=lambda: {
            "binance": "BINANCE",
            "coinbase": "COINBASE",
            "kraken": "KRAKEN",
            "bitfinex": "BITFINEX",
            "bybit": "BYBIT",
            "okx": "OKX",
        },
        description="Mapping of exchange names to Cryptofeed exchange classes",
    )
    subscription_types: list[str] = Field(
        default_factory=lambda: [L2_BOOK, TRADES],
        description="Types of data to subscribe to",
    )
    book_depth: int = Field(default=100, description="Order book depth to maintain")
    snapshot_interval: int = Field(
        default=1000,
        description="Interval for sending full order book snapshots (milliseconds)",
    )


class CryptofeedNormalizer(DataNormalizer):
    """Data normalizer for Cryptofeed data structures."""

    def __init__(self, exchange: str):
        """Initialize normalizer for specific exchange.

        Args:
            exchange: Exchange identifier
        """
        self.exchange = exchange

    def normalize_order_book(self, raw_data: dict[str, Any]) -> OrderBook:
        """Normalize Cryptofeed order book data to internal format.

        Args:
            raw_data: Raw order book data from Cryptofeed

        Returns:
            Normalized OrderBook instance
        """
        symbol = raw_data.get("symbol", "")
        timestamp = datetime.fromtimestamp(raw_data.get("timestamp", 0), tz=UTC)

        # Create order book sides
        bids_side = OrderBookSide(side=OrderSide.BUY)
        asks_side = OrderBookSide(side=OrderSide.SELL)

        # Populate bids
        if "bid" in raw_data:
            for price_str, size_str in raw_data["bid"].items():
                price = Decimal(str(price_str))
                size = Decimal(str(size_str))
                if size > 0:
                    bids_side.add_level(price, size)

        # Populate asks
        if "ask" in raw_data:
            for price_str, size_str in raw_data["ask"].items():
                price = Decimal(str(price_str))
                size = Decimal(str(size_str))
                if size > 0:
                    asks_side.add_level(price, size)

        return OrderBook(
            symbol=symbol,
            exchange=self.exchange,
            timestamp=timestamp,
            bids=bids_side,
            asks=asks_side,
        )

    def normalize_trade(self, raw_data: dict[str, Any]) -> Trade:
        """Normalize Cryptofeed trade data to internal format.

        Args:
            raw_data: Raw trade data from Cryptofeed

        Returns:
            Normalized Trade instance
        """
        trade_id = str(raw_data.get("id", ""))
        symbol = raw_data.get("symbol", "")
        price = Decimal(str(raw_data.get("price", "0")))
        size = Decimal(str(raw_data.get("amount", "0")))
        timestamp = datetime.fromtimestamp(raw_data.get("timestamp", 0), tz=UTC)

        # Map Cryptofeed side to internal side
        side_str = raw_data.get("side", "").lower()
        side = TradeType.BUY if side_str == "buy" else TradeType.SELL

        return Trade(
            trade_id=trade_id,
            symbol=symbol,
            price=price,
            size=size,
            side=side,
            timestamp=timestamp,
            exchange=self.exchange,
        )

    def normalize_event(self, raw_data: dict[str, Any]) -> MarketDataEvent:
        """Normalize raw market data event to internal format.

        Args:
            raw_data: Raw market data event from Cryptofeed

        Returns:
            Normalized MarketDataEvent instance
        """
        event_type = raw_data.get("type", "")

        if event_type == "book":
            order_book = self.normalize_order_book(raw_data)
            return OrderBookSnapshotEvent(
                symbol=order_book.symbol,
                exchange=self.exchange,
                timestamp=order_book.timestamp,
                order_book=order_book,
            )
        elif event_type == "trade":
            trade = self.normalize_trade(raw_data)
            return TradeEvent(
                symbol=trade.symbol,
                exchange=self.exchange,
                timestamp=trade.timestamp,
                trade=trade,
            )
        else:
            raise ValueError(f"Unknown event type: {event_type}")

    def validate_data(self, data: OrderBook | Trade | MarketDataEvent) -> bool:
        """Validate normalized data for completeness and consistency.

        Args:
            data: Normalized data to validate

        Returns:
            True if data is valid, False otherwise
        """
        try:
            if isinstance(data, OrderBook):
                return (
                    data.symbol
                    and data.exchange
                    and data.timestamp is not None
                    and (data.bid_price is not None or data.ask_price is not None)
                )
            elif isinstance(data, Trade):
                return (
                    data.trade_id
                    and data.symbol
                    and data.exchange
                    and data.price > 0
                    and data.size > 0
                    and data.timestamp is not None
                )
            else:
                return True  # MarketDataEvent validation handled by Pydantic
        except Exception as e:
            logger.warning(f"Data validation error: {e}")
            return False


class CryptofeedDataSource(RealTimeDataSource):
    """Real-time data source implementation using Cryptofeed."""

    def __init__(self, config: CryptofeedConfig):
        """Initialize Cryptofeed data source.

        Args:
            config: Cryptofeed configuration
        """
        super().__init__(config)
        self.config: CryptofeedConfig = config
        self._feed_handler: FeedHandler | None = None
        self._normalizer = CryptofeedNormalizer(config.exchange)
        self._event_queue: asyncio.Queue[MarketDataEvent] = asyncio.Queue(
            maxsize=config.buffer_size
        )
        self._order_books: dict[str, OrderBook] = {}
        self._running = False

        # Exchange class mapping
        self._exchange_classes = {
            "BINANCE": Binance,
            "COINBASE": Coinbase,
            "KRAKEN": Kraken,
            "BITFINEX": Bitfinex,
            "BYBIT": Bybit,
            "OKX": OKX,
        }

    async def connect(self) -> bool:
        """Establish connection to Cryptofeed.

        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Map exchange name to Cryptofeed exchange class
            exchange_name = self.config.exchange_mapping.get(
                self.config.exchange.lower(), self.config.exchange.upper()
            )

            if exchange_name not in self._exchange_classes:
                error_msg = f"Unsupported exchange: {exchange_name}"
                logger.error(error_msg)
                self._status.connected = False
                self._status.error_message = error_msg
                return False

            exchange_class = self._exchange_classes[exchange_name]

            # Create feed handler
            self._feed_handler = FeedHandler()

            # Set up callbacks
            book_callback = BookCallback(self._handle_book_update)
            trade_callback = TradeCallback(self._handle_trade)

            # Add feed to handler
            channels = []
            if L2_BOOK in self.config.subscription_types:
                channels.append(L2_BOOK)
            if TRADES in self.config.subscription_types:
                channels.append(TRADES)

            self._feed_handler.add_feed(
                exchange_class(
                    channels=channels,
                    symbols=self.config.symbols,
                    callbacks={
                        L2_BOOK: book_callback,
                        TRADES: trade_callback,
                    },
                )
            )

            # Update status
            self._status.connected = True
            self._status.last_update = datetime.now(UTC)
            self._status.error_message = None

            logger.info(f"Connected to {exchange_name} via Cryptofeed")
            return True

        except Exception as e:
            error_msg = f"Failed to connect to Cryptofeed: {e}"
            logger.error(error_msg)
            self._status.connected = False
            self._status.error_message = error_msg
            return False

    async def disconnect(self) -> None:
        """Close connection to Cryptofeed."""
        try:
            self._running = False

            if self._feed_handler:
                await self._feed_handler.stop_async()
                self._feed_handler = None

            self._status.connected = False
            logger.info("Disconnected from Cryptofeed")

        except Exception as e:
            logger.error(f"Error disconnecting from Cryptofeed: {e}")

    async def test_connection(self) -> bool:
        """Test if connection is working.

        Returns:
            True if connection is healthy, False otherwise
        """
        return self._status.connected and self._feed_handler is not None

    def get_supported_symbols(self) -> list[str]:
        """Get list of supported trading symbols.

        Returns:
            List of supported symbol names
        """
        # This would typically be fetched from the exchange API
        # For now, return common symbols
        return [
            "BTC-USD",
            "ETH-USD",
            "BTC-USDT",
            "ETH-USDT",
            "ADA-USD",
            "SOL-USD",
            "DOT-USD",
            "LINK-USD",
        ]

    def validate_symbol(self, symbol: str) -> bool:
        """Validate if symbol is supported by this data source.

        Args:
            symbol: Trading symbol to validate

        Returns:
            True if symbol is supported, False otherwise
        """
        return symbol in self.get_supported_symbols()

    async def _handle_book_update(self, data: dict[str, Any], timestamp: float) -> None:
        """Handle order book update from Cryptofeed.

        Args:
            data: Order book data from Cryptofeed
            timestamp: Update timestamp
        """
        try:
            symbol = data.get("symbol", "")

            # Create normalized order book
            raw_book_data = {
                "symbol": symbol,
                "timestamp": timestamp,
                "bid": data.get("book", {}).get(BID, {}),
                "ask": data.get("book", {}).get(ASK, {}),
            }

            order_book = self._normalizer.normalize_order_book(raw_book_data)

            if self._normalizer.validate_data(order_book):
                # Store order book
                self._order_books[symbol] = order_book

                # Create and queue snapshot event
                event = OrderBookSnapshotEvent(
                    symbol=symbol,
                    exchange=self.config.exchange,
                    timestamp=order_book.timestamp,
                    order_book=order_book,
                )

                await self._queue_event(event)
                self._status.last_update = datetime.now(UTC)

        except Exception as e:
            logger.error(f"Error handling book update: {e}")

    async def _handle_trade(self, data: dict[str, Any], timestamp: float) -> None:
        """Handle trade data from Cryptofeed.

        Args:
            data: Trade data from Cryptofeed
            timestamp: Trade timestamp
        """
        try:
            # Normalize trade data
            raw_trade_data = {
                "id": data.get("id", ""),
                "symbol": data.get("symbol", ""),
                "price": data.get("price", 0),
                "amount": data.get("amount", 0),
                "side": data.get("side", ""),
                "timestamp": timestamp,
            }

            trade = self._normalizer.normalize_trade(raw_trade_data)

            if self._normalizer.validate_data(trade):
                # Create and queue trade event
                event = TradeEvent(
                    symbol=trade.symbol,
                    exchange=self.config.exchange,
                    timestamp=trade.timestamp,
                    trade=trade,
                )

                await self._queue_event(event)
                self._status.last_update = datetime.now(UTC)

        except Exception as e:
            logger.error(f"Error handling trade: {e}")

    async def _queue_event(self, event: MarketDataEvent) -> None:
        """Queue market data event for consumption.

        Args:
            event: Market data event to queue
        """
        try:
            self._event_queue.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning("Event queue full, dropping event")

    async def subscribe_order_books(
        self, symbols: list[str], **kwargs
    ) -> AsyncGenerator[MarketDataEvent, None]:
        """Subscribe to real-time order book updates.

        Args:
            symbols: List of trading symbols to subscribe to
            **kwargs: Additional subscription parameters

        Yields:
            Real-time order book update events
        """
        if not self._status.connected:
            raise RuntimeError("Not connected to data source")

        self._running = True

        # Start feed handler in background
        feed_task = asyncio.create_task(self._feed_handler.run())

        try:
            while self._running:
                try:
                    # Wait for events with timeout
                    event = await asyncio.wait_for(
                        self._event_queue.get(), timeout=self.config.heartbeat_interval
                    )

                    if isinstance(event, OrderBookSnapshotEvent | OrderBookUpdateEvent):
                        yield event

                except TimeoutError:
                    # Send connection status event on timeout
                    status_event = ConnectionStatusEvent(
                        symbol="",
                        exchange=self.config.exchange,
                        timestamp=datetime.now(UTC),
                        status=(
                            ConnectionStatus.CONNECTED
                            if self._status.connected
                            else ConnectionStatus.DISCONNECTED
                        ),
                    )
                    yield status_event

        finally:
            self._running = False
            if not feed_task.done():
                feed_task.cancel()
                try:
                    await feed_task
                except asyncio.CancelledError:
                    pass

    async def subscribe_trades(
        self, symbols: list[str], **kwargs
    ) -> AsyncGenerator[MarketDataEvent, None]:
        """Subscribe to real-time trade executions.

        Args:
            symbols: List of trading symbols to subscribe to
            **kwargs: Additional subscription parameters

        Yields:
            Real-time trade events
        """
        if not self._status.connected:
            raise RuntimeError("Not connected to data source")

        self._running = True

        # Start feed handler in background
        feed_task = asyncio.create_task(self._feed_handler.run())

        try:
            while self._running:
                try:
                    # Wait for events with timeout
                    event = await asyncio.wait_for(
                        self._event_queue.get(), timeout=self.config.heartbeat_interval
                    )

                    if isinstance(event, TradeEvent):
                        yield event

                except TimeoutError:
                    # Send connection status event on timeout
                    status_event = ConnectionStatusEvent(
                        symbol="",
                        exchange=self.config.exchange,
                        timestamp=datetime.now(UTC),
                        status=(
                            ConnectionStatus.CONNECTED
                            if self._status.connected
                            else ConnectionStatus.DISCONNECTED
                        ),
                    )
                    yield status_event

        finally:
            self._running = False
            if not feed_task.done():
                feed_task.cancel()
                try:
                    await feed_task
                except asyncio.CancelledError:
                    pass

    async def subscribe_all(
        self, symbols: list[str], **kwargs
    ) -> AsyncGenerator[MarketDataEvent, None]:
        """Subscribe to all available real-time market data.

        Args:
            symbols: List of trading symbols to subscribe to
            **kwargs: Additional subscription parameters

        Yields:
            All real-time market data events
        """
        if not self._status.connected:
            raise RuntimeError("Not connected to data source")

        self._running = True

        # Start feed handler in background
        feed_task = asyncio.create_task(self._feed_handler.run())

        try:
            while self._running:
                try:
                    # Wait for events with timeout
                    event = await asyncio.wait_for(
                        self._event_queue.get(), timeout=self.config.heartbeat_interval
                    )

                    yield event

                except TimeoutError:
                    # Send connection status event on timeout
                    status_event = ConnectionStatusEvent(
                        symbol="",
                        exchange=self.config.exchange,
                        timestamp=datetime.now(UTC),
                        status=(
                            ConnectionStatus.CONNECTED
                            if self._status.connected
                            else ConnectionStatus.DISCONNECTED
                        ),
                    )
                    yield status_event

        finally:
            self._running = False
            if not feed_task.done():
                feed_task.cancel()
                try:
                    await feed_task
                except asyncio.CancelledError:
                    pass

    async def unsubscribe(self, symbols: list[str]) -> None:
        """Unsubscribe from market data for specific symbols.

        Args:
            symbols: List of trading symbols to unsubscribe from
        """
        # Cryptofeed doesn't support selective unsubscribe, so we stop the feed
        logger.info(f"Unsubscribing from symbols: {symbols}")
        self._running = False

    async def unsubscribe_all(self) -> None:
        """Unsubscribe from all market data subscriptions."""
        logger.info("Unsubscribing from all symbols")
        self._running = False
