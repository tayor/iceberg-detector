"""Abstract data source interfaces for market data ingestion.

This module defines the core interfaces and abstract base classes for
ingesting market data from various sources including historical data
providers and real-time feeds.
"""

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .events import MarketDataEvent
from .models import OrderBook, Trade


class DataSourceConfig(BaseModel):
    """Base configuration for data sources."""

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    name: str = Field(..., description="Data source name")
    exchange: str = Field(..., description="Exchange identifier")
    symbols: list[str] = Field(
        default_factory=list, description="Trading symbols to monitor"
    )
    enabled: bool = Field(default=True, description="Whether data source is enabled")
    timeout_seconds: int = Field(
        default=30, description="Connection timeout in seconds"
    )
    retry_attempts: int = Field(default=3, description="Number of retry attempts")
    retry_delay: float = Field(
        default=1.0, description="Delay between retries in seconds"
    )


class HistoricalDataConfig(DataSourceConfig):
    """Configuration for historical data sources."""

    start_date: datetime = Field(..., description="Start date for historical data")
    end_date: datetime = Field(..., description="End date for historical data")
    data_types: list[str] = Field(
        default_factory=lambda: ["order_book_updates", "trades"],
        description="Types of data to fetch",
    )
    batch_size: int = Field(default=1000, description="Number of records per batch")


class RealTimeDataConfig(DataSourceConfig):
    """Configuration for real-time data sources."""

    buffer_size: int = Field(default=10000, description="Internal buffer size")
    heartbeat_interval: int = Field(
        default=30, description="Heartbeat interval in seconds"
    )
    reconnect_attempts: int = Field(default=5, description="Reconnection attempts")


class DataQuality(BaseModel):
    """Data quality metrics for ingested data."""

    model_config = ConfigDict(frozen=True)

    total_messages: int = Field(..., description="Total messages received")
    valid_messages: int = Field(..., description="Valid messages processed")
    error_messages: int = Field(..., description="Messages with errors")
    duplicate_messages: int = Field(
        default=0, description="Duplicate messages filtered"
    )
    out_of_order_messages: int = Field(default=0, description="Out-of-order messages")
    missing_sequence_numbers: int = Field(
        default=0, description="Missing sequence numbers"
    )

    @property
    def error_rate(self) -> float:
        """Calculate error rate as percentage."""
        if self.total_messages == 0:
            return 0.0
        return (self.error_messages / self.total_messages) * 100.0

    @property
    def validity_rate(self) -> float:
        """Calculate validity rate as percentage."""
        if self.total_messages == 0:
            return 0.0
        return (self.valid_messages / self.total_messages) * 100.0


class DataSourceStatus(BaseModel):
    """Current status of a data source."""

    model_config = ConfigDict(validate_assignment=True)

    connected: bool = Field(default=False, description="Connection status")
    last_update: datetime | None = Field(
        None, description="Last data received timestamp"
    )
    error_message: str | None = Field(None, description="Latest error message")
    quality_metrics: DataQuality | None = Field(
        None, description="Data quality metrics"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )


class DataSource(ABC):
    """Abstract base class for all market data sources.

    Defines the common interface that all data sources must implement,
    whether they provide historical data, real-time feeds, or both.
    """

    def __init__(self, config: DataSourceConfig):
        """Initialize data source with configuration."""
        self.config = config
        self._status = DataSourceStatus()

    @property
    def name(self) -> str:
        """Get data source name."""
        return self.config.name

    @property
    def exchange(self) -> str:
        """Get exchange identifier."""
        return self.config.exchange

    @property
    def status(self) -> DataSourceStatus:
        """Get current data source status."""
        return self._status

    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection to data source.

        Returns:
            True if connection successful, False otherwise
        """
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """Close connection to data source."""
        pass

    @abstractmethod
    async def test_connection(self) -> bool:
        """Test if connection is working.

        Returns:
            True if connection is healthy, False otherwise
        """
        pass

    @abstractmethod
    def get_supported_symbols(self) -> list[str]:
        """Get list of supported trading symbols.

        Returns:
            List of supported symbol names
        """
        pass

    @abstractmethod
    def validate_symbol(self, symbol: str) -> bool:
        """Validate if symbol is supported by this data source.

        Args:
            symbol: Trading symbol to validate

        Returns:
            True if symbol is supported, False otherwise
        """
        pass


class HistoricalDataSource(DataSource):
    """Abstract base class for historical market data sources.

    Provides interfaces for fetching historical order book snapshots,
    trades, and other market data for backtesting and analysis.
    """

    def __init__(self, config: HistoricalDataConfig):
        """Initialize historical data source."""
        super().__init__(config)
        self.config: HistoricalDataConfig = config

    @abstractmethod
    async def fetch_order_books(
        self, symbol: str, start_date: datetime, end_date: datetime, **kwargs
    ) -> AsyncGenerator[OrderBook, None]:
        """Fetch historical order book snapshots.

        Args:
            symbol: Trading symbol
            start_date: Start date for data
            end_date: End date for data
            **kwargs: Additional parameters specific to data source

        Yields:
            OrderBook snapshots in chronological order
        """
        pass

    @abstractmethod
    async def fetch_trades(
        self, symbol: str, start_date: datetime, end_date: datetime, **kwargs
    ) -> AsyncGenerator[Trade, None]:
        """Fetch historical trade executions.

        Args:
            symbol: Trading symbol
            start_date: Start date for data
            end_date: End date for data
            **kwargs: Additional parameters specific to data source

        Yields:
            Trade executions in chronological order
        """
        pass

    @abstractmethod
    async def fetch_events(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        event_types: list[str] | None = None,
        **kwargs,
    ) -> AsyncGenerator[MarketDataEvent, None]:
        """Fetch historical market data events.

        Args:
            symbol: Trading symbol
            start_date: Start date for data
            end_date: End date for data
            event_types: List of event types to fetch (None for all)
            **kwargs: Additional parameters specific to data source

        Yields:
            Market data events in chronological order
        """
        pass

    @abstractmethod
    async def get_available_date_range(
        self, symbol: str
    ) -> tuple[datetime | None, datetime | None]:
        """Get available date range for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            Tuple of (earliest_date, latest_date) or (None, None) if unavailable
        """
        pass


class RealTimeDataSource(DataSource):
    """Abstract base class for real-time market data sources.

    Provides interfaces for subscribing to live market data feeds
    including order book updates, trades, and other real-time events.
    """

    def __init__(self, config: RealTimeDataConfig):
        """Initialize real-time data source."""
        super().__init__(config)
        self.config: RealTimeDataConfig = config

    @abstractmethod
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
        pass

    @abstractmethod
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
        pass

    @abstractmethod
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
        pass

    @abstractmethod
    async def unsubscribe(self, symbols: list[str]) -> None:
        """Unsubscribe from market data for specific symbols.

        Args:
            symbols: List of trading symbols to unsubscribe from
        """
        pass

    @abstractmethod
    async def unsubscribe_all(self) -> None:
        """Unsubscribe from all market data subscriptions."""
        pass


class DataNormalizer(ABC):
    """Abstract base class for normalizing market data from different sources.

    Provides interfaces for converting raw market data from various
    exchanges and data providers into standardized internal formats.
    """

    @abstractmethod
    def normalize_order_book(self, raw_data: dict[str, Any]) -> OrderBook:
        """Normalize raw order book data to internal format.

        Args:
            raw_data: Raw order book data from data source

        Returns:
            Normalized OrderBook instance

        Raises:
            ValueError: If raw_data cannot be normalized
        """
        pass

    @abstractmethod
    def normalize_trade(self, raw_data: dict[str, Any]) -> Trade:
        """Normalize raw trade data to internal format.

        Args:
            raw_data: Raw trade data from data source

        Returns:
            Normalized Trade instance

        Raises:
            ValueError: If raw_data cannot be normalized
        """
        pass

    @abstractmethod
    def normalize_event(self, raw_data: dict[str, Any]) -> MarketDataEvent:
        """Normalize raw market data event to internal format.

        Args:
            raw_data: Raw market data event from data source

        Returns:
            Normalized MarketDataEvent instance

        Raises:
            ValueError: If raw_data cannot be normalized
        """
        pass

    @abstractmethod
    def validate_data(self, data: OrderBook | Trade | MarketDataEvent) -> bool:
        """Validate normalized data for completeness and consistency.

        Args:
            data: Normalized data to validate

        Returns:
            True if data is valid, False otherwise
        """
        pass


class DataIngestionInterface(ABC):
    """Interface for data ingestion used by backtesting and analysis systems.

    This interface provides standardized methods for retrieving historical
    market data for analysis purposes.
    """

    @abstractmethod
    def get_historical_orderbooks(
        self,
        symbol: str,
        exchange: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 1000,
    ) -> list[OrderBook]:
        """Fetch historical order book snapshots.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Start time for data
            end_time: End time for data
            limit: Maximum number of records

        Returns:
            List of order book snapshots
        """
        pass

    @abstractmethod
    def get_historical_trades(
        self,
        symbol: str,
        exchange: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 1000,
    ) -> list[Trade]:
        """Fetch historical trade executions.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Start time for data
            end_time: End time for data
            limit: Maximum number of records

        Returns:
            List of trade executions
        """
        pass


class DataSourceRegistry:
    """Registry for managing multiple data sources.

    Provides a centralized way to register, configure, and manage
    different data sources within the application.
    """

    def __init__(self):
        """Initialize data source registry."""
        self._sources: dict[str, DataSource] = {}
        self._normalizers: dict[str, DataNormalizer] = {}

    def register_source(self, source: DataSource) -> None:
        """Register a data source.

        Args:
            source: Data source to register
        """
        self._sources[source.name] = source

    def register_normalizer(self, exchange: str, normalizer: DataNormalizer) -> None:
        """Register a data normalizer for an exchange.

        Args:
            exchange: Exchange identifier
            normalizer: Data normalizer for the exchange
        """
        self._normalizers[exchange] = normalizer

    def get_source(self, name: str) -> DataSource | None:
        """Get registered data source by name.

        Args:
            name: Data source name

        Returns:
            Data source instance or None if not found
        """
        return self._sources.get(name)

    def get_normalizer(self, exchange: str) -> DataNormalizer | None:
        """Get registered normalizer for exchange.

        Args:
            exchange: Exchange identifier

        Returns:
            Data normalizer instance or None if not found
        """
        return self._normalizers.get(exchange)

    def list_sources(self) -> list[str]:
        """Get list of registered data source names.

        Returns:
            List of data source names
        """
        return list(self._sources.keys())

    def list_normalizers(self) -> list[str]:
        """Get list of exchanges with registered normalizers.

        Returns:
            List of exchange identifiers
        """
        return list(self._normalizers.keys())

    async def connect_all(self) -> dict[str, bool]:
        """Connect to all registered data sources.

        Returns:
            Dictionary mapping source names to connection results
        """
        results = {}
        for name, source in self._sources.items():
            try:
                results[name] = await source.connect()
            except Exception as e:
                results[name] = False
                source._status.error_message = str(e)
        return results

    async def disconnect_all(self) -> None:
        """Disconnect from all registered data sources."""
        for source in self._sources.values():
            try:
                await source.disconnect()
            except Exception:
                pass  # Ignore disconnection errors

    def get_status_summary(self) -> dict[str, DataSourceStatus]:
        """Get status summary for all registered sources.

        Returns:
            Dictionary mapping source names to their status
        """
        return {name: source.status for name, source in self._sources.items()}
