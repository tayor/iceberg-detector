"""Data models and ingestion modules for order book data.

This package provides comprehensive data structures and processing capabilities
for limit order book (LOB) data including:

- Core data models (Order, OrderBook, Trade, PriceLevel)
- Market data events and event processing
- Order book state management and historical tracking
- Data validation using Pydantic models

All models include robust validation, serialization, and type safety.
"""

# Optional: cryptofeed connector (requires cryptofeed package)
try:
    from .cryptofeed_connector import (
        CryptofeedConfig,
        CryptofeedDataSource,
        CryptofeedNormalizer,
    )
    _CRYPTOFEED_AVAILABLE = True
except ImportError:
    CryptofeedConfig = None
    CryptofeedDataSource = None
    CryptofeedNormalizer = None
    _CRYPTOFEED_AVAILABLE = False
from .events import (
    BaseEvent,
    ConnectionStatus,
    ConnectionStatusEvent,
    EventProcessor,
    EventType,
    HeartbeatEvent,
    MarketDataEvent,
    OrderAction,
    OrderAddEvent,
    OrderBookSnapshotEvent,
    OrderBookUpdateEvent,
    OrderCancelEvent,
    OrderUpdateEvent,
    TradeEvent,
)
from .ingestion import (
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
from .models import (
    Order,
    OrderBook,
    OrderBookSide,
    OrderBookSnapshot,
    OrderSide,
    OrderStatus,
    OrderType,
    PriceLevel,
    Trade,
    TradeType,
)
from .normalization import (
    BasicQualityController,
    DataFilter,
    DataQualityLevel,
    NormalizationConfig,
    NormalizationError,
    NormalizationPipeline,
    NormalizationStats,
    NormalizedData,
    QualityAssessment,
    QualityController,
    TimeFilter,
)
from .orderbook import (
    OrderBookHistory,
    OrderBookManager,
)
from .loaders import DataLoader
from .sample_data import (
    SampleDataConfig,
    SampleDataGenerator,
    SampleDataType,
    create_sample_normalized_data,
    create_sample_raw_data,
    save_sample_data_to_json,
)
# Optional: tardis connector (requires tardis-dev package)
try:
    from .tardis_connector import (
        TardisConfig,
        TardisConnector,
        TardisNormalizer,
    )
    _TARDIS_AVAILABLE = True
except ImportError:
    TardisConfig = None
    TardisConnector = None
    TardisNormalizer = None
    _TARDIS_AVAILABLE = False

__all__ = [
    # Core models
    "Order",
    "OrderBook",
    "OrderBookSide",
    "OrderBookSnapshot",
    "OrderSide",
    "OrderStatus",
    "OrderType",
    "PriceLevel",
    "Trade",
    "TradeType",
    # Events
    "BaseEvent",
    "ConnectionStatus",
    "ConnectionStatusEvent",
    "EventProcessor",
    "EventType",
    "HeartbeatEvent",
    "MarketDataEvent",
    "OrderAction",
    "OrderAddEvent",
    "OrderBookSnapshotEvent",
    "OrderBookUpdateEvent",
    "OrderCancelEvent",
    "OrderUpdateEvent",
    "TradeEvent",
    # Order book management
    "OrderBookHistory",
    "OrderBookManager",
    # Data ingestion
    "DataSource",
    "DataSourceConfig",
    "DataSourceRegistry",
    "DataSourceStatus",
    "DataNormalizer",
    "DataQuality",
    "HistoricalDataSource",
    "HistoricalDataConfig",
    "RealTimeDataSource",
    "RealTimeDataConfig",
    # Tardis.dev connector
    "TardisConfig",
    "TardisConnector",
    "TardisNormalizer",
    # Cryptofeed connector
    "CryptofeedConfig",
    "CryptofeedDataSource",
    "CryptofeedNormalizer",
    # Normalization pipeline
    "NormalizationConfig",
    "NormalizationPipeline",
    "NormalizationStats",
    "NormalizedData",
    "QualityAssessment",
    "DataQualityLevel",
    "DataFilter",
    "QualityController",
    "TimeFilter",
    "BasicQualityController",
    "NormalizationError",
    "DataLoader",
    # Sample data
    "SampleDataConfig",
    "SampleDataGenerator",
    "SampleDataType",
    "create_sample_raw_data",
    "create_sample_normalized_data",
    "save_sample_data_to_json",
]
