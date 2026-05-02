"""Data normalization pipeline for processing raw market data.

This module provides a unified pipeline for normalizing market data from
different exchanges and data sources into consistent internal formats.
"""

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from .events import MarketDataEvent
from .ingestion import DataNormalizer
from .models import OrderBook, Trade

logger = logging.getLogger(__name__)

T = TypeVar("T", OrderBook, Trade, MarketDataEvent)


class NormalizationError(Exception):
    """Exception raised when data normalization fails."""

    pass


class DataQualityLevel(str, Enum):
    """Data quality level enumeration."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INVALID = "invalid"


class NormalizationConfig(BaseModel):
    """Configuration for data normalization pipeline."""

    model_config = ConfigDict(validate_assignment=True)

    # Quality control settings
    strict_validation: bool = Field(
        default=True, description="Enable strict data validation"
    )
    drop_invalid_data: bool = Field(
        default=True, description="Drop data that fails validation"
    )
    max_price_deviation: float | None = Field(
        default=0.1,
        description="Maximum price deviation as percentage (None to disable)",
    )
    min_order_size: Decimal | None = Field(
        default=Decimal("0.00000001"),
        description="Minimum order size (None to disable)",
    )
    max_order_size: Decimal | None = Field(
        default=None, description="Maximum order size (None to disable)"
    )

    # Processing settings
    enable_deduplication: bool = Field(
        default=True, description="Enable duplicate detection"
    )
    enable_sequence_validation: bool = Field(
        default=True, description="Enable sequence number validation"
    )
    timestamp_tolerance_ms: int = Field(
        default=1000, description="Timestamp tolerance in milliseconds for ordering"
    )

    # Performance settings
    batch_size: int = Field(default=1000, description="Batch size for processing")
    max_queue_size: int = Field(default=10000, description="Maximum queue size")


class NormalizationStats(BaseModel):
    """Statistics for data normalization process."""

    model_config = ConfigDict(frozen=True)

    total_processed: int = Field(default=0, description="Total messages processed")
    successful_normalizations: int = Field(
        default=0, description="Successful normalizations"
    )
    failed_normalizations: int = Field(default=0, description="Failed normalizations")
    duplicates_removed: int = Field(default=0, description="Duplicate messages removed")
    quality_issues: int = Field(default=0, description="Messages with quality issues")
    sequence_errors: int = Field(default=0, description="Messages with sequence errors")

    @property
    def success_rate(self) -> float:
        """Calculate success rate as percentage."""
        if self.total_processed == 0:
            return 0.0
        return (self.successful_normalizations / self.total_processed) * 100.0

    @property
    def failure_rate(self) -> float:
        """Calculate failure rate as percentage."""
        if self.total_processed == 0:
            return 0.0
        return (self.failed_normalizations / self.total_processed) * 100.0


class QualityAssessment(BaseModel):
    """Assessment of data quality for a normalized data item."""

    model_config = ConfigDict(frozen=True)

    level: DataQualityLevel = Field(..., description="Overall quality level")
    issues: list[str] = Field(
        default_factory=list, description="List of quality issues"
    )
    warnings: list[str] = Field(default_factory=list, description="List of warnings")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @property
    def is_valid(self) -> bool:
        """Check if data quality is acceptable."""
        return self.level != DataQualityLevel.INVALID

    @property
    def has_issues(self) -> bool:
        """Check if data has any quality issues."""
        return len(self.issues) > 0 or len(self.warnings) > 0


class NormalizedData(BaseModel, Generic[T]):
    """Container for normalized data with quality assessment."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    data: T = Field(..., description="Normalized data")
    quality: QualityAssessment = Field(..., description="Quality assessment")
    source: str = Field(..., description="Data source identifier")
    original_data: dict[str, Any] | None = Field(None, description="Original raw data")
    processing_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(), description="When data was processed"
    )


class DataFilter(ABC):
    """Abstract base class for data filters."""

    @abstractmethod
    def should_process(self, raw_data: dict[str, Any], source: str) -> bool:
        """Determine if raw data should be processed.

        Args:
            raw_data: Raw data to evaluate
            source: Source identifier

        Returns:
            True if data should be processed, False otherwise
        """
        pass


class QualityController(ABC):
    """Abstract base class for quality control."""

    @abstractmethod
    def assess_quality(
        self, data: OrderBook | Trade | MarketDataEvent
    ) -> QualityAssessment:
        """Assess the quality of normalized data.

        Args:
            data: Normalized data to assess

        Returns:
            Quality assessment for the data
        """
        pass


class TimeFilter(DataFilter):
    """Filter data based on timestamp criteria."""

    def __init__(
        self, start_time: datetime | None = None, end_time: datetime | None = None
    ):
        """Initialize time filter.

        Args:
            start_time: Minimum timestamp (None for no limit)
            end_time: Maximum timestamp (None for no limit)
        """
        self.start_time = start_time
        self.end_time = end_time

    def should_process(self, raw_data: dict[str, Any], source: str) -> bool:
        """Check if data timestamp is within acceptable range."""
        timestamp_field = raw_data.get("timestamp")
        if not timestamp_field:
            return True  # No timestamp to filter on

        try:
            if isinstance(timestamp_field, str):
                timestamp = datetime.fromisoformat(
                    timestamp_field.replace("Z", "+00:00")
                )
            elif isinstance(timestamp_field, (int, float)):
                if timestamp_field > 1e12:  # Milliseconds
                    timestamp_field = timestamp_field / 1000
                timestamp = datetime.fromtimestamp(timestamp_field)
            else:
                return True  # Unknown timestamp format

            if self.start_time and timestamp < self.start_time:
                return False

            if self.end_time and timestamp > self.end_time:
                return False

            return True

        except (ValueError, TypeError):
            logger.warning(f"Invalid timestamp format: {timestamp_field}")
            return True  # Don't filter out if we can't parse


class BasicQualityController(QualityController):
    """Basic quality controller for data validation."""

    def __init__(self, config: NormalizationConfig):
        """Initialize quality controller with configuration."""
        self.config = config

    def assess_quality(
        self, data: OrderBook | Trade | MarketDataEvent
    ) -> QualityAssessment:
        """Assess quality of normalized data."""
        issues = []
        warnings = []
        metadata = {}

        try:
            if isinstance(data, OrderBook):
                quality_level, order_book_issues, order_book_warnings = (
                    self._assess_order_book(data)
                )
                issues.extend(order_book_issues)
                warnings.extend(order_book_warnings)

            elif isinstance(data, Trade):
                quality_level, trade_issues, trade_warnings = self._assess_trade(data)
                issues.extend(trade_issues)
                warnings.extend(trade_warnings)

            elif isinstance(data, MarketDataEvent):
                quality_level, event_issues, event_warnings = self._assess_event(data)
                issues.extend(event_issues)
                warnings.extend(event_warnings)

            else:
                quality_level = DataQualityLevel.INVALID
                issues.append(f"Unknown data type: {type(data)}")

            # Override quality level if there are critical issues
            if issues and self.config.strict_validation:
                quality_level = DataQualityLevel.INVALID

        except Exception as e:
            quality_level = DataQualityLevel.INVALID
            issues.append(f"Quality assessment failed: {e}")

        return QualityAssessment(
            level=quality_level, issues=issues, warnings=warnings, metadata=metadata
        )

    def _assess_order_book(
        self, order_book: OrderBook
    ) -> tuple[DataQualityLevel, list[str], list[str]]:
        """Assess order book quality."""
        issues = []
        warnings = []

        # Check basic completeness
        if not order_book.symbol:
            issues.append("Missing symbol")

        if not order_book.exchange:
            issues.append("Missing exchange")

        # Check order book structure
        if len(order_book.bids.levels) == 0 and len(order_book.asks.levels) == 0:
            issues.append("Order book is completely empty")

        # Check spread reasonableness
        if order_book.bid_price and order_book.ask_price:
            if order_book.bid_price >= order_book.ask_price:
                issues.append("Crossed order book (bid >= ask)")

            spread = order_book.spread
            if spread and self.config.max_price_deviation:
                mid_price = order_book.mid_price
                if mid_price and spread / mid_price > self.config.max_price_deviation:
                    warnings.append("Unusually wide spread")

        # Check individual levels
        for side_name, side in [("bids", order_book.bids), ("asks", order_book.asks)]:
            for i, level in enumerate(side.levels):
                if level.size <= 0:
                    issues.append(f"Invalid size in {side_name} level {i}")

                if (
                    self.config.min_order_size
                    and level.size < self.config.min_order_size
                ):
                    warnings.append(f"Very small size in {side_name} level {i}")

        # Determine quality level
        if issues:
            quality_level = DataQualityLevel.INVALID
        elif warnings:
            quality_level = DataQualityLevel.MEDIUM
        else:
            quality_level = DataQualityLevel.HIGH

        return quality_level, issues, warnings

    def _assess_trade(
        self, trade: Trade
    ) -> tuple[DataQualityLevel, list[str], list[str]]:
        """Assess trade quality."""
        issues = []
        warnings = []

        # Check basic completeness
        if not trade.trade_id:
            issues.append("Missing trade ID")

        if not trade.symbol:
            issues.append("Missing symbol")

        if not trade.exchange:
            issues.append("Missing exchange")

        # Check trade values
        if trade.price <= 0:
            issues.append("Invalid price")

        if trade.size <= 0:
            issues.append("Invalid size")

        # Check size limits
        if self.config.min_order_size and trade.size < self.config.min_order_size:
            warnings.append("Very small trade size")

        if self.config.max_order_size and trade.size > self.config.max_order_size:
            warnings.append("Very large trade size")

        # Determine quality level
        if issues:
            quality_level = DataQualityLevel.INVALID
        elif warnings:
            quality_level = DataQualityLevel.MEDIUM
        else:
            quality_level = DataQualityLevel.HIGH

        return quality_level, issues, warnings

    def _assess_event(
        self, event: MarketDataEvent
    ) -> tuple[DataQualityLevel, list[str], list[str]]:
        """Assess market data event quality."""
        issues = []
        warnings = []

        # Check basic completeness
        if not event.symbol:
            issues.append("Missing symbol")

        if not event.exchange:
            issues.append("Missing exchange")

        if not event.timestamp:
            issues.append("Missing timestamp")

        # Determine quality level
        if issues:
            quality_level = DataQualityLevel.INVALID
        elif warnings:
            quality_level = DataQualityLevel.MEDIUM
        else:
            quality_level = DataQualityLevel.HIGH

        return quality_level, issues, warnings


class NormalizationPipeline:
    """Main data normalization pipeline."""

    def __init__(self, config: NormalizationConfig):
        """Initialize normalization pipeline.

        Args:
            config: Configuration for the pipeline
        """
        self.config = config
        self.normalizers: dict[str, DataNormalizer] = {}
        self.filters: list[DataFilter] = []
        self.quality_controller = BasicQualityController(config)
        self.stats = NormalizationStats()
        self._seen_hashes: set = set() if config.enable_deduplication else None

    def register_normalizer(self, source: str, normalizer: DataNormalizer) -> None:
        """Register a data normalizer for a specific source.

        Args:
            source: Source identifier (e.g., 'binance', 'coinbase')
            normalizer: Data normalizer instance
        """
        self.normalizers[source] = normalizer
        logger.info(f"Registered normalizer for source: {source}")

    def add_filter(self, filter_instance: DataFilter) -> None:
        """Add a data filter to the pipeline.

        Args:
            filter_instance: Filter to add
        """
        self.filters.append(filter_instance)
        logger.info(f"Added filter: {type(filter_instance).__name__}")

    def set_quality_controller(self, controller: QualityController) -> None:
        """Set the quality controller for the pipeline.

        Args:
            controller: Quality controller instance
        """
        self.quality_controller = controller
        logger.info(f"Set quality controller: {type(controller).__name__}")

    def normalize_order_book(
        self, raw_data: dict[str, Any], source: str
    ) -> NormalizedData[OrderBook] | None:
        """Normalize raw order book data.

        Args:
            raw_data: Raw order book data
            source: Data source identifier

        Returns:
            Normalized order book data or None if processing failed
        """
        return self._normalize_data(raw_data, source, "order_book")

    def normalize_trade(
        self, raw_data: dict[str, Any], source: str
    ) -> NormalizedData[Trade] | None:
        """Normalize raw trade data.

        Args:
            raw_data: Raw trade data
            source: Data source identifier

        Returns:
            Normalized trade data or None if processing failed
        """
        return self._normalize_data(raw_data, source, "trade")

    def normalize_event(
        self, raw_data: dict[str, Any], source: str
    ) -> NormalizedData[MarketDataEvent] | None:
        """Normalize raw market data event.

        Args:
            raw_data: Raw event data
            source: Data source identifier

        Returns:
            Normalized event data or None if processing failed
        """
        return self._normalize_data(raw_data, source, "event")

    def _normalize_data(
        self, raw_data: dict[str, Any], source: str, data_type: str
    ) -> NormalizedData | None:
        """Internal method to normalize data.

        Args:
            raw_data: Raw data to normalize
            source: Data source identifier
            data_type: Type of data ('order_book', 'trade', 'event')

        Returns:
            Normalized data or None if processing failed
        """
        # Update stats
        self.stats = NormalizationStats(
            total_processed=self.stats.total_processed + 1,
            successful_normalizations=self.stats.successful_normalizations,
            failed_normalizations=self.stats.failed_normalizations,
            duplicates_removed=self.stats.duplicates_removed,
            quality_issues=self.stats.quality_issues,
            sequence_errors=self.stats.sequence_errors,
        )

        try:
            # Apply filters
            for filter_instance in self.filters:
                if not filter_instance.should_process(raw_data, source):
                    logger.debug(
                        f"Data filtered out by {type(filter_instance).__name__}"
                    )
                    return None

            # Check for normalizer
            normalizer = self.normalizers.get(source)
            if not normalizer:
                logger.error(f"No normalizer registered for source: {source}")
                self._update_failed_stats()
                return None

            # Check for duplicates
            if self._seen_hashes is not None:
                data_hash = hash(str(raw_data))
                if data_hash in self._seen_hashes:
                    self.stats = self.stats.model_copy(
                        update={"duplicates_removed": self.stats.duplicates_removed + 1}
                    )
                    logger.debug("Duplicate data detected and removed")
                    return None
                self._seen_hashes.add(data_hash)

            # Normalize data
            if data_type == "order_book":
                normalized = normalizer.normalize_order_book(raw_data)
            elif data_type == "trade":
                normalized = normalizer.normalize_trade(raw_data)
            elif data_type == "event":
                normalized = normalizer.normalize_event(raw_data)
            else:
                raise ValueError(f"Unknown data type: {data_type}")

            # Assess quality
            quality = self.quality_controller.assess_quality(normalized)

            # Handle quality issues
            if not quality.is_valid and self.config.drop_invalid_data:
                self.stats = self.stats.model_copy(
                    update={"quality_issues": self.stats.quality_issues + 1}
                )
                logger.warning(f"Dropping invalid data: {quality.issues}")
                self._update_failed_stats()
                return None

            # Create normalized data container
            result = NormalizedData(
                data=normalized,
                quality=quality,
                source=source,
                original_data=raw_data if logger.isEnabledFor(logging.DEBUG) else None,
            )

            # Update success stats
            self.stats = self.stats.model_copy(
                update={
                    "successful_normalizations": self.stats.successful_normalizations
                    + 1
                }
            )

            if quality.has_issues:
                self.stats = self.stats.model_copy(
                    update={"quality_issues": self.stats.quality_issues + 1}
                )

            return result

        except Exception as e:
            logger.error(f"Normalization failed for {source} {data_type}: {e}")
            self._update_failed_stats()
            return None

    def _update_failed_stats(self) -> None:
        """Update failure statistics."""
        self.stats = self.stats.model_copy(
            update={"failed_normalizations": self.stats.failed_normalizations + 1}
        )

    def get_stats(self) -> NormalizationStats:
        """Get current pipeline statistics.

        Returns:
            Current normalization statistics
        """
        return self.stats

    def reset_stats(self) -> None:
        """Reset pipeline statistics."""
        self.stats = NormalizationStats()
        if self._seen_hashes is not None:
            self._seen_hashes.clear()
        logger.info("Pipeline statistics reset")

    def list_normalizers(self) -> list[str]:
        """List registered normalizer sources.

        Returns:
            List of registered source identifiers
        """
        return list(self.normalizers.keys())

    def list_filters(self) -> list[str]:
        """List active filter types.

        Returns:
            List of active filter class names
        """
        return [type(f).__name__ for f in self.filters]
