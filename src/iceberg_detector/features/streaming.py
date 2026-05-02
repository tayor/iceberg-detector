"""Streaming feature computation for real-time iceberg detection.

This module provides real-time feature computation capabilities that process
streaming market data events and maintain feature state for live detection.
"""

import asyncio
import logging
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from ..data.events import (
    MarketDataEvent,
    OrderBookSnapshotEvent,
    TradeEvent,
)
from ..data.models import OrderBook, Trade
from .pipeline import FeatureEngineeringPipeline

logger = logging.getLogger(__name__)


class StreamingFeatureConfig(BaseModel):
    """Configuration for streaming feature computation."""

    update_interval_ms: int = Field(
        default=100, description="Feature update interval in milliseconds"
    )
    window_sizes: list[int] = Field(
        default_factory=lambda: [30, 60, 300, 1800],
        description="Time windows for features in seconds",
    )
    max_history_items: int = Field(
        default=10000, description="Maximum items to keep in history"
    )
    feature_output_queue_size: int = Field(
        default=1000, description="Output queue size for features"
    )
    buffer_size: int = Field(
        default=5000, description="Internal buffer size for events"
    )
    enable_feature_caching: bool = Field(
        default=True, description="Enable feature caching"
    )

    # Performance settings
    batch_processing: bool = Field(
        default=True, description="Process events in batches"
    )
    batch_size: int = Field(default=50, description="Batch size for processing")
    parallel_computation: bool = Field(
        default=False, description="Enable parallel feature computation"
    )

    # Quality control
    max_computation_time_ms: int = Field(
        default=50, description="Max computation time per update"
    )
    error_threshold_count: int = Field(
        default=10, description="Max errors before stopping"
    )

    # Output control
    only_changed_features: bool = Field(
        default=False, description="Only output changed features"
    )
    feature_change_threshold: float = Field(
        default=0.001, description="Threshold for feature changes"
    )


class StreamingFeatureResult(BaseModel):
    """Result from streaming feature computation."""

    symbol: str = Field(..., description="Trading symbol")
    timestamp: datetime = Field(..., description="Computation timestamp")
    features: dict[str, float] = Field(..., description="Computed features")
    computation_time_ms: float = Field(
        ..., description="Computation time in milliseconds"
    )
    event_count: int = Field(..., description="Number of events processed")

    # Metadata
    orderbook_age_ms: int | None = Field(None, description="Age of order book data")
    trade_count_window: int | None = Field(
        None, description="Trade count in current window"
    )
    feature_quality_score: float | None = Field(
        None, description="Quality score of features"
    )


class StreamingBuffer:
    """Buffer for maintaining streaming data history."""

    def __init__(self, max_size: int = 10000, max_age_seconds: int = 3600):
        """Initialize streaming buffer.

        Args:
            max_size: Maximum number of items to keep
            max_age_seconds: Maximum age of items in seconds
        """
        self.max_size = max_size
        self.max_age_seconds = max_age_seconds
        self.trades = deque(maxlen=max_size)
        self.orderbooks = deque(maxlen=max_size)
        self.timestamps = deque(maxlen=max_size)

    def add_trade(self, trade: Trade) -> None:
        """Add trade to buffer."""
        self.trades.append(trade)
        self.timestamps.append(trade.timestamp)
        self._cleanup_old_data()

    def add_orderbook(self, orderbook: OrderBook) -> None:
        """Add order book to buffer."""
        self.orderbooks.append(orderbook)
        self.timestamps.append(orderbook.timestamp)
        self._cleanup_old_data()

    def get_trades_in_window(self, window_seconds: int) -> list[Trade]:
        """Get trades within time window."""
        cutoff = datetime.now(UTC) - timedelta(seconds=window_seconds)
        return [trade for trade in self.trades if trade.timestamp >= cutoff]

    def get_latest_orderbook(self) -> OrderBook | None:
        """Get most recent order book."""
        return self.orderbooks[-1] if self.orderbooks else None

    def _cleanup_old_data(self) -> None:
        """Remove old data from buffer."""
        cutoff = datetime.now(UTC) - timedelta(seconds=self.max_age_seconds)

        # Remove old trades
        while self.trades and self.trades[0].timestamp < cutoff:
            self.trades.popleft()

        # Remove old order books
        while self.orderbooks and self.orderbooks[0].timestamp < cutoff:
            self.orderbooks.popleft()

        # Remove old timestamps
        while self.timestamps and self.timestamps[0] < cutoff:
            self.timestamps.popleft()


class StreamingFeatureProcessor:
    """Real-time feature processor for streaming market data."""

    def __init__(self, config: StreamingFeatureConfig):
        """Initialize streaming feature processor.

        Args:
            config: Configuration for streaming features
        """
        self.config = config
        self.feature_pipeline = FeatureEngineeringPipeline(
            enable_caching=config.enable_feature_caching
        )

        # Streaming state management
        self.buffers: dict[str, StreamingBuffer] = {}
        self.last_features: dict[str, dict[str, float]] = {}
        self.error_count = 0
        self.processing_stats = defaultdict(int)

        # Event processing queues
        self.input_queue: asyncio.Queue[MarketDataEvent] = asyncio.Queue(
            maxsize=config.buffer_size
        )
        self.output_queue: asyncio.Queue[StreamingFeatureResult] = asyncio.Queue(
            maxsize=config.feature_output_queue_size
        )

        # Control flags
        self._running = False
        self._processing_task: asyncio.Task | None = None

        logger.info(f"Initialized streaming feature processor with config: {config}")

    async def start(self) -> None:
        """Start the streaming feature processor."""
        if self._running:
            logger.warning("Processor already running")
            return

        self._running = True
        self._processing_task = asyncio.create_task(self._process_events())
        logger.info("Started streaming feature processor")

    async def stop(self) -> None:
        """Stop the streaming feature processor."""
        if not self._running:
            return

        self._running = False

        if self._processing_task:
            self._processing_task.cancel()
            try:
                await self._processing_task
            except asyncio.CancelledError:
                pass

        logger.info("Stopped streaming feature processor")

    async def add_event(self, event: MarketDataEvent) -> None:
        """Add market data event for processing.

        Args:
            event: Market data event to process
        """
        try:
            await self.input_queue.put(event)
        except asyncio.QueueFull:
            logger.warning("Input queue full, dropping event")
            self.processing_stats["dropped_events"] += 1

    async def get_features(self) -> StreamingFeatureResult | None:
        """Get computed features from output queue.

        Returns:
            StreamingFeatureResult or None if queue is empty
        """
        try:
            return await asyncio.wait_for(self.output_queue.get(), timeout=0.1)
        except TimeoutError:
            return None

    async def _process_events(self) -> None:
        """Main event processing loop."""
        logger.info("Starting event processing loop")

        event_batch = []
        last_update = datetime.now(UTC)

        while self._running:
            try:
                # Collect events for batch processing
                if self.config.batch_processing:
                    # Wait for events or timeout
                    try:
                        event = await asyncio.wait_for(
                            self.input_queue.get(),
                            timeout=self.config.update_interval_ms / 1000.0,
                        )
                        event_batch.append(event)

                        # Collect more events up to batch size
                        while (
                            len(event_batch) < self.config.batch_size
                            and not self.input_queue.empty()
                        ):
                            try:
                                event = self.input_queue.get_nowait()
                                event_batch.append(event)
                            except asyncio.QueueEmpty:
                                break

                    except TimeoutError:
                        # No events received, continue with existing batch
                        pass

                    # Process batch if we have events or it's time for update
                    now = datetime.now(UTC)
                    time_since_update = (now - last_update).total_seconds() * 1000

                    if (
                        event_batch
                        or time_since_update >= self.config.update_interval_ms
                    ):
                        await self._process_event_batch(event_batch)
                        event_batch = []
                        last_update = now

                else:
                    # Process events individually
                    event = await self.input_queue.get()
                    await self._process_event_batch([event])

            except Exception as e:
                logger.error(f"Error in event processing loop: {e}")
                self.error_count += 1

                if self.error_count >= self.config.error_threshold_count:
                    logger.error("Too many errors, stopping processor")
                    break

    async def _process_event_batch(self, events: list[MarketDataEvent]) -> None:
        """Process a batch of market data events.

        Args:
            events: List of events to process
        """
        if not events:
            return

        start_time = datetime.now(UTC)

        try:
            # Group events by symbol
            events_by_symbol = defaultdict(list)
            for event in events:
                events_by_symbol[event.symbol].append(event)

            # Process each symbol
            for symbol, symbol_events in events_by_symbol.items():
                await self._process_symbol_events(symbol, symbol_events)

            # Update processing stats
            self.processing_stats["batches_processed"] += 1
            self.processing_stats["events_processed"] += len(events)

            # Check computation time
            computation_time = (datetime.now(UTC) - start_time).total_seconds() * 1000
            if computation_time > self.config.max_computation_time_ms:
                logger.warning(
                    f"Batch processing took {computation_time:.1f}ms "
                    f"(limit: {self.config.max_computation_time_ms}ms)"
                )

        except Exception as e:
            logger.error(f"Error processing event batch: {e}")
            self.error_count += 1

    async def _process_symbol_events(
        self, symbol: str, events: list[MarketDataEvent]
    ) -> None:
        """Process events for a specific symbol.

        Args:
            symbol: Trading symbol
            events: Events for this symbol
        """
        # Ensure buffer exists for symbol
        if symbol not in self.buffers:
            self.buffers[symbol] = StreamingBuffer(
                max_size=self.config.max_history_items
            )

        buffer = self.buffers[symbol]
        latest_orderbook = None
        trade_count = 0

        # Update buffer with new events
        for event in events:
            if isinstance(event, TradeEvent):
                buffer.add_trade(event.trade)
                trade_count += 1
            elif isinstance(event, OrderBookSnapshotEvent):
                buffer.add_orderbook(event.order_book)
                latest_orderbook = event.order_book

        # Get most recent order book (from events or buffer)
        if latest_orderbook is None:
            latest_orderbook = buffer.get_latest_orderbook()

        if latest_orderbook is None:
            logger.debug(f"No order book available for {symbol}")
            return

        # Add data to feature pipeline
        for event in events:
            if isinstance(event, TradeEvent):
                self.feature_pipeline.add_trade(event.trade)
            elif isinstance(event, OrderBookSnapshotEvent):
                self.feature_pipeline.add_orderbook(event.order_book)

        # Compute features
        start_time = datetime.now(UTC)

        try:
            if self.config.parallel_computation:
                # Compute features in parallel (placeholder for future implementation)
                features = await self._compute_features_parallel(latest_orderbook)
            else:
                features = self._compute_features_sequential(latest_orderbook)

            computation_time = (datetime.now(UTC) - start_time).total_seconds() * 1000

            # Check if features have changed significantly
            if self.config.only_changed_features:
                if not self._features_changed(symbol, features):
                    return

            # Store features for change detection
            self.last_features[symbol] = features.copy()

            # Create result
            result = StreamingFeatureResult(
                symbol=symbol,
                timestamp=datetime.now(UTC),
                features=features,
                computation_time_ms=computation_time,
                event_count=len(events),
                orderbook_age_ms=int(
                    (datetime.now(UTC) - latest_orderbook.timestamp).total_seconds()
                    * 1000
                ),
                trade_count_window=trade_count,
                feature_quality_score=self._calculate_feature_quality(features),
            )

            # Queue result for output
            try:
                await self.output_queue.put(result)
            except asyncio.QueueFull:
                logger.warning(f"Output queue full for {symbol}")
                self.processing_stats["dropped_results"] += 1

        except Exception as e:
            logger.error(f"Error computing features for {symbol}: {e}")
            self.error_count += 1

    def _compute_features_sequential(self, orderbook: OrderBook) -> dict[str, float]:
        """Compute features sequentially.

        Args:
            orderbook: Order book for feature computation

        Returns:
            Dictionary of computed features
        """
        return self.feature_pipeline.calculate_all_features(orderbook)

    async def _compute_features_parallel(
        self, orderbook: OrderBook
    ) -> dict[str, float]:
        """Compute features in parallel (placeholder).

        Args:
            orderbook: Order book for feature computation

        Returns:
            Dictionary of computed features
        """
        # For now, just call sequential version
        # Future implementation could use asyncio.gather for parallel computation
        return self._compute_features_sequential(orderbook)

    def _features_changed(self, symbol: str, new_features: dict[str, float]) -> bool:
        """Check if features have changed significantly.

        Args:
            symbol: Trading symbol
            new_features: New feature values

        Returns:
            True if features changed significantly
        """
        if symbol not in self.last_features:
            return True

        old_features = self.last_features[symbol]
        threshold = self.config.feature_change_threshold

        for key, new_value in new_features.items():
            old_value = old_features.get(key, 0.0)

            # Check absolute change
            if abs(new_value - old_value) > threshold:
                return True

            # Check relative change for non-zero values
            if old_value != 0 and abs((new_value - old_value) / old_value) > threshold:
                return True

        return False

    def _calculate_feature_quality(self, features: dict[str, float]) -> float:
        """Calculate quality score for computed features.

        Args:
            features: Computed features

        Returns:
            Quality score between 0 and 1
        """
        if not features:
            return 0.0

        # Simple quality metrics
        valid_count = sum(
            1 for v in features.values() if not pd.isna(v) and pd.isfinite(v)
        )
        completeness = valid_count / len(features)

        # Check for extreme values (possible errors)
        extreme_count = sum(
            1 for v in features.values() if pd.isfinite(v) and abs(v) > 1000
        )
        stability = 1.0 - (extreme_count / len(features))

        return (completeness + stability) / 2

    def get_processing_stats(self) -> dict[str, Any]:
        """Get processing statistics.

        Returns:
            Dictionary with processing statistics
        """
        return {
            "running": self._running,
            "error_count": self.error_count,
            "symbol_count": len(self.buffers),
            "input_queue_size": self.input_queue.qsize(),
            "output_queue_size": self.output_queue.qsize(),
            **dict(self.processing_stats),
        }

    def clear_history(self, symbol: str | None = None) -> None:
        """Clear history for specific symbol or all symbols.

        Args:
            symbol: Symbol to clear (None for all)
        """
        if symbol:
            if symbol in self.buffers:
                del self.buffers[symbol]
            if symbol in self.last_features:
                del self.last_features[symbol]
        else:
            self.buffers.clear()
            self.last_features.clear()
            self.feature_pipeline.clear_all_history()

        logger.info(
            f"Cleared history for {'all symbols' if symbol is None else symbol}"
        )


async def create_streaming_processor_from_config(
    config_dict: dict[str, Any],
) -> StreamingFeatureProcessor:
    """Create streaming processor from configuration dictionary.

    Args:
        config_dict: Configuration dictionary

    Returns:
        Configured streaming feature processor
    """
    config = StreamingFeatureConfig(**config_dict)
    processor = StreamingFeatureProcessor(config)
    await processor.start()
    return processor
