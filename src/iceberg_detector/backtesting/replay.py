"""Historical data replay engine for backtesting.

This module implements efficient historical data replay with configurable
batching, streaming, and time window management for backtesting scenarios.
"""

import logging
from collections.abc import Generator
from datetime import datetime, timedelta
from typing import Any

from ..data.ingestion import DataIngestionInterface
from ..data.models import OrderBook, Trade

logger = logging.getLogger(__name__)


class HistoricalDataReplay:
    """Historical data replay engine for backtesting workflows."""

    def __init__(self, data_source: DataIngestionInterface):
        """Initialize historical data replay engine.

        Args:
            data_source: Data source interface for historical data
        """
        self.data_source = data_source
        self.current_position: datetime | None = None
        self.replay_statistics = {
            "total_orderbooks": 0,
            "total_trades": 0,
            "time_gaps": [],
            "data_errors": 0,
        }

        logger.info("Initialized HistoricalDataReplay engine")

    def replay_data(
        self,
        symbol: str,
        exchange: str,
        start_time: datetime,
        end_time: datetime,
        batch_size: int = 1000,
        feature_window_seconds: int = 60,
        trade_history_seconds: int = 300,
    ) -> Generator[tuple[OrderBook, list[Trade]], None, None]:
        """Replay historical data with configurable parameters.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Replay start time
            end_time: Replay end time
            batch_size: Number of order books per batch
            feature_window_seconds: Time window for feature computation
            trade_history_seconds: Time window for trade history

        Yields:
            Tuples of (OrderBook, List[Trade]) for each time point
        """
        logger.info(f"Starting data replay for {symbol} on {exchange}")
        logger.info(f"Time range: {start_time} to {end_time}")

        self.current_position = start_time
        trade_buffer = []
        orderbook_count = 0

        try:
            # Get historical data stream
            for orderbook_batch in self._get_orderbook_stream(
                symbol, exchange, start_time, end_time, batch_size
            ):
                for orderbook in orderbook_batch:
                    try:
                        # Update position
                        self.current_position = orderbook.timestamp

                        # Get relevant trades for this timepoint
                        relevant_trades = self._get_relevant_trades(
                            symbol,
                            exchange,
                            orderbook.timestamp,
                            trade_history_seconds,
                            trade_buffer,
                        )

                        # Update statistics
                        self.replay_statistics["total_orderbooks"] += 1
                        orderbook_count += 1

                        # Yield data point
                        yield orderbook, relevant_trades

                        # Progress logging
                        if orderbook_count % 5000 == 0:
                            progress = (
                                (orderbook.timestamp - start_time)
                                / (end_time - start_time)
                                * 100
                            )
                            logger.info(
                                f"Replay progress: {progress:.1f}% ({orderbook_count} order books)"
                            )

                    except Exception as e:
                        logger.warning(
                            f"Error processing orderbook at {orderbook.timestamp}: {e}"
                        )
                        self.replay_statistics["data_errors"] += 1
                        continue

        except Exception as e:
            logger.error(f"Data replay failed: {e}")
            raise

        logger.info(f"Replay completed: {orderbook_count} order books processed")

    def _get_orderbook_stream(
        self,
        symbol: str,
        exchange: str,
        start_time: datetime,
        end_time: datetime,
        batch_size: int,
    ) -> Generator[list[OrderBook], None, None]:
        """Get streaming order book data in batches.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Start time
            end_time: End time
            batch_size: Batch size for processing

        Yields:
            Batches of order books
        """
        current_time = start_time

        while current_time < end_time:
            # Calculate batch end time
            batch_end = min(current_time + timedelta(hours=1), end_time)

            try:
                # Get order books for this time window
                orderbooks = self.data_source.get_historical_orderbooks(
                    symbol=symbol,
                    exchange=exchange,
                    start_time=current_time,
                    end_time=batch_end,
                    limit=batch_size,
                )

                if not orderbooks:
                    logger.warning(
                        f"No order book data for {current_time} to {batch_end}"
                    )
                    current_time = batch_end
                    continue

                try:
                    normalized_orderbooks = list(orderbooks)
                except TypeError:
                    logger.warning(
                        "Ignoring non-iterable order book batch for %s to %s",
                        current_time,
                        batch_end,
                    )
                    current_time = batch_end
                    continue

                normalized_orderbooks = [
                    orderbook
                    for orderbook in normalized_orderbooks
                    if hasattr(orderbook, "timestamp")
                ]

                if normalized_orderbooks:
                    # Sort by timestamp to ensure chronological order
                    normalized_orderbooks.sort(key=lambda ob: ob.timestamp)
                    yield normalized_orderbooks
                else:
                    logger.warning(
                        f"No valid order book data for {current_time} to {batch_end}"
                    )

            except Exception as e:
                logger.error(f"Failed to fetch order books for {current_time}: {e}")
                # Continue with next batch

            current_time = batch_end

    def _get_relevant_trades(
        self,
        symbol: str,
        exchange: str,
        current_time: datetime,
        window_seconds: int,
        trade_buffer: list[Trade],
    ) -> list[Trade]:
        """Get trades relevant to current time point.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            current_time: Current replay time
            window_seconds: Time window for trades
            trade_buffer: Buffer of recent trades

        Returns:
            List of relevant trades
        """
        window_start = current_time - timedelta(seconds=window_seconds)

        # Remove old trades from buffer
        trade_buffer[:] = [
            trade for trade in trade_buffer if trade.timestamp >= window_start
        ]

        # Fetch new trades if buffer is insufficient
        if not trade_buffer or trade_buffer[-1].timestamp < current_time - timedelta(
            seconds=30
        ):
            try:
                new_trades = self.data_source.get_historical_trades(
                    symbol=symbol,
                    exchange=exchange,
                    start_time=max(
                        window_start,
                        trade_buffer[-1].timestamp if trade_buffer else window_start,
                    ),
                    end_time=current_time + timedelta(seconds=10),
                    limit=1000,
                )

                if new_trades:
                    try:
                        normalized_trades = list(new_trades)
                    except TypeError:
                        logger.warning(
                            "Ignoring non-iterable trade batch for %s",
                            current_time,
                        )
                        normalized_trades = []

                    normalized_trades = [
                        trade
                        for trade in normalized_trades
                        if hasattr(trade, "timestamp") and hasattr(trade, "trade_id")
                    ]

                    # Add new trades to buffer, avoiding duplicates
                    existing_ids = {trade.trade_id for trade in trade_buffer}
                    for trade in normalized_trades:
                        if trade.trade_id not in existing_ids:
                            trade_buffer.append(trade)

                    # Sort buffer by timestamp
                    trade_buffer.sort(key=lambda t: t.timestamp)

                    # Update statistics
                    self.replay_statistics["total_trades"] += len(normalized_trades)

            except Exception as e:
                logger.warning(f"Failed to fetch trades for {current_time}: {e}")

        # Return relevant trades
        return [
            trade
            for trade in trade_buffer
            if window_start <= trade.timestamp <= current_time
        ]

    def get_replay_statistics(self) -> dict[str, Any]:
        """Get replay execution statistics.

        Returns:
            Statistics about the replay process
        """
        stats = self.replay_statistics.copy()

        if self.current_position:
            stats["current_position"] = self.current_position.isoformat()

        if stats["time_gaps"]:
            import statistics

            stats["avg_time_gap_seconds"] = statistics.mean(stats["time_gaps"])
            stats["max_time_gap_seconds"] = max(stats["time_gaps"])
            stats["min_time_gap_seconds"] = min(stats["time_gaps"])

        return stats

    def reset_statistics(self) -> None:
        """Reset replay statistics."""
        self.replay_statistics = {
            "total_orderbooks": 0,
            "total_trades": 0,
            "time_gaps": [],
            "data_errors": 0,
        }
        self.current_position = None


class DataQualityValidator:
    """Validates data quality during historical replay."""

    def __init__(self):
        """Initialize data quality validator."""
        self.quality_stats = {
            "valid_orderbooks": 0,
            "invalid_orderbooks": 0,
            "empty_orderbooks": 0,
            "wide_spread_count": 0,
            "crossed_book_count": 0,
            "timestamp_gaps": [],
            "missing_data_periods": [],
        }

    def validate_orderbook(self, orderbook: OrderBook) -> bool:
        """Validate order book data quality.

        Args:
            orderbook: Order book to validate

        Returns:
            True if order book passes quality checks
        """
        try:
            # Check for empty order book
            if not orderbook.bids.levels and not orderbook.asks.levels:
                self.quality_stats["empty_orderbooks"] += 1
                return False

            # Check for crossed book (bid >= ask)
            if (
                orderbook.bid_price
                and orderbook.ask_price
                and orderbook.bid_price >= orderbook.ask_price
            ):
                self.quality_stats["crossed_book_count"] += 1
                logger.warning(
                    f"Crossed book detected at {orderbook.timestamp}: "
                    f"bid={orderbook.bid_price}, ask={orderbook.ask_price}"
                )
                return False

            # Check for unreasonably wide spread (>1000 bps)
            if orderbook.spread and orderbook.mid_price:
                spread_bps = (
                    float(orderbook.spread) / float(orderbook.mid_price) * 10000
                )
                if spread_bps > 1000:
                    self.quality_stats["wide_spread_count"] += 1
                    logger.warning(
                        f"Wide spread detected: {spread_bps:.1f} bps at {orderbook.timestamp}"
                    )

            # Check price level ordering
            if not self._validate_price_ordering(orderbook):
                return False

            self.quality_stats["valid_orderbooks"] += 1
            return True

        except Exception as e:
            logger.warning(
                f"Validation error for orderbook at {orderbook.timestamp}: {e}"
            )
            self.quality_stats["invalid_orderbooks"] += 1
            return False

    def _validate_price_ordering(self, orderbook: OrderBook) -> bool:
        """Validate that price levels are properly ordered.

        Args:
            orderbook: Order book to validate

        Returns:
            True if price levels are correctly ordered
        """
        # Check bid ordering (highest to lowest)
        for i in range(len(orderbook.bids.levels) - 1):
            if orderbook.bids.levels[i].price <= orderbook.bids.levels[i + 1].price:
                logger.warning(f"Bid price ordering error at {orderbook.timestamp}")
                return False

        # Check ask ordering (lowest to highest)
        for i in range(len(orderbook.asks.levels) - 1):
            if orderbook.asks.levels[i].price >= orderbook.asks.levels[i + 1].price:
                logger.warning(f"Ask price ordering error at {orderbook.timestamp}")
                return False

        return True

    def validate_trade(self, trade: Trade) -> bool:
        """Validate trade data quality.

        Args:
            trade: Trade to validate

        Returns:
            True if trade passes quality checks
        """
        try:
            # Basic validation
            if trade.price <= 0 or trade.size <= 0:
                return False

            # Check for reasonable price and size ranges
            if float(trade.price) > 1_000_000 or float(trade.size) > 1_000_000:
                logger.warning(
                    f"Unusual trade values: price={trade.price}, size={trade.size}"
                )

            return True

        except Exception as e:
            logger.warning(f"Trade validation error: {e}")
            return False

    def get_quality_report(self) -> dict[str, Any]:
        """Get data quality report.

        Returns:
            Quality statistics and metrics
        """
        total_orderbooks = (
            self.quality_stats["valid_orderbooks"]
            + self.quality_stats["invalid_orderbooks"]
        )

        quality_report = self.quality_stats.copy()

        if total_orderbooks > 0:
            quality_report["validity_rate"] = (
                self.quality_stats["valid_orderbooks"] / total_orderbooks
            )
            quality_report["error_rate"] = (
                self.quality_stats["invalid_orderbooks"] / total_orderbooks
            )

        return quality_report
