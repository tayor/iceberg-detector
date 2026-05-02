"""Order book state management and processing.

This module provides classes for maintaining order book state, processing
market data events, and providing efficient access to order book data.
"""

import bisect
from collections import defaultdict
from datetime import datetime
from decimal import Decimal

from .events import (
    EventProcessor,
    OrderAddEvent,
    OrderBookSnapshotEvent,
    OrderBookUpdateEvent,
    OrderCancelEvent,
    OrderUpdateEvent,
    TradeEvent,
)
from .models import (
    Order,
    OrderBook,
    OrderSide,
    OrderStatus,
    PriceLevel,
)


class OrderBookManager(EventProcessor):
    """Manages order book state with efficient updates and queries.

    Maintains a live order book state by processing market data events
    and provides methods for efficient querying of order book data.
    """

    def __init__(self, symbol: str, exchange: str):
        """Initialize order book manager.

        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            exchange: Exchange name
        """
        super().__init__()
        self.symbol = symbol
        self.exchange = exchange
        self._order_book = OrderBook(
            symbol=symbol, exchange=exchange, timestamp=datetime.utcnow()
        )

        # Internal tracking structures
        self._orders: dict[str, Order] = {}  # order_id -> Order
        self._price_to_orders: dict[tuple[str, Decimal], set[str]] = defaultdict(set)
        self._sequence_number = 0
        self._last_update_time: datetime | None = None

    @property
    def order_book(self) -> OrderBook:
        """Get current order book snapshot."""
        return self._order_book

    @property
    def last_update_time(self) -> datetime | None:
        """Get timestamp of last update."""
        return self._last_update_time

    @property
    def sequence_number(self) -> int:
        """Get current sequence number."""
        return self._sequence_number

    def get_order(self, order_id: str) -> Order | None:
        """Get order by ID."""
        return self._orders.get(order_id)

    def get_orders_at_price(self, side: str, price: Decimal) -> set[str]:
        """Get order IDs at specific price level."""
        side_key = (side, price)
        return self._price_to_orders.get(side_key, set())

    def get_price_levels(
        self, side: OrderSide, max_levels: int = 10
    ) -> list[PriceLevel]:
        """Get top price levels for a side."""
        if side == OrderSide.BUY:
            return self._order_book.bids.levels[:max_levels]
        else:
            return self._order_book.asks.levels[:max_levels]

    def _process_order_book_update(self, event: OrderBookUpdateEvent) -> None:
        """Process order book level update."""
        side = (
            self._order_book.bids
            if event.side == OrderSide.BUY
            else self._order_book.asks
        )

        if event.is_removal:
            # Remove price level
            side.remove_level(event.price)
        else:
            # Add or update price level
            side.add_level(event.price, event.size, event.order_count)

        self._update_metadata(event.timestamp, event.sequence_number)

    def _process_order_book_snapshot(self, event: OrderBookSnapshotEvent) -> None:
        """Process complete order book snapshot."""
        # Replace entire order book
        self._order_book = OrderBook(
            symbol=event.symbol,
            exchange=event.exchange,
            timestamp=event.timestamp,
            bids=event.order_book.bids,
            asks=event.order_book.asks,
            sequence_number=event.sequence_number,
        )

        # Clear internal tracking (will be rebuilt from subsequent events)
        self._orders.clear()
        self._price_to_orders.clear()

        self._update_metadata(event.timestamp, event.sequence_number)

    def _process_trade(self, event: TradeEvent) -> None:
        """Process trade execution."""
        # Update internal state based on trade
        # This might affect order fills and removals
        trade = event.trade

        # Try to update related orders if we have them tracked
        if trade.buyer_order_id and trade.buyer_order_id in self._orders:
            self._update_order_fill(trade.buyer_order_id, trade.size)

        if trade.seller_order_id and trade.seller_order_id in self._orders:
            self._update_order_fill(trade.seller_order_id, trade.size)

        self._update_metadata(event.timestamp, event.sequence_number)

    def _process_order_update(self, event: OrderUpdateEvent) -> None:
        """Process order lifecycle update."""
        order = event.order
        self._orders[order.order_id] = order

        # Update price level tracking
        side_key = (order.side.value, order.price)
        self._price_to_orders[side_key].add(order.order_id)

        # If order is cancelled or fully filled, clean up
        if order.status in [OrderStatus.CANCELLED, OrderStatus.FILLED]:
            self._remove_order_tracking(order.order_id)

        self._update_metadata(event.timestamp, event.sequence_number)

    def _process_order_cancel(self, event: OrderCancelEvent) -> None:
        """Process order cancellation."""
        order_id = event.order_id

        # Remove from tracking
        self._remove_order_tracking(order_id)

        # Update order book levels
        side = (
            self._order_book.bids
            if event.side == OrderSide.BUY
            else self._order_book.asks
        )
        level = side.get_level(event.price)

        if level:
            new_order_count = max(0, level.order_count - 1)
            new_size = max(Decimal("0"), level.size - event.remaining_size)

            if new_size == 0 or new_order_count == 0:
                side.remove_level(event.price)
            else:
                side.add_level(event.price, new_size, new_order_count)

        self._update_metadata(event.timestamp, event.sequence_number)

    def _process_order_add(self, event: OrderAddEvent) -> None:
        """Process new order addition."""
        order = event.order
        self._orders[order.order_id] = order

        # Update price level tracking
        side_key = (order.side.value, order.price)
        self._price_to_orders[side_key].add(order.order_id)

        # Update order book levels
        side = (
            self._order_book.bids
            if order.side == OrderSide.BUY
            else self._order_book.asks
        )
        level = side.get_level(order.price)

        if level:
            # Update existing level
            new_size = level.size + order.size
            new_order_count = level.order_count + 1
            side.add_level(order.price, new_size, new_order_count)
        else:
            # Add new level
            side.add_level(order.price, order.size, 1)

        self._update_metadata(event.timestamp, event.sequence_number)

    def _update_order_fill(self, order_id: str, fill_size: Decimal) -> None:
        """Update order with fill information."""
        if order_id not in self._orders:
            return

        order = self._orders[order_id]
        new_filled_size = order.filled_size + fill_size

        # Create updated order
        updated_order = order.model_copy(
            update={
                "filled_size": new_filled_size,
                "status": (
                    OrderStatus.FILLED
                    if new_filled_size >= order.size
                    else OrderStatus.PARTIALLY_FILLED
                ),
            }
        )

        self._orders[order_id] = updated_order

        # If fully filled, remove tracking
        if updated_order.is_fully_filled:
            self._remove_order_tracking(order_id)

            # Update order book level
            side = (
                self._order_book.bids
                if order.side == OrderSide.BUY
                else self._order_book.asks
            )
            level = side.get_level(order.price)

            if level:
                new_order_count = max(0, level.order_count - 1)
                new_size = max(Decimal("0"), level.size - order.remaining_size)

                if new_size == 0 or new_order_count == 0:
                    side.remove_level(order.price)
                else:
                    side.add_level(order.price, new_size, new_order_count)

    def _remove_order_tracking(self, order_id: str) -> None:
        """Remove order from internal tracking structures."""
        if order_id in self._orders:
            order = self._orders[order_id]
            side_key = (order.side.value, order.price)
            self._price_to_orders[side_key].discard(order_id)

            # Clean up empty price level tracking
            if not self._price_to_orders[side_key]:
                del self._price_to_orders[side_key]

            del self._orders[order_id]

    def _update_metadata(
        self, timestamp: datetime, sequence_number: int | None = None
    ) -> None:
        """Update order book metadata."""
        self._order_book.timestamp = timestamp
        self._last_update_time = timestamp

        if sequence_number is not None:
            self._sequence_number = sequence_number
            self._order_book.sequence_number = sequence_number
        else:
            self._sequence_number += 1
            self._order_book.sequence_number = self._sequence_number

    def get_market_depth(self, levels: int = 10) -> dict:
        """Get market depth information."""
        return self._order_book.get_depth(levels)

    def get_spread_info(self) -> dict[str, str | None]:
        """Get spread and mid-price information."""
        return {
            "bid": (
                str(self._order_book.bid_price) if self._order_book.bid_price else None
            ),
            "ask": (
                str(self._order_book.ask_price) if self._order_book.ask_price else None
            ),
            "spread": str(self._order_book.spread) if self._order_book.spread else None,
            "mid": (
                str(self._order_book.mid_price) if self._order_book.mid_price else None
            ),
        }

    def get_volume_at_price_range(
        self, min_price: Decimal, max_price: Decimal, side: OrderSide
    ) -> Decimal:
        """Get total volume within price range."""
        total_volume = Decimal("0")
        levels = (
            self._order_book.bids.levels
            if side == OrderSide.BUY
            else self._order_book.asks.levels
        )

        for level in levels:
            if min_price <= level.price <= max_price:
                total_volume += level.size

        return total_volume

    def get_order_book_imbalance(self, levels: int = 5) -> float:
        """Calculate order book imbalance ratio.

        Returns ratio of bid volume to total volume in top N levels.
        """
        bid_volume = sum(level.size for level in self._order_book.bids.levels[:levels])
        ask_volume = sum(level.size for level in self._order_book.asks.levels[:levels])

        total_volume = bid_volume + ask_volume
        if total_volume == 0:
            return 0.5  # Neutral if no volume

        return float(bid_volume / total_volume)

    def clear(self) -> None:
        """Clear all order book data."""
        self._order_book = OrderBook(
            symbol=self.symbol, exchange=self.exchange, timestamp=datetime.utcnow()
        )
        self._orders.clear()
        self._price_to_orders.clear()
        self._sequence_number = 0
        self._last_update_time = None


class OrderBookHistory:
    """Maintains historical snapshots of order book states.

    Useful for backtesting and analyzing order book patterns over time.
    """

    def __init__(self, max_snapshots: int = 1000):
        """Initialize order book history.

        Args:
            max_snapshots: Maximum number of snapshots to keep in memory
        """
        self.max_snapshots = max_snapshots
        self._snapshots: list[tuple[datetime, OrderBook]] = []

    def add_snapshot(self, order_book: OrderBook) -> None:
        """Add order book snapshot to history."""
        snapshot = (order_book.timestamp, order_book.model_copy(deep=True))

        # Insert in chronological order
        bisect.insort(self._snapshots, snapshot, key=lambda x: x[0])

        # Maintain max snapshots limit
        if len(self._snapshots) > self.max_snapshots:
            self._snapshots.pop(0)  # Remove oldest

    def get_snapshot_at_time(self, timestamp: datetime) -> OrderBook | None:
        """Get order book snapshot at or before specified time."""
        if not self._snapshots:
            return None

        # Find the latest snapshot before or at the timestamp
        idx = bisect.bisect_right([s[0] for s in self._snapshots], timestamp)
        if idx == 0:
            return None

        return self._snapshots[idx - 1][1]

    def get_snapshots_in_range(
        self, start_time: datetime, end_time: datetime
    ) -> list[OrderBook]:
        """Get all snapshots within time range."""
        result = []
        for timestamp, order_book in self._snapshots:
            if start_time <= timestamp <= end_time:
                result.append(order_book)
        return result

    def get_latest_snapshot(self) -> OrderBook | None:
        """Get the most recent snapshot."""
        return self._snapshots[-1][1] if self._snapshots else None

    def clear(self) -> None:
        """Clear all historical data."""
        self._snapshots.clear()

    @property
    def snapshot_count(self) -> int:
        """Get number of snapshots in history."""
        return len(self._snapshots)
