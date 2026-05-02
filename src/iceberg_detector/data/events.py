"""Market data event types for order book processing.

This module defines event types that represent various market data updates
and changes to the order book state. Events are used for both real-time
processing and historical data replay.
"""

from abc import ABC, abstractmethod
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .models import Order, OrderBook, OrderSide, Trade


class EventType(str, Enum):
    """Market data event type enumeration."""

    ORDER_BOOK_UPDATE = "order_book_update"
    ORDER_BOOK_SNAPSHOT = "order_book_snapshot"
    TRADE = "trade"
    ORDER_UPDATE = "order_update"
    ORDER_CANCEL = "order_cancel"
    ORDER_ADD = "order_add"
    HEARTBEAT = "heartbeat"
    CONNECTION_STATUS = "connection_status"


class OrderAction(str, Enum):
    """Order action enumeration for order updates."""

    ADD = "add"
    UPDATE = "update"
    CANCEL = "cancel"
    FILL = "fill"
    PARTIAL_FILL = "partial_fill"


class ConnectionStatus(str, Enum):
    """Connection status enumeration."""

    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    RECONNECTING = "reconnecting"
    ERROR = "error"


class BaseEvent(BaseModel, ABC):
    """Base class for all market data events.

    Provides common fields and validation logic shared across all event types.
    """

    model_config = ConfigDict(
        frozen=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        arbitrary_types_allowed=True,
    )

    event_type: EventType = Field(..., description="Type of market data event")
    symbol: str = Field(..., description="Trading symbol")
    exchange: str = Field(..., description="Exchange name")
    timestamp: datetime = Field(..., description="Event timestamp (UTC)")
    sequence_number: int | None = Field(
        None, description="Sequence number for ordering"
    )

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: datetime) -> datetime:
        """Ensure timestamp is timezone-aware and in UTC."""
        if v.tzinfo is None:
            v = v.replace(tzinfo=UTC)
        elif v.tzinfo != UTC:
            v = v.astimezone(UTC)
        return v

    @abstractmethod
    def get_event_data(self) -> dict[str, Any]:
        """Get event-specific data as dictionary."""
        pass


class OrderBookUpdateEvent(BaseEvent):
    """Event representing an incremental order book update.

    Used when individual price levels are added, updated, or removed.
    """

    event_type: EventType = Field(default=EventType.ORDER_BOOK_UPDATE, frozen=True)
    side: OrderSide = Field(..., description="Order book side")
    price: Decimal = Field(..., gt=0, description="Price level")
    size: Decimal = Field(..., ge=0, description="New size at price level (0 = remove)")
    order_count: int = Field(default=1, ge=0, description="Number of orders at level")

    def get_event_data(self) -> dict[str, Any]:
        """Get order book update data."""
        return {
            "side": self.side,
            "price": str(self.price),
            "size": str(self.size),
            "order_count": self.order_count,
        }

    @property
    def is_removal(self) -> bool:
        """Check if this update removes a price level."""
        return self.size == 0


class OrderBookSnapshotEvent(BaseEvent):
    """Event representing a complete order book snapshot.

    Contains the full order book state at a specific point in time.
    """

    event_type: EventType = Field(default=EventType.ORDER_BOOK_SNAPSHOT, frozen=True)
    order_book: OrderBook = Field(..., description="Complete order book snapshot")

    def get_event_data(self) -> dict[str, Any]:
        """Get order book snapshot data."""
        return {
            "order_book": self.order_book.model_dump(),
            "bid_price": (
                str(self.order_book.bid_price) if self.order_book.bid_price else None
            ),
            "ask_price": (
                str(self.order_book.ask_price) if self.order_book.ask_price else None
            ),
            "spread": str(self.order_book.spread) if self.order_book.spread else None,
            "mid_price": (
                str(self.order_book.mid_price) if self.order_book.mid_price else None
            ),
        }


class TradeEvent(BaseEvent):
    """Event representing a completed trade execution."""

    event_type: EventType = Field(default=EventType.TRADE, frozen=True)
    trade: Trade = Field(..., description="Trade execution data")

    def get_event_data(self) -> dict[str, Any]:
        """Get trade event data."""
        return {
            "trade_id": self.trade.trade_id,
            "price": str(self.trade.price),
            "size": str(self.trade.size),
            "side": self.trade.side,
            "notional": str(self.trade.notional_value),
            "buyer_order_id": self.trade.buyer_order_id,
            "seller_order_id": self.trade.seller_order_id,
        }


class OrderUpdateEvent(BaseEvent):
    """Event representing an order lifecycle update."""

    event_type: EventType = Field(default=EventType.ORDER_UPDATE, frozen=True)
    order: Order = Field(..., description="Order data")
    action: OrderAction = Field(..., description="Order action")
    previous_size: Decimal | None = Field(None, description="Previous order size")

    def get_event_data(self) -> dict[str, Any]:
        """Get order update event data."""
        return {
            "order_id": self.order.order_id,
            "action": self.action,
            "side": self.order.side,
            "price": str(self.order.price),
            "size": str(self.order.size),
            "filled_size": str(self.order.filled_size),
            "remaining_size": str(self.order.remaining_size),
            "status": self.order.status,
            "previous_size": str(self.previous_size) if self.previous_size else None,
        }


class OrderCancelEvent(BaseEvent):
    """Event representing an order cancellation."""

    event_type: EventType = Field(default=EventType.ORDER_CANCEL, frozen=True)
    order_id: str = Field(..., description="Cancelled order ID")
    side: OrderSide = Field(..., description="Order side")
    price: Decimal = Field(..., gt=0, description="Order price")
    remaining_size: Decimal = Field(..., ge=0, description="Remaining unfilled size")
    reason: str | None = Field(None, description="Cancellation reason")

    def get_event_data(self) -> dict[str, Any]:
        """Get order cancel event data."""
        return {
            "order_id": self.order_id,
            "side": self.side,
            "price": str(self.price),
            "remaining_size": str(self.remaining_size),
            "reason": self.reason,
        }


class OrderAddEvent(BaseEvent):
    """Event representing a new order being added to the book."""

    event_type: EventType = Field(default=EventType.ORDER_ADD, frozen=True)
    order: Order = Field(..., description="New order data")

    def get_event_data(self) -> dict[str, Any]:
        """Get order add event data."""
        return {
            "order_id": self.order.order_id,
            "side": self.order.side,
            "price": str(self.order.price),
            "size": str(self.order.size),
            "order_type": self.order.order_type,
        }


class HeartbeatEvent(BaseEvent):
    """Event representing a system heartbeat/keepalive message."""

    event_type: EventType = Field(default=EventType.HEARTBEAT, frozen=True)

    def get_event_data(self) -> dict[str, Any]:
        """Get heartbeat event data."""
        return {"heartbeat": True}


class ConnectionStatusEvent(BaseEvent):
    """Event representing connection status changes."""

    event_type: EventType = Field(default=EventType.CONNECTION_STATUS, frozen=True)
    status: ConnectionStatus = Field(..., description="Connection status")
    message: str | None = Field(None, description="Status message")
    error_code: str | None = Field(None, description="Error code if applicable")

    def get_event_data(self) -> dict[str, Any]:
        """Get connection status event data."""
        return {
            "status": self.status,
            "message": self.message,
            "error_code": self.error_code,
        }


# Union type for all event types
MarketDataEvent = Union[
    OrderBookUpdateEvent,
    OrderBookSnapshotEvent,
    TradeEvent,
    OrderUpdateEvent,
    OrderCancelEvent,
    OrderAddEvent,
    HeartbeatEvent,
    ConnectionStatusEvent,
]


class EventProcessor(BaseModel):
    """Base class for processing market data events.

    Provides a framework for handling different event types with
    type-specific processing logic.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def process_event(self, event: MarketDataEvent) -> Any:
        """Process a market data event based on its type."""
        processor_map = {
            EventType.ORDER_BOOK_UPDATE: self._process_order_book_update,
            EventType.ORDER_BOOK_SNAPSHOT: self._process_order_book_snapshot,
            EventType.TRADE: self._process_trade,
            EventType.ORDER_UPDATE: self._process_order_update,
            EventType.ORDER_CANCEL: self._process_order_cancel,
            EventType.ORDER_ADD: self._process_order_add,
            EventType.HEARTBEAT: self._process_heartbeat,
            EventType.CONNECTION_STATUS: self._process_connection_status,
        }

        processor = processor_map.get(event.event_type)
        if processor:
            return processor(event)
        else:
            raise ValueError(f"Unknown event type: {event.event_type}")

    def _process_order_book_update(self, event: OrderBookUpdateEvent) -> Any:
        """Process order book update event. Override in subclasses."""
        pass

    def _process_order_book_snapshot(self, event: OrderBookSnapshotEvent) -> Any:
        """Process order book snapshot event. Override in subclasses."""
        pass

    def _process_trade(self, event: TradeEvent) -> Any:
        """Process trade event. Override in subclasses."""
        pass

    def _process_order_update(self, event: OrderUpdateEvent) -> Any:
        """Process order update event. Override in subclasses."""
        pass

    def _process_order_cancel(self, event: OrderCancelEvent) -> Any:
        """Process order cancel event. Override in subclasses."""
        pass

    def _process_order_add(self, event: OrderAddEvent) -> Any:
        """Process order add event. Override in subclasses."""
        pass

    def _process_heartbeat(self, event: HeartbeatEvent) -> Any:
        """Process heartbeat event. Override in subclasses."""
        pass

    def _process_connection_status(self, event: ConnectionStatusEvent) -> Any:
        """Process connection status event. Override in subclasses."""
        pass
