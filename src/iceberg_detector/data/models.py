"""Core data models for limit order book (LOB) data.

This module defines the fundamental data structures used throughout the system
for representing orders, trades, and order book state. All models use Pydantic
for data validation and serialization.
"""

from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class OrderSide(str, Enum):
    """Order side enumeration."""

    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    """Order type enumeration."""

    LIMIT = "limit"
    MARKET = "market"


class TradeType(str, Enum):
    """Trade type enumeration."""

    BUY = "buy"
    SELL = "sell"


class OrderStatus(str, Enum):
    """Order status enumeration."""

    ACTIVE = "active"
    FILLED = "filled"
    CANCELLED = "cancelled"
    PARTIALLY_FILLED = "partially_filled"


class Order(BaseModel):
    """Represents a single order in the limit order book.

    This model captures all essential information about an order including
    its identifier, side, size, price, and timing information.
    """

    model_config = ConfigDict(
        frozen=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        arbitrary_types_allowed=True,
    )

    order_id: str = Field(..., description="Unique order identifier")
    symbol: str = Field(..., description="Trading symbol (e.g., 'BTCUSDT')")
    side: OrderSide = Field(..., description="Order side (buy/sell)")
    order_type: OrderType = Field(default=OrderType.LIMIT, description="Order type")
    price: Decimal = Field(..., gt=0, description="Order price")
    size: Decimal = Field(..., gt=0, description="Order size")
    filled_size: Decimal = Field(default=Decimal("0"), ge=0, description="Filled size")
    timestamp: datetime = Field(..., description="Order timestamp (UTC)")
    exchange: str = Field(..., description="Exchange name")
    status: OrderStatus = Field(default=OrderStatus.ACTIVE, description="Order status")

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: datetime) -> datetime:
        """Ensure timestamp is timezone-aware and in UTC."""
        if v.tzinfo is None:
            v = v.replace(tzinfo=UTC)
        elif v.tzinfo != UTC:
            v = v.astimezone(UTC)
        return v

    @field_validator("price", "size", "filled_size")
    @classmethod
    def validate_decimal_precision(cls, v: Decimal) -> Decimal:
        """Ensure decimal values have reasonable precision."""
        if v.as_tuple().exponent < -18:
            raise ValueError("Decimal precision too high (max 18 decimal places)")
        return v

    @property
    def remaining_size(self) -> Decimal:
        """Calculate remaining unfilled order size."""
        return self.size - self.filled_size

    @property
    def is_fully_filled(self) -> bool:
        """Check if order is fully filled."""
        return self.filled_size >= self.size

    @property
    def fill_ratio(self) -> float:
        """Calculate fill ratio (0.0 to 1.0)."""
        return float(self.filled_size / self.size) if self.size > 0 else 0.0


class Trade(BaseModel):
    """Represents a completed trade/execution.

    This model captures trade execution information including price, size,
    and timing details.
    """

    model_config = ConfigDict(
        frozen=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        arbitrary_types_allowed=True,
    )

    trade_id: str = Field(..., description="Unique trade identifier")
    symbol: str = Field(..., description="Trading symbol")
    price: Decimal = Field(..., gt=0, description="Trade execution price")
    size: Decimal = Field(..., gt=0, description="Trade size")
    side: TradeType = Field(..., description="Trade side")
    timestamp: datetime = Field(..., description="Trade timestamp (UTC)")
    exchange: str = Field(..., description="Exchange name")
    buyer_order_id: str | None = Field(None, description="Buyer order ID")
    seller_order_id: str | None = Field(None, description="Seller order ID")

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: datetime) -> datetime:
        """Ensure timestamp is timezone-aware and in UTC."""
        if v.tzinfo is None:
            v = v.replace(tzinfo=UTC)
        elif v.tzinfo != UTC:
            v = v.astimezone(UTC)
        return v

    @property
    def notional_value(self) -> Decimal:
        """Calculate notional value of trade."""
        return self.price * self.size


class PriceLevel(BaseModel):
    """Represents a single price level in the order book.

    Contains aggregated information for all orders at a specific price level.
    """

    model_config = ConfigDict(
        frozen=True,
        validate_assignment=True,
        arbitrary_types_allowed=True,
    )

    price: Decimal = Field(..., gt=0, description="Price level")
    size: Decimal = Field(..., ge=0, description="Total size at this level")
    order_count: int = Field(..., ge=0, description="Number of orders at this level")

    @property
    def is_empty(self) -> bool:
        """Check if price level is empty."""
        return self.size == 0 or self.order_count == 0


class OrderBookSide(BaseModel):
    """Represents one side (bid or ask) of the order book.

    Contains sorted price levels and provides methods for efficient access.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    levels: list[PriceLevel] = Field(default_factory=list, description="Price levels")
    side: OrderSide = Field(..., description="Side (buy/sell)")

    def add_level(self, price: Decimal, size: Decimal, order_count: int = 1) -> None:
        """Add or update a price level."""
        level = PriceLevel(price=price, size=size, order_count=order_count)

        # Find insertion point to maintain sorted order
        insert_idx = 0
        for i, existing_level in enumerate(self.levels):
            if existing_level.price == price:
                # Update existing level
                self.levels[i] = level
                return
            elif (self.side == OrderSide.BUY and existing_level.price < price) or (
                self.side == OrderSide.SELL and existing_level.price > price
            ):
                insert_idx = i
                break
            insert_idx = i + 1

        self.levels.insert(insert_idx, level)

    def remove_level(self, price: Decimal) -> bool:
        """Remove a price level. Returns True if level was found and removed."""
        for i, level in enumerate(self.levels):
            if level.price == price:
                del self.levels[i]
                return True
        return False

    def get_level(self, price: Decimal) -> PriceLevel | None:
        """Get price level by price."""
        for level in self.levels:
            if level.price == price:
                return level
        return None

    @property
    def best_price(self) -> Decimal | None:
        """Get the best price (highest for bids, lowest for asks)."""
        return self.levels[0].price if self.levels else None

    @property
    def total_size(self) -> Decimal:
        """Calculate total size across all levels."""
        return sum(level.size for level in self.levels)

    @property
    def total_orders(self) -> int:
        """Calculate total number of orders across all levels."""
        return sum(level.order_count for level in self.levels)


class OrderBook(BaseModel):
    """Represents a complete order book snapshot.

    Contains both bid and ask sides along with metadata about the book state.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    symbol: str = Field(..., description="Trading symbol")
    exchange: str = Field(..., description="Exchange name")
    timestamp: datetime = Field(..., description="Order book timestamp (UTC)")
    bids: OrderBookSide = Field(
        default_factory=lambda: OrderBookSide(side=OrderSide.BUY),
        description="Buy side of order book",
    )
    asks: OrderBookSide = Field(
        default_factory=lambda: OrderBookSide(side=OrderSide.SELL),
        description="Sell side of order book",
    )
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

    @property
    def bid_price(self) -> Decimal | None:
        """Get best bid price."""
        return self.bids.best_price

    @property
    def ask_price(self) -> Decimal | None:
        """Get best ask price."""
        return self.asks.best_price

    @property
    def spread(self) -> Decimal | None:
        """Calculate bid-ask spread."""
        if self.bid_price is not None and self.ask_price is not None:
            return self.ask_price - self.bid_price
        return None

    @property
    def mid_price(self) -> Decimal | None:
        """Calculate mid price."""
        if self.bid_price is not None and self.ask_price is not None:
            return (self.bid_price + self.ask_price) / Decimal("2")
        return None

    def get_depth(self, levels: int = 10) -> dict[str, list[dict[str, str | int]]]:
        """Get order book depth up to specified number of levels."""
        bids_data = []
        asks_data = []

        for i, level in enumerate(self.bids.levels[:levels]):
            bids_data.append(
                {
                    "price": str(level.price),
                    "size": str(level.size),
                    "orders": level.order_count,
                }
            )

        for i, level in enumerate(self.asks.levels[:levels]):
            asks_data.append(
                {
                    "price": str(level.price),
                    "size": str(level.size),
                    "orders": level.order_count,
                }
            )

        return {"bids": bids_data, "asks": asks_data}


class OrderBookSnapshot(BaseModel):
    """Represents a timestamped order book snapshot for historical analysis."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    order_book: OrderBook = Field(..., description="Order book data")
    metadata: dict[str, str | int | float] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @property
    def symbol(self) -> str:
        """Get symbol from order book."""
        return self.order_book.symbol

    @property
    def timestamp(self) -> datetime:
        """Get timestamp from order book."""
        return self.order_book.timestamp

    @property
    def exchange(self) -> str:
        """Get exchange from order book."""
        return self.order_book.exchange
