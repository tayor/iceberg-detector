"""Order execution module for iceberg order detection trading system."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional, Dict, List, Callable
from decimal import Decimal
import uuid

from ..data.models import OrderBook
from .signals import SignalType, TradingSignal
from .position_sizing import PositionSizingResult
from .risk_management import RiskCheckResult

logger = logging.getLogger(__name__)


class OrderType(Enum):
    """Order type enumeration."""
    
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    ICEBERG = "iceberg"  # Ironically, we use iceberg orders ourselves
    TWAP = "twap"  # Time-weighted average price
    VWAP = "vwap"  # Volume-weighted average price


class OrderSide(Enum):
    """Order side enumeration."""
    
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """Order status enumeration."""
    
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class TimeInForce(Enum):
    """Time in force enumeration."""
    
    GTC = "gtc"  # Good till cancelled
    IOC = "ioc"  # Immediate or cancel
    FOK = "fok"  # Fill or kill
    GTX = "gtx"  # Good till crossing
    DAY = "day"  # Day order


@dataclass
class Order:
    """Order representation."""
    
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = ""
    side: OrderSide = OrderSide.BUY
    order_type: OrderType = OrderType.LIMIT
    quantity: Decimal = Decimal("0")
    price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    time_in_force: TimeInForce = TimeInForce.GTC
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: Decimal = Decimal("0")
    average_fill_price: Optional[Decimal] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def remaining_quantity(self) -> Decimal:
        """Get remaining quantity to fill."""
        return self.quantity - self.filled_quantity
    
    @property
    def is_complete(self) -> bool:
        """Check if order is complete."""
        return self.status in [
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED
        ]
    
    @property
    def fill_ratio(self) -> float:
        """Get fill ratio."""
        if self.quantity == 0:
            return 0.0
        return float(self.filled_quantity / self.quantity)


@dataclass
class ExecutionResult:
    """Order execution result."""
    
    order: Order
    success: bool
    message: str = ""
    execution_time: datetime = field(default_factory=datetime.now)
    fees: Decimal = Decimal("0")
    slippage: Decimal = Decimal("0")
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionConfig:
    """Execution configuration."""
    
    # Execution limits
    max_order_size: Decimal = Decimal("10000")
    min_order_size: Decimal = Decimal("0.001")
    max_slippage: float = 0.01  # 1%
    
    # Smart execution
    use_iceberg: bool = True
    iceberg_chunk_size: Decimal = Decimal("100")
    use_twap: bool = False
    twap_duration_seconds: int = 300
    
    # Retry configuration
    max_retries: int = 3
    retry_delay_seconds: float = 1.0
    
    # Fee configuration
    maker_fee: float = 0.001  # 0.1%
    taker_fee: float = 0.0015  # 0.15%
    
    # Monitoring
    log_executions: bool = True
    alert_on_failure: bool = True


class OrderExecutor(ABC):
    """Abstract base class for order execution."""
    
    def __init__(self, config: ExecutionConfig):
        """Initialize executor."""
        self.config = config
        self.active_orders: Dict[str, Order] = {}
        self.execution_history: List[ExecutionResult] = []
        self._callbacks: List[Callable[[ExecutionResult], None]] = []
    
    @abstractmethod
    async def execute_order(self, order: Order) -> ExecutionResult:
        """Execute an order."""
        pass
    
    @abstractmethod
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        pass
    
    @abstractmethod
    async def get_order_status(self, order_id: str) -> Optional[Order]:
        """Get order status."""
        pass
    
    def add_callback(self, callback: Callable[[ExecutionResult], None]) -> None:
        """Add execution callback."""
        self._callbacks.append(callback)
    
    def _notify_callbacks(self, result: ExecutionResult) -> None:
        """Notify all callbacks."""
        for callback in self._callbacks:
            try:
                callback(result)
            except Exception as e:
                logger.error(f"Callback error: {e}")


class SimulatedExecutor(OrderExecutor):
    """Simulated order executor for testing."""
    
    def __init__(
        self,
        config: ExecutionConfig,
        fill_probability: float = 0.95,
        average_slippage: float = 0.001
    ):
        """Initialize simulated executor."""
        super().__init__(config)
        self.fill_probability = fill_probability
        self.average_slippage = average_slippage
        self._market_prices: Dict[str, Decimal] = {}
    
    def set_market_price(self, symbol: str, price: Decimal) -> None:
        """Set market price for simulation."""
        self._market_prices[symbol] = price
    
    async def execute_order(self, order: Order) -> ExecutionResult:
        """Execute order in simulation."""
        try:
            # Validate order
            if order.quantity < self.config.min_order_size:
                return ExecutionResult(
                    order=order,
                    success=False,
                    message=f"Order size {order.quantity} below minimum {self.config.min_order_size}"
                )
            
            if order.quantity > self.config.max_order_size:
                return ExecutionResult(
                    order=order,
                    success=False,
                    message=f"Order size {order.quantity} above maximum {self.config.max_order_size}"
                )
            
            # Simulate execution delay
            await asyncio.sleep(0.1)
            
            # Simulate fill
            import random
            if random.random() < self.fill_probability:
                # Calculate fill price with slippage
                market_price = self._market_prices.get(order.symbol, order.price or Decimal("0"))
                slippage_factor = 1 + (self.average_slippage * random.random())
                
                if order.side == OrderSide.BUY:
                    fill_price = market_price * Decimal(str(slippage_factor))
                else:
                    fill_price = market_price * Decimal(str(1 / slippage_factor))
                
                # Update order
                order.status = OrderStatus.FILLED
                order.filled_quantity = order.quantity
                order.average_fill_price = fill_price
                order.updated_at = datetime.now()
                
                # Calculate fees
                if order.order_type == OrderType.MARKET:
                    fee_rate = self.config.taker_fee
                else:
                    fee_rate = self.config.maker_fee
                fees = order.quantity * fill_price * Decimal(str(fee_rate))
                
                # Calculate slippage
                if order.price:
                    slippage = abs(fill_price - order.price) / order.price
                else:
                    slippage = Decimal("0")
                
                result = ExecutionResult(
                    order=order,
                    success=True,
                    message="Order filled successfully",
                    fees=fees,
                    slippage=slippage
                )
            else:
                order.status = OrderStatus.REJECTED
                result = ExecutionResult(
                    order=order,
                    success=False,
                    message="Order rejected by exchange"
                )
            
            # Store and notify
            self.active_orders[order.order_id] = order
            self.execution_history.append(result)
            self._notify_callbacks(result)
            
            if self.config.log_executions:
                logger.info(f"Execution result: {result}")
            
            return result
            
        except Exception as e:
            logger.error(f"Execution error: {e}")
            return ExecutionResult(
                order=order,
                success=False,
                message=f"Execution error: {str(e)}"
            )
    
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel order in simulation."""
        if order_id in self.active_orders:
            order = self.active_orders[order_id]
            if not order.is_complete:
                order.status = OrderStatus.CANCELLED
                order.updated_at = datetime.now()
                return True
        return False
    
    async def get_order_status(self, order_id: str) -> Optional[Order]:
        """Get order status in simulation."""
        return self.active_orders.get(order_id)


class SmartOrderExecutor(OrderExecutor):
    """Smart order executor with advanced execution strategies."""
    
    def __init__(
        self,
        config: ExecutionConfig,
        base_executor: OrderExecutor
    ):
        """Initialize smart executor."""
        super().__init__(config)
        self.base_executor = base_executor
    
    async def execute_order(self, order: Order) -> ExecutionResult:
        """Execute order with smart routing."""
        try:
            # Determine execution strategy
            if self.config.use_iceberg and order.quantity > self.config.iceberg_chunk_size:
                return await self._execute_iceberg(order)
            elif self.config.use_twap and order.order_type == OrderType.TWAP:
                return await self._execute_twap(order)
            else:
                return await self.base_executor.execute_order(order)
                
        except Exception as e:
            logger.error(f"Smart execution error: {e}")
            return ExecutionResult(
                order=order,
                success=False,
                message=f"Smart execution error: {str(e)}"
            )
    
    async def _execute_iceberg(self, order: Order) -> ExecutionResult:
        """Execute order as iceberg."""
        logger.info(f"Executing iceberg order: {order.quantity} in chunks of {self.config.iceberg_chunk_size}")
        
        total_filled = Decimal("0")
        total_fees = Decimal("0")
        chunk_results = []
        
        remaining = order.quantity
        while remaining > 0:
            # Calculate chunk size
            chunk_size = min(remaining, self.config.iceberg_chunk_size)
            
            # Create chunk order
            chunk_order = Order(
                symbol=order.symbol,
                side=order.side,
                order_type=order.order_type,
                quantity=chunk_size,
                price=order.price,
                stop_price=order.stop_price,
                time_in_force=order.time_in_force,
                metadata={"parent_order": order.order_id, "iceberg": True}
            )
            
            # Execute chunk
            result = await self.base_executor.execute_order(chunk_order)
            chunk_results.append(result)
            
            if result.success:
                total_filled += chunk_order.filled_quantity
                total_fees += result.fees
                remaining -= chunk_order.filled_quantity
            else:
                # Stop on failure
                break
            
            # Small delay between chunks
            if remaining > 0:
                await asyncio.sleep(0.5)
        
        # Update original order
        order.filled_quantity = total_filled
        order.status = OrderStatus.FILLED if total_filled == order.quantity else OrderStatus.PARTIALLY_FILLED
        
        return ExecutionResult(
            order=order,
            success=total_filled > 0,
            message=f"Iceberg execution: {total_filled}/{order.quantity} filled",
            fees=total_fees,
            metadata={"chunk_results": chunk_results}
        )
    
    async def _execute_twap(self, order: Order) -> ExecutionResult:
        """Execute order as TWAP."""
        logger.info(f"Executing TWAP order over {self.config.twap_duration_seconds} seconds")
        
        # Calculate slice parameters
        num_slices = max(5, self.config.twap_duration_seconds // 60)  # At least 5 slices
        slice_size = order.quantity / Decimal(str(num_slices))
        slice_interval = self.config.twap_duration_seconds / num_slices
        
        total_filled = Decimal("0")
        total_fees = Decimal("0")
        slice_results = []
        
        for i in range(num_slices):
            # Create slice order
            slice_order = Order(
                symbol=order.symbol,
                side=order.side,
                order_type=OrderType.MARKET,  # TWAP uses market orders
                quantity=slice_size,
                time_in_force=TimeInForce.IOC,
                metadata={"parent_order": order.order_id, "twap": True, "slice": i+1}
            )
            
            # Execute slice
            result = await self.base_executor.execute_order(slice_order)
            slice_results.append(result)
            
            if result.success:
                total_filled += slice_order.filled_quantity
                total_fees += result.fees
            
            # Wait for next slice
            if i < num_slices - 1:
                await asyncio.sleep(slice_interval)
        
        # Update original order
        order.filled_quantity = total_filled
        order.status = OrderStatus.FILLED if total_filled == order.quantity else OrderStatus.PARTIALLY_FILLED
        
        return ExecutionResult(
            order=order,
            success=total_filled > 0,
            message=f"TWAP execution: {total_filled}/{order.quantity} filled over {self.config.twap_duration_seconds}s",
            fees=total_fees,
            metadata={"slice_results": slice_results}
        )
    
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel order."""
        return await self.base_executor.cancel_order(order_id)
    
    async def get_order_status(self, order_id: str) -> Optional[Order]:
        """Get order status."""
        return await self.base_executor.get_order_status(order_id)


class TradingEngine:
    """Main trading engine that coordinates signal, sizing, risk, and execution."""
    
    def __init__(
        self,
        executor: OrderExecutor,
        risk_check: Optional[RiskCheckResult] = None
    ):
        """Initialize trading engine."""
        self.executor = executor
        self.risk_check = risk_check
        self.active_positions: Dict[str, Decimal] = {}
        self.pending_orders: Dict[str, Order] = {}
        self.execution_log: List[ExecutionResult] = []
    
    async def process_signal(
        self,
        signal: TradingSignal,
        sizing: PositionSizingResult,
        order_book: Optional[OrderBook] = None
    ) -> ExecutionResult:
        """Process trading signal and execute order."""
        try:
            # Check risk if available
            if self.risk_check and self.risk_check != RiskCheckResult.APPROVED:
                logger.warning(f"Risk check failed: {self.risk_check.value}")
                return ExecutionResult(
                    order=Order(symbol=signal.symbol, side=self._get_signal_side(signal)),
                    success=False,
                    message=f"Risk check failed: {self.risk_check.value}"
                )
            
            # Create order based on signal
            order = self._create_order(signal, sizing, order_book)
            
            # Execute order
            result = await self.executor.execute_order(order)
            
            # Update positions if successful
            if result.success:
                current_position = self.active_positions.get(signal.symbol, Decimal("0"))
                if order.side == OrderSide.BUY:
                    self.active_positions[signal.symbol] = current_position + order.filled_quantity
                elif order.side == OrderSide.SELL:
                    self.active_positions[signal.symbol] = current_position - order.filled_quantity
            
            # Log execution
            self.execution_log.append(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Trading engine error: {e}")
            return ExecutionResult(
                order=Order(),
                success=False,
                message=f"Trading engine error: {str(e)}"
            )

    def _get_signal_side(self, signal: TradingSignal) -> OrderSide:
        """Map trading signal type to executable order side."""
        if signal.signal_type in {
            SignalType.BUY,
            SignalType.INCREASE_POSITION,
            SignalType.CLOSE_SHORT,
        }:
            return OrderSide.BUY
        if signal.signal_type in {
            SignalType.SELL,
            SignalType.CLOSE_LONG,
            SignalType.REDUCE_POSITION,
        }:
            return OrderSide.SELL
        raise ValueError(f"Unsupported signal type for execution: {signal.signal_type}")
    
    def _create_order(
        self,
        signal: TradingSignal,
        sizing: PositionSizingResult,
        order_book: Optional[OrderBook] = None
    ) -> Order:
        """Create order from signal and sizing."""
        # Determine order side
        side = self._get_signal_side(signal)
        
        # Determine order type and price
        if signal.metadata.get("aggressive", False):
            order_type = OrderType.MARKET
            price = None
        else:
            order_type = OrderType.LIMIT
            fallback_price = signal.limit_price or signal.target_price
            if order_book:
                # Use order book to set competitive price
                if side == OrderSide.BUY:
                    price = order_book.bid_price or fallback_price
                else:
                    price = order_book.ask_price or fallback_price
            else:
                price = fallback_price

            if price is None:
                order_type = OrderType.MARKET
        
        return Order(
            symbol=signal.symbol,
            side=side,
            order_type=order_type,
            quantity=sizing.recommended_size,
            price=price,
            stop_price=signal.stop_price,
            time_in_force=TimeInForce.GTC,
            metadata={
                "signal_id": signal.signal_id,
                "confidence_score": signal.confidence_score,
                "signal_type": signal.signal_type.value,
                "reasoning": signal.reasoning,
            }
        )
    
    async def cancel_all_orders(self) -> int:
        """Cancel all pending orders."""
        cancelled = 0
        for order_id in list(self.pending_orders.keys()):
            if await self.executor.cancel_order(order_id):
                cancelled += 1
                del self.pending_orders[order_id]
        return cancelled
    
    def get_position(self, symbol: str) -> Decimal:
        """Get current position for symbol."""
        return self.active_positions.get(symbol, Decimal("0"))
    
    def get_total_value(self, prices: Dict[str, Decimal]) -> Decimal:
        """Get total portfolio value."""
        total = Decimal("0")
        for symbol, quantity in self.active_positions.items():
            price = prices.get(symbol, Decimal("0"))
            total += quantity * price
        return total