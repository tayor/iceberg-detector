"""Tests for order execution module."""

import asyncio
import pytest
from decimal import Decimal
from datetime import datetime

from iceberg_detector.trading.execution import (
    Order,
    OrderType,
    OrderSide,
    OrderStatus,
    TimeInForce,
    ExecutionConfig,
    ExecutionResult,
    SimulatedExecutor,
    SmartOrderExecutor,
    TradingEngine,
)
from iceberg_detector.trading.signals import SignalStrength, SignalType, TradingSignal
from iceberg_detector.trading.position_sizing import (
    PositionSizingResult,
    SizingMethod,
)


@pytest.fixture
def execution_config():
    """Create execution configuration."""
    return ExecutionConfig(
        max_order_size=Decimal("1000"),
        min_order_size=Decimal("0.01"),
        max_slippage=0.02,
        use_iceberg=True,
        iceberg_chunk_size=Decimal("100"),
        use_twap=False,
        twap_duration_seconds=60,
    )


@pytest.fixture
def simulated_executor(execution_config):
    """Create simulated executor."""
    executor = SimulatedExecutor(
        config=execution_config,
        fill_probability=1.0,  # Always fill for tests
        average_slippage=0.001
    )
    executor.set_market_price("BTC/USDT", Decimal("50000"))
    return executor


@pytest.fixture
def smart_executor(execution_config, simulated_executor):
    """Create smart executor."""
    return SmartOrderExecutor(
        config=execution_config,
        base_executor=simulated_executor
    )


class TestOrder:
    """Test Order class."""
    
    def test_order_creation(self):
        """Test order creation."""
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("1.5"),
            price=Decimal("50000")
        )
        
        assert order.symbol == "BTC/USDT"
        assert order.side == OrderSide.BUY
        assert order.order_type == OrderType.LIMIT
        assert order.quantity == Decimal("1.5")
        assert order.price == Decimal("50000")
        assert order.status == OrderStatus.PENDING
        assert order.filled_quantity == Decimal("0")
    
    def test_order_properties(self):
        """Test order properties."""
        order = Order(
            quantity=Decimal("10"),
            filled_quantity=Decimal("3")
        )
        
        assert order.remaining_quantity == Decimal("7")
        assert order.fill_ratio == 0.3
        assert not order.is_complete
        
        order.status = OrderStatus.FILLED
        assert order.is_complete
    
    def test_order_id_generation(self):
        """Test order ID generation."""
        order1 = Order()
        order2 = Order()
        
        assert order1.order_id != order2.order_id
        assert len(order1.order_id) == 36  # UUID4 format


class TestSimulatedExecutor:
    """Test SimulatedExecutor class."""
    
    @pytest.mark.asyncio
    async def test_execute_market_order(self, simulated_executor):
        """Test market order execution."""
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=Decimal("0.5")
        )
        
        result = await simulated_executor.execute_order(order)
        
        assert result.success
        assert result.order.status == OrderStatus.FILLED
        assert result.order.filled_quantity == Decimal("0.5")
        assert result.order.average_fill_price is not None
        assert result.fees > 0
    
    @pytest.mark.asyncio
    async def test_execute_limit_order(self, simulated_executor):
        """Test limit order execution."""
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            quantity=Decimal("0.2"),
            price=Decimal("51000")
        )
        
        result = await simulated_executor.execute_order(order)
        
        assert result.success
        assert result.order.status == OrderStatus.FILLED
        assert result.order.filled_quantity == Decimal("0.2")
    
    @pytest.mark.asyncio
    async def test_order_validation(self, simulated_executor):
        """Test order validation."""
        # Order too small
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=Decimal("0.001")  # Below minimum
        )
        
        result = await simulated_executor.execute_order(order)
        assert not result.success
        assert "below minimum" in result.message
        
        # Order too large
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=Decimal("10000")  # Above maximum
        )
        
        result = await simulated_executor.execute_order(order)
        assert not result.success
        assert "above maximum" in result.message
    
    @pytest.mark.asyncio
    async def test_cancel_order(self, simulated_executor):
        """Test order cancellation."""
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=Decimal("1")
        )
        
        # Execute order
        await simulated_executor.execute_order(order)
        
        # Cancel order
        cancelled = await simulated_executor.cancel_order(order.order_id)
        assert not cancelled  # Can't cancel filled order
        
        # Create pending order
        order2 = Order(status=OrderStatus.PENDING)
        simulated_executor.active_orders[order2.order_id] = order2
        
        cancelled = await simulated_executor.cancel_order(order2.order_id)
        assert cancelled
        assert order2.status == OrderStatus.CANCELLED
    
    @pytest.mark.asyncio
    async def test_order_status_tracking(self, simulated_executor):
        """Test order status tracking."""
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=Decimal("1")
        )
        
        # Execute order
        await simulated_executor.execute_order(order)
        
        # Check status
        status = await simulated_executor.get_order_status(order.order_id)
        assert status is not None
        assert status.order_id == order.order_id
        assert status.status == OrderStatus.FILLED
    
    @pytest.mark.asyncio
    async def test_execution_callbacks(self, simulated_executor):
        """Test execution callbacks."""
        callback_results = []
        
        def callback(result: ExecutionResult):
            callback_results.append(result)
        
        simulated_executor.add_callback(callback)
        
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=Decimal("1")
        )
        
        await simulated_executor.execute_order(order)
        
        assert len(callback_results) == 1
        assert callback_results[0].order.order_id == order.order_id


class TestSmartOrderExecutor:
    """Test SmartOrderExecutor class."""
    
    @pytest.mark.asyncio
    async def test_iceberg_execution(self, smart_executor):
        """Test iceberg order execution."""
        # Large order that should be split
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=Decimal("500"),  # Will be split into 100-size chunks
            price=Decimal("50000")
        )
        
        result = await smart_executor.execute_order(order)
        
        assert result.success
        assert result.order.filled_quantity == Decimal("500")
        assert "Iceberg execution" in result.message
        assert "chunk_results" in result.metadata
        
        # Should have 5 chunks
        chunk_results = result.metadata["chunk_results"]
        assert len(chunk_results) == 5
    
    @pytest.mark.asyncio
    async def test_twap_execution(self, smart_executor):
        """Test TWAP order execution."""
        smart_executor.config.use_twap = True
        smart_executor.config.twap_duration_seconds = 5  # Short duration for test
        
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            order_type=OrderType.TWAP,
            quantity=Decimal("10")
        )
        
        result = await smart_executor.execute_order(order)
        
        assert result.success
        assert "TWAP execution" in result.message
        assert "slice_results" in result.metadata
    
    @pytest.mark.asyncio
    async def test_regular_order_passthrough(self, smart_executor):
        """Test regular order passthrough."""
        # Small order that shouldn't be split
        order = Order(
            symbol="BTC/USDT",
            side=OrderSide.BUY,
            quantity=Decimal("50")  # Below iceberg threshold
        )
        
        result = await smart_executor.execute_order(order)
        
        assert result.success
        assert "Iceberg" not in result.message
        assert "TWAP" not in result.message


class TestTradingEngine:
    """Test TradingEngine class."""
    
    @pytest.mark.asyncio
    async def test_process_signal(self, simulated_executor):
        """Test signal processing."""
        engine = TradingEngine(executor=simulated_executor)
        
        signal = TradingSignal(
            timestamp=datetime.now(),
            symbol="BTC/USDT",
            exchange="binance",
            signal_type=SignalType.BUY,
            confidence_score=0.8,
            strength=SignalStrength.STRONG,
            limit_price=Decimal("50000"),
            reasoning="iceberg_detection",
        )
        
        sizing = PositionSizingResult(
            recommended_size=Decimal("1"),
            method_used=SizingMethod.FIXED,
            confidence_score=0.8,
            estimated_risk_amount=Decimal("100"),
            estimated_risk_percent=0.01,
        )
        
        result = await engine.process_signal(signal, sizing)
        
        assert result.success
        assert engine.get_position("BTC/USDT") == Decimal("1")
        assert len(engine.execution_log) == 1
    
    @pytest.mark.asyncio
    async def test_position_tracking(self, simulated_executor):
        """Test position tracking."""
        engine = TradingEngine(executor=simulated_executor)
        
        # Buy signal
        buy_signal = TradingSignal(
            timestamp=datetime.now(),
            symbol="BTC/USDT",
            exchange="binance",
            signal_type=SignalType.BUY,
            confidence_score=0.8,
            strength=SignalStrength.STRONG,
            limit_price=Decimal("50000"),
            reasoning="iceberg_detection",
        )
        
        sizing = PositionSizingResult(
            recommended_size=Decimal("2"),
            method_used=SizingMethod.FIXED,
            confidence_score=0.8,
            estimated_risk_amount=Decimal("100"),
            estimated_risk_percent=0.01,
        )
        
        await engine.process_signal(buy_signal, sizing)
        assert engine.get_position("BTC/USDT") == Decimal("2")
        
        # Sell signal
        sell_signal = TradingSignal(
            timestamp=datetime.now(),
            symbol="BTC/USDT",
            exchange="binance",
            signal_type=SignalType.SELL,
            confidence_score=0.7,
            strength=SignalStrength.MODERATE,
            limit_price=Decimal("51000"),
            reasoning="iceberg_detection",
        )
        
        sizing = PositionSizingResult(
            recommended_size=Decimal("1"),
            method_used=SizingMethod.FIXED,
            confidence_score=0.7,
            estimated_risk_amount=Decimal("50"),
            estimated_risk_percent=0.005,
        )
        
        await engine.process_signal(sell_signal, sizing)
        assert engine.get_position("BTC/USDT") == Decimal("1")
    
    @pytest.mark.asyncio
    async def test_portfolio_value(self, simulated_executor):
        """Test portfolio value calculation."""
        engine = TradingEngine(executor=simulated_executor)
        
        # Set up positions
        engine.active_positions = {
            "BTC/USDT": Decimal("2"),
            "ETH/USDT": Decimal("10")
        }
        
        prices = {
            "BTC/USDT": Decimal("50000"),
            "ETH/USDT": Decimal("3000")
        }
        
        total_value = engine.get_total_value(prices)
        expected = Decimal("2") * Decimal("50000") + Decimal("10") * Decimal("3000")
        assert total_value == expected
    
    @pytest.mark.asyncio
    async def test_cancel_all_orders(self, simulated_executor):
        """Test cancelling all orders."""
        engine = TradingEngine(executor=simulated_executor)
        
        # Add pending orders
        for i in range(3):
            order = Order(status=OrderStatus.PENDING)
            engine.pending_orders[order.order_id] = order
            simulated_executor.active_orders[order.order_id] = order
        
        cancelled = await engine.cancel_all_orders()
        assert cancelled == 3
        assert len(engine.pending_orders) == 0