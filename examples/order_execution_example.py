#!/usr/bin/env python3
"""Example of using the order execution module."""

import asyncio
from decimal import Decimal
from datetime import datetime

from iceberg_detector.trading import (
    Order,
    OrderType,
    OrderSide,
    ExecutionConfig,
    SimulatedExecutor,
    SmartOrderExecutor,
    TradingEngine,
    TradingSignal,
    SignalStrength,
    PositionSizingResult,
    RiskCheckResult,
)


async def basic_execution_example():
    """Demonstrate basic order execution."""
    print("\n=== Basic Order Execution Example ===\n")
    
    # Configure executor
    config = ExecutionConfig(
        max_order_size=Decimal("1000"),
        min_order_size=Decimal("0.01"),
        max_slippage=0.02,
        maker_fee=0.001,
        taker_fee=0.0015,
    )
    
    # Create simulated executor
    executor = SimulatedExecutor(config, fill_probability=0.95)
    executor.set_market_price("BTC/USDT", Decimal("50000"))
    
    # Create and execute a market order
    market_order = Order(
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=Decimal("0.5"),
    )
    
    print(f"Executing market order: {market_order.quantity} BTC")
    result = await executor.execute_order(market_order)
    
    if result.success:
        print(f"✓ Order filled at {result.order.average_fill_price}")
        print(f"  Fees: {result.fees}")
        print(f"  Slippage: {result.slippage:.4%}")
    else:
        print(f"✗ Order failed: {result.message}")
    
    # Create and execute a limit order
    limit_order = Order(
        symbol="BTC/USDT",
        side=OrderSide.SELL,
        order_type=OrderType.LIMIT,
        quantity=Decimal("0.2"),
        price=Decimal("51000"),
    )
    
    print(f"\nExecuting limit order: {limit_order.quantity} BTC at {limit_order.price}")
    result = await executor.execute_order(limit_order)
    
    if result.success:
        print(f"✓ Order filled at {result.order.average_fill_price}")
        print(f"  Fees: {result.fees}")
    else:
        print(f"✗ Order failed: {result.message}")


async def smart_execution_example():
    """Demonstrate smart order execution with iceberg and TWAP."""
    print("\n=== Smart Order Execution Example ===\n")
    
    # Configure for smart execution
    config = ExecutionConfig(
        max_order_size=Decimal("1000"),
        min_order_size=Decimal("0.01"),
        use_iceberg=True,
        iceberg_chunk_size=Decimal("100"),
        use_twap=True,
        twap_duration_seconds=10,  # Short duration for demo
    )
    
    # Create executors
    base_executor = SimulatedExecutor(config)
    base_executor.set_market_price("ETH/USDT", Decimal("3000"))
    smart_executor = SmartOrderExecutor(config, base_executor)
    
    # Execute large order as iceberg
    large_order = Order(
        symbol="ETH/USDT",
        side=OrderSide.BUY,
        order_type=OrderType.LIMIT,
        quantity=Decimal("350"),  # Will be split into chunks
        price=Decimal("3000"),
    )
    
    print(f"Executing large order as iceberg: {large_order.quantity} ETH")
    print(f"Chunk size: {config.iceberg_chunk_size}")
    
    result = await smart_executor.execute_order(large_order)
    
    if result.success:
        print(f"✓ Iceberg order completed")
        print(f"  Filled: {result.order.filled_quantity}/{result.order.quantity}")
        print(f"  Total fees: {result.fees}")
        print(f"  Chunks executed: {len(result.metadata.get('chunk_results', []))}")
    
    # Execute TWAP order
    twap_order = Order(
        symbol="ETH/USDT",
        side=OrderSide.SELL,
        order_type=OrderType.TWAP,
        quantity=Decimal("50"),
    )
    
    print(f"\nExecuting TWAP order: {twap_order.quantity} ETH over {config.twap_duration_seconds}s")
    
    result = await smart_executor.execute_order(twap_order)
    
    if result.success:
        print(f"✓ TWAP order completed")
        print(f"  Filled: {result.order.filled_quantity}/{result.order.quantity}")
        print(f"  Slices executed: {len(result.metadata.get('slice_results', []))}")


async def trading_engine_example():
    """Demonstrate complete trading engine with signals."""
    print("\n=== Trading Engine Example ===\n")
    
    # Configure and create components
    config = ExecutionConfig(
        max_order_size=Decimal("1000"),
        min_order_size=Decimal("0.01"),
        use_iceberg=True,
        iceberg_chunk_size=Decimal("100"),
    )
    
    executor = SimulatedExecutor(config)
    executor.set_market_price("BTC/USDT", Decimal("50000"))
    executor.set_market_price("ETH/USDT", Decimal("3000"))
    
    # Create trading engine
    engine = TradingEngine(executor=executor)
    
    # Process buy signal
    buy_signal = TradingSignal(
        timestamp=datetime.now(),
        symbol="BTC/USDT",
        action="buy",
        confidence=0.85,
        strength=SignalStrength.STRONG,
        price=Decimal("50000"),
        strategy="iceberg_detection",
        metadata={
            "iceberg_confidence": 0.9,
            "volume_anomaly": True,
        }
    )
    
    sizing = PositionSizingResult(
        position_size=Decimal("2"),
        risk_amount=Decimal("1000"),
        stop_loss=Decimal("48000"),
        take_profit=Decimal("52000"),
    )
    
    print("Processing BUY signal for BTC/USDT")
    print(f"  Confidence: {buy_signal.confidence:.1%}")
    print(f"  Position size: {sizing.position_size} BTC")
    print(f"  Risk: ${sizing.risk_amount}")
    
    result = await engine.process_signal(buy_signal, sizing)
    
    if result.success:
        print(f"✓ Trade executed successfully")
        print(f"  Current position: {engine.get_position('BTC/USDT')} BTC")
    
    # Process sell signal
    sell_signal = TradingSignal(
        timestamp=datetime.now(),
        symbol="BTC/USDT",
        action="sell",
        confidence=0.75,
        strength=SignalStrength.MEDIUM,
        price=Decimal("51000"),
        strategy="take_profit",
    )
    
    sizing = PositionSizingResult(
        position_size=Decimal("1"),
        risk_amount=Decimal("500"),
    )
    
    print("\nProcessing SELL signal for BTC/USDT")
    print(f"  Confidence: {sell_signal.confidence:.1%}")
    print(f"  Position size: {sizing.position_size} BTC")
    
    result = await engine.process_signal(sell_signal, sizing)
    
    if result.success:
        print(f"✓ Trade executed successfully")
        print(f"  Current position: {engine.get_position('BTC/USDT')} BTC")
    
    # Calculate portfolio value
    prices = {
        "BTC/USDT": Decimal("51000"),
        "ETH/USDT": Decimal("3100"),
    }
    
    total_value = engine.get_total_value(prices)
    print(f"\nPortfolio value: ${total_value:,.2f}")
    print(f"Execution history: {len(engine.execution_log)} trades")


async def execution_monitoring_example():
    """Demonstrate execution monitoring with callbacks."""
    print("\n=== Execution Monitoring Example ===\n")
    
    config = ExecutionConfig()
    executor = SimulatedExecutor(config)
    executor.set_market_price("BTC/USDT", Decimal("50000"))
    
    # Track execution metrics
    metrics = {
        "total_orders": 0,
        "successful_orders": 0,
        "total_volume": Decimal("0"),
        "total_fees": Decimal("0"),
    }
    
    def execution_callback(result: ExecutionResult):
        """Monitor execution results."""
        metrics["total_orders"] += 1
        if result.success:
            metrics["successful_orders"] += 1
            metrics["total_volume"] += result.order.filled_quantity * (result.order.average_fill_price or 0)
            metrics["total_fees"] += result.fees
            print(f"  → Order {result.order.order_id[:8]}... filled: "
                  f"{result.order.filled_quantity} @ {result.order.average_fill_price}")
    
    executor.add_callback(execution_callback)
    
    # Execute multiple orders
    print("Executing batch of orders...")
    orders = [
        Order(symbol="BTC/USDT", side=OrderSide.BUY, quantity=Decimal("0.1")),
        Order(symbol="BTC/USDT", side=OrderSide.BUY, quantity=Decimal("0.2")),
        Order(symbol="BTC/USDT", side=OrderSide.SELL, quantity=Decimal("0.15")),
        Order(symbol="BTC/USDT", side=OrderSide.BUY, quantity=Decimal("0.25")),
        Order(symbol="BTC/USDT", side=OrderSide.SELL, quantity=Decimal("0.1")),
    ]
    
    for order in orders:
        await executor.execute_order(order)
        await asyncio.sleep(0.1)  # Small delay between orders
    
    # Print metrics
    print("\nExecution Metrics:")
    print(f"  Total orders: {metrics['total_orders']}")
    print(f"  Success rate: {metrics['successful_orders']}/{metrics['total_orders']} "
          f"({metrics['successful_orders']/metrics['total_orders']:.1%})")
    print(f"  Total volume: ${metrics['total_volume']:,.2f}")
    print(f"  Total fees: ${metrics['total_fees']:.2f}")


async def main():
    """Run all examples."""
    await basic_execution_example()
    await smart_execution_example()
    await trading_engine_example()
    await execution_monitoring_example()
    
    print("\n" + "="*50)
    print("Order execution examples completed!")


if __name__ == "__main__":
    asyncio.run(main())