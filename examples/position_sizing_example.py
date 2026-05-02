"""Position sizing example for iceberg order detection system.

This example demonstrates how to use the various position sizing strategies
to determine optimal position sizes for trading signals generated from
iceberg detection events.
"""

import sys
import os
from decimal import Decimal

# Add src to path for imports (in production, use pip install -e .)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    from iceberg_detector.trading.position_sizing import (
        PositionSizingConfig,
        SizingMethod,
        FixedSizer,
        VolatilityBasedSizer,
        KellyCriterionSizer,
        EqualRiskSizer,
        AdaptivePositionSizer,
        create_position_sizer,
    )
    from iceberg_detector.trading.signals import (
        TradingSignal,
        SignalType,
        SignalStrength,
        SignalUrgency,
    )
    
    IMPORTS_AVAILABLE = True
    
except ImportError as e:
    print(f"Warning: Could not import modules ({e})")
    print("This example shows the concepts without actual implementation.")
    IMPORTS_AVAILABLE = False


def demonstrate_position_sizing():
    """Demonstrate position sizing with different strategies."""
    
    print("=== Iceberg Order Detection - Position Sizing Example ===\n")
    
    if not IMPORTS_AVAILABLE:
        demonstrate_concepts()
        return
    
    # Portfolio configuration
    portfolio_value = Decimal("500000")  # $500k portfolio
    current_positions = {
        "BTCUSDT": Decimal("2000"),    # Already hold $2k BTCUSDT
        "ETHUSDT": Decimal("1500"),    # Already hold $1.5k ETHUSDT
    }
    
    # Market data for decision making
    market_data = {
        "volatility": 0.025,           # 2.5% daily volatility
        "market_depth": 150000.0,      # $150k market depth
        "spread_bps": 8.0,             # 8 basis points spread
        "historical_win_rate": 0.62,   # 62% win rate
        "avg_win_loss_ratio": 1.4,     # 1.4:1 avg win/loss ratio
    }
    
    # Create a strong iceberg detection signal
    signal = TradingSignal(
        symbol="BTCUSDT",
        exchange="binance",
        signal_type=SignalType.BUY,
        strength=SignalStrength.STRONG,
        urgency=SignalUrgency.HIGH,
        target_price=Decimal("52000"),
        stop_price=Decimal("49500"),   # 2.5k risk per unit
        limit_price=Decimal("51000"),
        confidence_score=0.85,
        reasoning="Strong iceberg detected on bid side with 78% hidden ratio. "
                 "Consistent refill pattern suggests significant accumulation."
    )
    
    print(f"Signal: {signal.signal_type.value.upper()} {signal.symbol}")
    print(f"Strength: {signal.strength.value} (confidence: {signal.confidence_score:.1%})")
    print(f"Price: ${signal.limit_price} (target: ${signal.target_price}, stop: ${signal.stop_price})")
    print(f"Portfolio: ${portfolio_value:,} | Current {signal.symbol}: ${current_positions.get(signal.symbol, 0)}")
    print()
    
    # Configure position sizing
    config = PositionSizingConfig(
        base_position_size=Decimal("2500"),
        max_position_size=Decimal("15000"),
        min_position_size=Decimal("500"),
        target_risk_per_trade=0.015,      # 1.5% risk per trade
        max_risk_per_trade=0.025,         # 2.5% max risk
        max_portfolio_allocation=0.06,    # 6% max per position
        max_single_symbol_allocation=0.04, # 4% max per symbol
    )
    
    print("=== Position Sizing Strategies ===\n")
    
    # 1. Fixed Position Sizing
    print("1. Fixed Position Sizing")
    fixed_sizer = FixedSizer(config)
    result = fixed_sizer.calculate_position_size(
        signal, portfolio_value, current_positions, market_data
    )
    print_result(result)
    
    # 2. Volatility-Based Sizing
    print("2. Volatility-Based Sizing")
    vol_sizer = VolatilityBasedSizer(config)
    result = vol_sizer.calculate_position_size(
        signal, portfolio_value, current_positions, market_data
    )
    print_result(result)
    
    # 3. Kelly Criterion Sizing
    print("3. Kelly Criterion Sizing")
    kelly_sizer = KellyCriterionSizer(config)
    result = kelly_sizer.calculate_position_size(
        signal, portfolio_value, current_positions, market_data
    )
    print_result(result)
    
    # 4. Equal Risk Sizing
    print("4. Equal Risk Sizing")
    risk_sizer = EqualRiskSizer(config)
    result = risk_sizer.calculate_position_size(
        signal, portfolio_value, current_positions, market_data
    )
    print_result(result)
    
    # 5. Adaptive Sizing (combines multiple strategies)
    print("5. Adaptive Position Sizing")
    adaptive_sizer = AdaptivePositionSizer(config)
    result = adaptive_sizer.calculate_position_size(
        signal, portfolio_value, current_positions, market_data
    )
    print_result(result, show_individual=True)
    
    # Demonstrate factory pattern
    print("=== Factory Pattern Example ===\n")
    
    factory_sizer = create_position_sizer(SizingMethod.VOLATILITY_ADJUSTED, config)
    result = factory_sizer.calculate_position_size(signal, portfolio_value, current_positions, market_data)
    print(f"Factory-created {type(factory_sizer).__name__}: ${result.recommended_size}")
    print()
    
    # Compare different market conditions
    print("=== Market Condition Sensitivity ===\n")
    
    # High volatility scenario
    high_vol_data = market_data.copy()
    high_vol_data["volatility"] = 0.06  # 6% volatility
    
    vol_sizer = VolatilityBasedSizer(config)
    normal_result = vol_sizer.calculate_position_size(signal, portfolio_value, market_data=market_data)
    high_vol_result = vol_sizer.calculate_position_size(signal, portfolio_value, market_data=high_vol_data)
    
    print(f"Normal volatility (2.5%): ${normal_result.recommended_size}")
    print(f"High volatility (6.0%): ${high_vol_result.recommended_size}")
    print(f"Volatility adjustment: {high_vol_result.recommended_size / normal_result.recommended_size:.2f}x")
    print()
    
    # Low liquidity scenario
    low_liq_data = market_data.copy()
    low_liq_data["market_depth"] = 25000.0  # Only $25k depth
    
    normal_result = vol_sizer.calculate_position_size(signal, portfolio_value, market_data=market_data)
    low_liq_result = vol_sizer.calculate_position_size(signal, portfolio_value, market_data=low_liq_data)
    
    print(f"Normal liquidity ($150k): ${normal_result.recommended_size}")
    print(f"Low liquidity ($25k): ${low_liq_result.recommended_size}")
    print(f"Liquidity adjustment: {low_liq_result.recommended_size / normal_result.recommended_size:.2f}x")
    
    print("\n=== Summary ===")
    print("Position sizing adapts to:")
    print("• Signal strength and confidence")
    print("• Market volatility conditions")
    print("• Available liquidity")
    print("• Portfolio risk constraints")
    print("• Historical performance (Kelly)")
    print("• Current position allocations")


def print_result(result, show_individual=False):
    """Print position sizing result in a formatted way."""
    print(f"   Recommended size: ${result.recommended_size}")
    print(f"   Risk: ${result.estimated_risk_amount} ({result.estimated_risk_percent:.2%})")
    print(f"   Confidence: {result.confidence_score:.1%}")
    
    if result.constraints_applied:
        print(f"   Constraints: {', '.join(result.constraints_applied)}")
    
    if show_individual and "individual_sizes" in result.calculation_metadata:
        individual = result.calculation_metadata["individual_sizes"]
        print("   Individual method results:")
        for method, size in individual.items():
            print(f"     • {method}: ${size}")
    
    print()


def demonstrate_concepts():
    """Demonstrate position sizing concepts without imports."""
    
    print("This example demonstrates position sizing concepts:")
    print()
    
    portfolio_value = 500000  # $500k
    risk_per_trade = 0.015    # 1.5%
    target_risk = portfolio_value * risk_per_trade  # $7,500
    
    print(f"Portfolio value: ${portfolio_value:,}")
    print(f"Target risk per trade: {risk_per_trade:.1%} = ${target_risk:,}")
    print()
    
    # Example signal parameters
    entry_price = 51000
    stop_price = 49500
    risk_per_unit = entry_price - stop_price  # $1,500
    
    print("=== Position Sizing Methods ===")
    print()
    
    # Fixed sizing
    fixed_size = 2500
    print(f"1. Fixed Sizing: ${fixed_size}")
    print(f"   Risk: ${fixed_size * risk_per_unit / portfolio_value:.1%} of portfolio")
    print()
    
    # Risk-based sizing
    risk_based_size = target_risk / risk_per_unit
    print(f"2. Risk-Based Sizing: ${risk_based_size:.0f}")
    print(f"   Risk: {risk_based_size * risk_per_unit / portfolio_value:.1%} of portfolio")
    print()
    
    # Kelly criterion
    win_rate = 0.62
    avg_win_loss = 1.4
    kelly_fraction = (avg_win_loss * win_rate - (1 - win_rate)) / avg_win_loss
    kelly_size = portfolio_value * kelly_fraction / entry_price
    print(f"3. Kelly Criterion: ${kelly_size:.0f}")
    print(f"   Kelly fraction: {kelly_fraction:.1%}")
    print(f"   Risk: {kelly_size * risk_per_unit / portfolio_value:.1%} of portfolio")
    print()
    
    # Volatility adjustment
    target_vol = 0.02  # 2%
    current_vol = 0.06  # 6%
    vol_adjustment = target_vol / current_vol
    vol_adjusted_size = risk_based_size * vol_adjustment
    print(f"4. Volatility Adjusted: ${vol_adjusted_size:.0f}")
    print(f"   Volatility adjustment: {vol_adjustment:.2f}x")
    print(f"   (Reduces size in high volatility)")
    print()
    
    print("Each method balances different factors:")
    print("• Fixed: Simple and consistent")
    print("• Risk-based: Controls portfolio risk")  
    print("• Kelly: Optimizes long-term growth")
    print("• Volatility: Adapts to market conditions")


if __name__ == "__main__":
    demonstrate_position_sizing()