#!/usr/bin/env python3
"""
Risk Management System Example

This example demonstrates how to use the comprehensive risk management system
to evaluate and control trading decisions from iceberg detection signals.
"""

import logging
from decimal import Decimal
from datetime import datetime, UTC

from iceberg_detector.trading.risk_management import (
    RiskManager,
    RiskConfig,
    PortfolioState,
    RiskCheckResult,
    RiskLevel,
)
from iceberg_detector.trading.signals import (
    TradingSignal,
    SignalType,
    SignalStrength,
    SignalUrgency,
)
from iceberg_detector.trading.position_sizing import (
    PositionSizingResult,
    SizingMethod,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_signals():
    """Create sample trading signals for demonstration."""
    
    signals = []
    
    # Strong buy signal
    signals.append(TradingSignal(
        symbol="BTCUSDT",
        exchange="binance",
        signal_type=SignalType.BUY,
        strength=SignalStrength.STRONG,
        urgency=SignalUrgency.HIGH,
        target_price=Decimal("52000"),
        stop_price=Decimal("49000"),
        limit_price=Decimal("50500"),
        size_recommendation=Decimal("5000"),
        confidence_score=0.85,
        reasoning="Strong iceberg detected on bid side with high confidence"
    ))
    
    # Moderate sell signal
    signals.append(TradingSignal(
        symbol="ETHUSDT",
        exchange="binance",
        signal_type=SignalType.SELL,
        strength=SignalStrength.MODERATE,
        urgency=SignalUrgency.MEDIUM,
        target_price=Decimal("3200"),
        stop_price=Decimal("3400"),
        limit_price=Decimal("3300"),
        size_recommendation=Decimal("3000"),
        confidence_score=0.65,
        reasoning="Iceberg pattern on ask side suggests distribution"
    ))
    
    # Weak signal (should be filtered out)
    signals.append(TradingSignal(
        symbol="ADAUSDT",
        exchange="binance",
        signal_type=SignalType.BUY,
        strength=SignalStrength.WEAK,
        urgency=SignalUrgency.LOW,
        target_price=Decimal("0.55"),
        stop_price=Decimal("0.50"),
        limit_price=Decimal("0.52"),
        size_recommendation=Decimal("10000"),  # Large position for weak signal
        confidence_score=0.35,
        reasoning="Weak iceberg pattern detected"
    ))
    
    return signals


def create_sample_portfolio_states():
    """Create different portfolio states for demonstration."""
    
    states = {}
    
    # Healthy portfolio
    states["healthy"] = PortfolioState(
        total_value=Decimal("100000"),
        available_capital=Decimal("50000"),
        daily_pnl=Decimal("500"),
        daily_pnl_percent=0.005,  # +0.5%
        max_drawdown_percent=0.02,  # 2% drawdown from peak
        positions={
            "ETHUSDT": Decimal("1000"),
            "BNBUSDT": Decimal("500"),
        },
        position_values={
            "ETHUSDT": Decimal("3000"),   # 3% of portfolio
            "BNBUSDT": Decimal("1500"),   # 1.5% of portfolio
        },
        sector_exposures={
            "DeFi": Decimal("3000"),
            "Exchange": Decimal("1500"),
        },
        consecutive_losses=0,
        trades_today=2,
    )
    
    # Stressed portfolio (recent losses)
    states["stressed"] = PortfolioState(
        total_value=Decimal("85000"),  # Down 15% from 100k
        available_capital=Decimal("25000"),
        daily_pnl=Decimal("-1200"),
        daily_pnl_percent=-0.014,  # -1.4% today
        max_drawdown_percent=0.15,  # 15% drawdown
        positions={
            "BTCUSDT": Decimal("500"),
            "ETHUSDT": Decimal("1000"), 
            "ADAUSDT": Decimal("2000"),
        },
        position_values={
            "BTCUSDT": Decimal("25000"),  # 29% of portfolio (high concentration)
            "ETHUSDT": Decimal("3000"),
            "ADAUSDT": Decimal("1000"),
        },
        consecutive_losses=4,  # Multiple losses in a row
        trades_today=8,  # High trading activity
    )
    
    # Crisis portfolio (approaching limits)
    states["crisis"] = PortfolioState(
        total_value=Decimal("92000"),  # Down 8%
        available_capital=Decimal("5000"),  # Very low available capital
        daily_pnl=Decimal("-1800"),
        daily_pnl_percent=-0.019,  # -1.9% (approaching 2% limit)
        max_drawdown_percent=0.08,  # 8% drawdown (approaching 10% limit)
        positions={
            "BTCUSDT": Decimal("1000"),
            "ETHUSDT": Decimal("800"),
        },
        position_values={
            "BTCUSDT": Decimal("50000"),  # 54% of portfolio (extreme concentration)
            "ETHUSDT": Decimal("2400"),
        },
        consecutive_losses=5,  # At consecutive loss limit
        trades_today=15,  # Overtrading
    )
    
    return states


def create_sample_sizing_results(signals):
    """Create position sizing results for the signals."""
    
    sizing_results = []
    
    for signal in signals:
        sizing_results.append(PositionSizingResult(
            recommended_size=signal.size_recommendation or Decimal("1000"),
            method_used=SizingMethod.VOLATILITY_ADJUSTED,
            confidence_score=signal.confidence_score,
            estimated_risk_amount=Decimal("500"),
            estimated_risk_percent=0.005,
            constraints_applied=[],
            scaling_factors={"confidence_factor": signal.confidence_score},
        ))
    
    return sizing_results


def demo_risk_assessments():
    """Demonstrate risk assessments under different conditions."""
    
    print("=" * 60)
    print("ICEBERG DETECTION - RISK MANAGEMENT SYSTEM DEMO")
    print("=" * 60)
    
    # Create risk configuration
    risk_config = RiskConfig(
        max_position_size=Decimal("25000"),
        max_portfolio_allocation=0.05,  # 5% max per position
        max_symbol_allocation=0.03,     # 3% max per symbol
        max_daily_loss_percent=0.02,    # 2% daily loss limit
        max_drawdown_percent=0.10,      # 10% max drawdown
        max_consecutive_losses=5,
        circuit_breaker_loss_percent=0.05,  # 5% circuit breaker
    )
    
    # Initialize risk manager
    risk_manager = RiskManager(risk_config)
    
    # Get sample data
    signals = create_sample_signals()
    portfolio_states = create_sample_portfolio_states()
    sizing_results = create_sample_sizing_results(signals)
    
    # Market data for context
    market_data = {
        "market_depth": 150000.0,
        "spread_bps": 8.5,
        "volatility": 0.025,
    }
    
    print("\nRisk Configuration:")
    print(f"  Max Position Size: ${risk_config.max_position_size:,}")
    print(f"  Max Portfolio Allocation: {risk_config.max_portfolio_allocation:.1%}")
    print(f"  Max Daily Loss: {risk_config.max_daily_loss_percent:.1%}")
    print(f"  Max Drawdown: {risk_config.max_drawdown_percent:.1%}")
    
    # Test each signal against each portfolio state
    for state_name, portfolio_state in portfolio_states.items():
        print(f"\n{'='*50}")
        print(f"PORTFOLIO STATE: {state_name.upper()}")
        print(f"{'='*50}")
        print(f"Total Value: ${portfolio_state.total_value:,}")
        print(f"Available Capital: ${portfolio_state.available_capital:,}")
        print(f"Daily P&L: ${portfolio_state.daily_pnl:,} ({portfolio_state.daily_pnl_percent:.1%})")
        print(f"Max Drawdown: {portfolio_state.max_drawdown_percent:.1%}")
        print(f"Consecutive Losses: {portfolio_state.consecutive_losses}")
        
        if portfolio_state.position_values:
            print(f"Current Positions:")
            for symbol, value in portfolio_state.position_values.items():
                percent = float(value / portfolio_state.total_value)
                print(f"  {symbol}: ${value:,} ({percent:.1%})")
        
        for i, (signal, sizing_result) in enumerate(zip(signals, sizing_results)):
            print(f"\n{'-'*30}")
            print(f"SIGNAL {i+1}: {signal.symbol} {signal.signal_type.value.upper()}")
            print(f"{'-'*30}")
            print(f"Strength: {signal.strength.value}")
            print(f"Confidence: {signal.confidence_score:.1%}")
            print(f"Requested Size: ${sizing_result.recommended_size:,}")
            
            # Perform risk assessment
            assessment = risk_manager.assess_trade_risk(
                signal, sizing_result, portfolio_state, market_data
            )
            
            # Display results
            print(f"\nRisk Assessment:")
            print(f"  Result: {assessment.result.value.upper()}")
            print(f"  Risk Level: {assessment.risk_level.value.upper()}")
            print(f"  Risk Score: {assessment.risk_score:.3f}")
            print(f"  Original Size: ${assessment.original_size:,}")
            print(f"  Approved Size: ${assessment.recommended_size:,}")
            
            if assessment.size_adjustment_factor < 1.0:
                reduction = (1 - assessment.size_adjustment_factor) * 100
                print(f"  Size Reduction: {reduction:.1f}%")
            
            if assessment.violations:
                print(f"  Violations ({len(assessment.violations)}):")
                for violation in assessment.violations:
                    print(f"    - {violation.violation_type.value}: {violation.description}")
                    print(f"      Severity: {violation.severity.value}, Risk: {violation.risk_score:.2f}")
            
            if assessment.warnings:
                print(f"  Warnings ({len(assessment.warnings)}):")
                for warning in assessment.warnings:
                    print(f"    - {warning}")
            
            if assessment.risk_components:
                print(f"  Risk Components:")
                for component, score in assessment.risk_components.items():
                    print(f"    - {component}: {score:.3f}")
            
            print(f"  Reasoning: {assessment.reasoning}")
    
    print(f"\n{'='*60}")
    print("RISK MANAGER STATISTICS")
    print(f"{'='*60}")
    
    stats = risk_manager.get_risk_statistics()
    print(f"Total Assessments: {stats['total_assessments']}")
    print(f"Approvals: {stats['approvals']}")
    print(f"Reductions: {stats['reductions']}")
    print(f"Rejections: {stats['rejections']}")
    print(f"Average Risk Score: {stats['avg_risk_score']:.3f}")
    print(f"Total Violations: {stats['violation_count']}")
    
    # Show recent violations
    recent_violations = risk_manager.get_recent_violations(limit=5)
    if recent_violations:
        print(f"\nRecent Violations (last 5):")
        for violation in recent_violations:
            print(f"  - {violation.violation_type.value} ({violation.severity.value})")
            print(f"    {violation.symbol}: {violation.description}")


def demo_emergency_stop():
    """Demonstrate emergency stop functionality."""
    
    print(f"\n{'='*60}")
    print("EMERGENCY STOP DEMONSTRATION")
    print(f"{'='*60}")
    
    # Create risk manager with circuit breaker
    risk_config = RiskConfig(
        circuit_breaker_loss_percent=0.03,  # 3% circuit breaker
        enable_emergency_stop=True,
    )
    risk_manager = RiskManager(risk_config)
    
    # Create a signal
    signal = TradingSignal(
        symbol="BTCUSDT",
        exchange="binance",
        signal_type=SignalType.BUY,
        strength=SignalStrength.STRONG,
        confidence_score=0.8,
        reasoning="Test signal for emergency stop demo"
    )
    
    sizing_result = PositionSizingResult(
        recommended_size=Decimal("5000"),
        method_used=SizingMethod.FIXED,
        confidence_score=0.8,
    )
    
    # Normal portfolio
    normal_portfolio = PortfolioState(
        total_value=Decimal("100000"),
        available_capital=Decimal("50000"),
        daily_pnl=Decimal("0"),
        daily_pnl_percent=0.0,
    )
    
    print("\n1. Normal Operation:")
    assessment = risk_manager.assess_trade_risk(signal, sizing_result, normal_portfolio)
    print(f"   Result: {assessment.result.value}")
    print(f"   Emergency Stop Active: {risk_manager.emergency_stop_active}")
    
    # Manually activate emergency stop
    print("\n2. Manual Emergency Stop:")
    risk_manager.activate_emergency_stop("Manual test activation")
    assessment = risk_manager.assess_trade_risk(signal, sizing_result, normal_portfolio)
    print(f"   Result: {assessment.result.value}")
    print(f"   Emergency Stop Active: {risk_manager.emergency_stop_active}")
    print(f"   Recommended Size: ${assessment.recommended_size}")
    
    # Deactivate and test circuit breaker
    risk_manager.deactivate_emergency_stop()
    print(f"\n3. Circuit Breaker Trigger:")
    
    # Portfolio with large daily loss
    crisis_portfolio = PortfolioState(
        total_value=Decimal("97000"),  # Down 3%
        available_capital=Decimal("48500"),
        daily_pnl=Decimal("-3000"),
        daily_pnl_percent=-0.03,  # -3% triggers circuit breaker
    )
    
    assessment = risk_manager.assess_trade_risk(signal, sizing_result, crisis_portfolio)
    print(f"   Result: {assessment.result.value}")
    print(f"   Emergency Stop Active: {risk_manager.emergency_stop_active}")
    print(f"   Circuit Breaker Reason: Daily loss {crisis_portfolio.daily_pnl_percent:.1%} >= 3.0%")
    
    # Try another trade (should still be blocked)
    print(f"\n4. Subsequent Trade Attempt:")
    assessment = risk_manager.assess_trade_risk(signal, sizing_result, normal_portfolio)
    print(f"   Result: {assessment.result.value}")
    print(f"   Emergency Stop Still Active: {risk_manager.emergency_stop_active}")


def demo_custom_risk_config():
    """Demonstrate custom risk configurations."""
    
    print(f"\n{'='*60}")
    print("CUSTOM RISK CONFIGURATION DEMO")
    print(f"{'='*60}")
    
    # Conservative configuration
    conservative_config = RiskConfig(
        max_position_size=Decimal("5000"),
        max_portfolio_allocation=0.02,  # 2% max per position
        max_symbol_allocation=0.01,     # 1% max per symbol
        max_daily_loss_percent=0.005,   # 0.5% daily loss limit
        max_drawdown_percent=0.05,      # 5% max drawdown
        max_consecutive_losses=3,
    )
    
    # Aggressive configuration
    aggressive_config = RiskConfig(
        max_position_size=Decimal("50000"),
        max_portfolio_allocation=0.10,  # 10% max per position
        max_symbol_allocation=0.05,     # 5% max per symbol
        max_daily_loss_percent=0.05,    # 5% daily loss limit
        max_drawdown_percent=0.20,      # 20% max drawdown
        max_consecutive_losses=10,
    )
    
    configs = {
        "Conservative": conservative_config,
        "Aggressive": aggressive_config,
    }
    
    # Test signal
    signal = TradingSignal(
        symbol="BTCUSDT",
        exchange="binance",
        signal_type=SignalType.BUY,
        strength=SignalStrength.STRONG,
        confidence_score=0.8,
        reasoning="Test signal for configuration comparison"
    )
    
    sizing_result = PositionSizingResult(
        recommended_size=Decimal("8000"),  # Moderate size
        method_used=SizingMethod.VOLATILITY_ADJUSTED,
        confidence_score=0.8,
    )
    
    portfolio = PortfolioState(
        total_value=Decimal("100000"),
        available_capital=Decimal("50000"),
        daily_pnl=Decimal("-300"),
        daily_pnl_percent=-0.003,  # -0.3%
    )
    
    for config_name, config in configs.items():
        print(f"\n{config_name} Configuration:")
        print(f"  Max Position: ${config.max_position_size:,}")
        print(f"  Max Allocation: {config.max_portfolio_allocation:.1%}")
        print(f"  Daily Loss Limit: {config.max_daily_loss_percent:.2%}")
        
        risk_manager = RiskManager(config)
        assessment = risk_manager.assess_trade_risk(signal, sizing_result, portfolio)
        
        print(f"  Assessment Result: {assessment.result.value}")
        print(f"  Risk Score: {assessment.risk_score:.3f}")
        print(f"  Original Size: ${assessment.original_size:,}")
        print(f"  Approved Size: ${assessment.recommended_size:,}")
        
        if assessment.violations:
            print(f"  Violations: {len(assessment.violations)}")
            for violation in assessment.violations:
                print(f"    - {violation.violation_type.value}")


if __name__ == "__main__":
    try:
        # Run demonstrations
        demo_risk_assessments()
        demo_emergency_stop()
        demo_custom_risk_config()
        
        print(f"\n{'='*60}")
        print("RISK MANAGEMENT DEMO COMPLETED SUCCESSFULLY")
        print(f"{'='*60}")
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        raise