#!/usr/bin/env python3
"""
Standalone test script for risk management system.
Tests the functionality without relying on pytest or complex imports.
"""

import sys
from pathlib import Path

# Add the src directory to the path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

# Now we can import the modules we need
from decimal import Decimal
from datetime import datetime, UTC

# Import our modules individually to avoid circular imports
import iceberg_detector.trading.risk_management as rm
import iceberg_detector.trading.signals as signals
import iceberg_detector.trading.position_sizing as ps


def test_basic_functionality():
    """Test basic risk management functionality."""
    
    print("Testing Risk Management System")
    print("=" * 40)
    
    # Test 1: Create risk configuration
    print("1. Testing RiskConfig creation...")
    try:
        config = rm.RiskConfig(
            max_position_size=Decimal("10000"),
            max_portfolio_allocation=0.05,
            max_daily_loss_percent=0.02
        )
        print(f"   ✓ Config created: max_position_size={config.max_position_size}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 2: Create portfolio state
    print("2. Testing PortfolioState creation...")
    try:
        portfolio = rm.PortfolioState(
            total_value=Decimal("100000"),
            available_capital=Decimal("50000"),
            daily_pnl=Decimal("500"),
            daily_pnl_percent=0.005
        )
        print(f"   ✓ Portfolio created: total_value={portfolio.total_value}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 3: Create trading signal
    print("3. Testing TradingSignal creation...")
    try:
        signal = signals.TradingSignal(
            symbol="BTCUSDT",
            exchange="binance",
            signal_type=signals.SignalType.BUY,
            strength=signals.SignalStrength.STRONG,
            confidence_score=0.8,
            reasoning="Test signal"
        )
        print(f"   ✓ Signal created: {signal.symbol} {signal.signal_type.value}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 4: Create position sizing result
    print("4. Testing PositionSizingResult creation...")
    try:
        sizing_result = ps.PositionSizingResult(
            recommended_size=Decimal("5000"),
            method_used=ps.SizingMethod.FIXED,
            confidence_score=0.8
        )
        print(f"   ✓ Sizing result created: size={sizing_result.recommended_size}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 5: Create risk manager
    print("5. Testing RiskManager creation...")
    try:
        risk_manager = rm.RiskManager(config)
        print(f"   ✓ Risk manager created: emergency_stop={risk_manager.emergency_stop_active}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 6: Perform risk assessment
    print("6. Testing risk assessment...")
    try:
        assessment = risk_manager.assess_trade_risk(
            signal, sizing_result, portfolio
        )
        print(f"   ✓ Assessment completed: result={assessment.result.value}")
        print(f"      Risk level: {assessment.risk_level.value}")
        print(f"      Risk score: {assessment.risk_score:.3f}")
        print(f"      Recommended size: {assessment.recommended_size}")
        print(f"      Violations: {len(assessment.violations)}")
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 7: Test constraint violations
    print("7. Testing constraint violations...")
    try:
        # Create a scenario that should trigger violations
        large_sizing = ps.PositionSizingResult(
            recommended_size=Decimal("50000"),  # Very large position
            method_used=ps.SizingMethod.FIXED,
            confidence_score=0.8
        )
        
        violated_assessment = risk_manager.assess_trade_risk(
            signal, large_sizing, portfolio
        )
        
        print(f"   ✓ Violation test completed: result={violated_assessment.result.value}")
        print(f"      Violations found: {len(violated_assessment.violations)}")
        if violated_assessment.violations:
            for violation in violated_assessment.violations:
                print(f"      - {violation.violation_type.value}: {violation.description}")
                
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 8: Test emergency stop
    print("8. Testing emergency stop...")
    try:
        risk_manager.activate_emergency_stop("Test activation")
        print(f"   ✓ Emergency stop activated: {risk_manager.emergency_stop_active}")
        
        emergency_assessment = risk_manager.assess_trade_risk(
            signal, sizing_result, portfolio
        )
        print(f"   ✓ Emergency assessment: result={emergency_assessment.result.value}")
        print(f"      Recommended size: {emergency_assessment.recommended_size}")
        
        risk_manager.deactivate_emergency_stop()
        print(f"   ✓ Emergency stop deactivated: {risk_manager.emergency_stop_active}")
        
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    # Test 9: Test statistics
    print("9. Testing statistics...")
    try:
        stats = risk_manager.get_risk_statistics()
        print(f"   ✓ Statistics retrieved: {stats['total_assessments']} assessments")
        print(f"      Approvals: {stats['approvals']}")
        print(f"      Rejections: {stats['rejections']}")
        print(f"      Avg risk score: {stats['avg_risk_score']:.3f}")
        
    except Exception as e:
        print(f"   ✗ Failed: {e}")
        return False
    
    print("\n🎉 All tests passed! Risk management system is working correctly.")
    return True


def test_edge_cases():
    """Test edge cases and error handling."""
    
    print("\nTesting Edge Cases")
    print("=" * 40)
    
    config = rm.RiskConfig()
    risk_manager = rm.RiskManager(config)
    
    # Test with zero portfolio value
    print("1. Testing zero portfolio value...")
    try:
        zero_portfolio = rm.PortfolioState(
            total_value=Decimal("0"),
            available_capital=Decimal("0")
        )
        
        signal = signals.TradingSignal(
            symbol="BTCUSDT",
            exchange="binance",
            signal_type=signals.SignalType.BUY,
            strength=signals.SignalStrength.STRONG,
            confidence_score=0.8,
            reasoning="Test signal"
        )
        
        sizing_result = ps.PositionSizingResult(
            recommended_size=Decimal("1000"),
            method_used=ps.SizingMethod.FIXED,
            confidence_score=0.8
        )
        
        assessment = risk_manager.assess_trade_risk(signal, sizing_result, zero_portfolio)
        print(f"   ✓ Zero portfolio handled: result={assessment.result.value}")
        
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    
    # Test with extreme loss portfolio
    print("2. Testing extreme loss scenario...")
    try:
        loss_portfolio = rm.PortfolioState(
            total_value=Decimal("90000"),
            available_capital=Decimal("45000"),
            daily_pnl=Decimal("-10000"),
            daily_pnl_percent=-0.10,  # -10% daily loss
            max_drawdown_percent=0.10
        )
        
        assessment = risk_manager.assess_trade_risk(signal, sizing_result, loss_portfolio)
        print(f"   ✓ Extreme loss handled: result={assessment.result.value}")
        print(f"      Risk score: {assessment.risk_score:.3f}")
        
    except Exception as e:
        print(f"   ✗ Failed: {e}")
    
    print("✓ Edge case testing completed.")


if __name__ == "__main__":
    try:
        success = test_basic_functionality()
        if success:
            test_edge_cases()
        
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)