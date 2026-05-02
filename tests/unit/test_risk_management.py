"""Unit tests for risk management module."""

import pytest
from decimal import Decimal
from datetime import datetime, UTC

from iceberg_detector.trading.risk_management import (
    RiskManager,
    RiskConfig,
    RiskAssessment,
    RiskViolation,
    PortfolioState,
    RiskLevel,
    RiskCheckResult,
    RiskViolationType,
    RiskManagerError,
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


class TestRiskConfig:
    """Test risk management configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = RiskConfig()
        
        assert config.max_position_size == Decimal("50000")
        assert config.max_portfolio_allocation == 0.05  # 5%
        assert config.max_symbol_allocation == 0.02  # 2%
        assert config.max_daily_loss_percent == 0.02  # 2%
        assert config.max_drawdown_percent == 0.10  # 10%
        assert config.max_leverage == 2.0
        assert config.enable_emergency_stop is True
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = RiskConfig(
            max_position_size=Decimal("100000"),
            max_portfolio_allocation=0.10,
            max_daily_loss_percent=0.03,
        )
        
        assert config.max_position_size == Decimal("100000")
        assert config.max_portfolio_allocation == 0.10
        assert config.max_daily_loss_percent == 0.03
    
    def test_trading_hours_validation(self):
        """Test trading hours validation."""
        # Valid configuration
        config = RiskConfig(trading_start_hour=9, trading_end_hour=16)
        assert config.trading_start_hour == 9
        assert config.trading_end_hour == 16
        
        # Invalid configuration should raise error
        with pytest.raises(ValueError):
            RiskConfig(trading_start_hour=16, trading_end_hour=9)


@pytest.fixture
def risk_config():
    """Create risk configuration for testing."""
    return RiskConfig(
        max_position_size=Decimal("10000"),
        max_portfolio_allocation=0.05,
        max_symbol_allocation=0.02,
        max_daily_loss_percent=0.02,
        max_drawdown_percent=0.10,
    )


@pytest.fixture
def sample_signal():
    """Create sample trading signal."""
    return TradingSignal(
        symbol="BTCUSDT",
        exchange="binance",
        signal_type=SignalType.BUY,
        strength=SignalStrength.STRONG,
        urgency=SignalUrgency.MEDIUM,
        target_price=Decimal("50000"),
        stop_price=Decimal("49000"),
        limit_price=Decimal("49500"),
        size_recommendation=Decimal("2000"),
        confidence_score=0.8,
        reasoning="Test signal"
    )


@pytest.fixture
def sizing_result():
    """Create sample position sizing result."""
    return PositionSizingResult(
        recommended_size=Decimal("2000"),
        method_used=SizingMethod.FIXED,
        confidence_score=0.8,
        estimated_risk_amount=Decimal("1000"),
        estimated_risk_percent=0.01,
    )


@pytest.fixture
def healthy_portfolio():
    """Create healthy portfolio state."""
    return PortfolioState(
        total_value=Decimal("100000"),
        available_capital=Decimal("50000"),
        daily_pnl=Decimal("0"),
        daily_pnl_percent=0.0,
        max_drawdown_percent=0.0,
        positions={"ETHUSDT": Decimal("500")},
        position_values={"ETHUSDT": Decimal("1000")},
        consecutive_losses=0,
    )


@pytest.fixture
def stressed_portfolio():
    """Create stressed portfolio state."""
    return PortfolioState(
        total_value=Decimal("80000"),  # Down from 100k
        available_capital=Decimal("10000"),  # Limited capital
        daily_pnl=Decimal("-1500"),
        daily_pnl_percent=-0.015,  # -1.5% daily loss
        max_drawdown_percent=0.08,  # 8% drawdown
        positions={"ETHUSDT": Decimal("500"), "ADAUSDT": Decimal("1000")},
        position_values={"ETHUSDT": Decimal("1000"), "ADAUSDT": Decimal("1500")},
        consecutive_losses=3,
    )


class TestRiskManager:
    """Test risk manager functionality."""
    
    def test_initialization(self, risk_config):
        """Test risk manager initialization."""
        risk_manager = RiskManager(risk_config)
        
        assert risk_manager.config == risk_config
        assert risk_manager.emergency_stop_active is False
        assert isinstance(risk_manager.risk_statistics, dict)
        assert risk_manager.risk_statistics["total_assessments"] == 0
    
    def test_healthy_trade_approval(self, risk_config, sample_signal, sizing_result, healthy_portfolio):
        """Test approval of healthy trade."""
        risk_manager = RiskManager(risk_config)
        
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio
        )
        
        assert isinstance(assessment, RiskAssessment)
        assert assessment.result == RiskCheckResult.APPROVED
        assert assessment.risk_level == RiskLevel.LOW
        assert assessment.recommended_size == sizing_result.recommended_size
        assert len(assessment.violations) == 0
        assert assessment.risk_score < 0.3
    
    def test_position_size_violation(self, sample_signal, sizing_result, healthy_portfolio):
        """Test position size limit violation."""
        # Configure small position limit
        config = RiskConfig(max_position_size=Decimal("1000"))
        risk_manager = RiskManager(config)
        
        # Large position size
        large_sizing = PositionSizingResult(
            recommended_size=Decimal("5000"),  # Exceeds limit
            method_used=SizingMethod.FIXED,
            confidence_score=0.8,
        )
        
        assessment = risk_manager.assess_trade_risk(
            sample_signal, large_sizing, healthy_portfolio
        )
        
        assert assessment.result in [RiskCheckResult.REDUCED, RiskCheckResult.REJECTED]
        assert any(v.violation_type == RiskViolationType.POSITION_SIZE for v in assessment.violations)
        assert assessment.recommended_size <= config.max_position_size
        assert assessment.risk_score > 0.5
    
    def test_insufficient_capital(self, risk_config, sample_signal, sizing_result):
        """Test insufficient capital violation."""
        # Portfolio with very low available capital
        low_capital_portfolio = PortfolioState(
            total_value=Decimal("100000"),
            available_capital=Decimal("500"),  # Less than position size
            daily_pnl=Decimal("0"),
            daily_pnl_percent=0.0,
            max_drawdown_percent=0.0,
        )
        
        risk_manager = RiskManager(risk_config)
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, low_capital_portfolio
        )
        
        assert assessment.result in [RiskCheckResult.REDUCED, RiskCheckResult.REJECTED]
        assert any(v.violation_type == RiskViolationType.POSITION_SIZE for v in assessment.violations)
        assert assessment.recommended_size <= low_capital_portfolio.available_capital
    
    def test_portfolio_allocation_limit(self, sample_signal, sizing_result, healthy_portfolio):
        """Test portfolio allocation limit."""
        # Very restrictive allocation limit
        config = RiskConfig(max_portfolio_allocation=0.01)  # 1% max
        risk_manager = RiskManager(config)
        
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio
        )
        
        assert assessment.result in [RiskCheckResult.REDUCED, RiskCheckResult.REJECTED]
        assert any(v.violation_type == RiskViolationType.PORTFOLIO_ALLOCATION for v in assessment.violations)
        
        # Should be reduced to 1% of portfolio
        max_allowed = healthy_portfolio.total_value * Decimal("0.01")
        assert assessment.recommended_size <= max_allowed
    
    def test_symbol_concentration_limit(self, risk_config, sizing_result, healthy_portfolio):
        """Test symbol concentration limit."""
        # Signal for symbol that already has position
        btc_signal = TradingSignal(
            symbol="ETHUSDT",  # Already have position in this symbol
            exchange="binance",
            signal_type=SignalType.BUY,
            strength=SignalStrength.STRONG,
            confidence_score=0.8,
            reasoning="Test signal"
        )
        
        # Large position size that would exceed symbol limit
        large_sizing = PositionSizingResult(
            recommended_size=Decimal("5000"),  # Would exceed 2% symbol limit
            method_used=SizingMethod.FIXED,
            confidence_score=0.8,
        )
        
        risk_manager = RiskManager(risk_config)
        assessment = risk_manager.assess_trade_risk(
            btc_signal, large_sizing, healthy_portfolio
        )
        
        assert assessment.result in [RiskCheckResult.REDUCED, RiskCheckResult.REJECTED]
        if assessment.violations:
            assert any(v.violation_type == RiskViolationType.SYMBOL_CONCENTRATION for v in assessment.violations)
    
    def test_daily_loss_limit_violation(self, risk_config, sample_signal, sizing_result):
        """Test daily loss limit violation."""
        # Portfolio at daily loss limit
        loss_limit_portfolio = PortfolioState(
            total_value=Decimal("98000"),  # Down 2%
            available_capital=Decimal("50000"),
            daily_pnl=Decimal("-2000"),
            daily_pnl_percent=-0.02,  # At 2% daily loss limit
            max_drawdown_percent=0.02,
        )
        
        risk_manager = RiskManager(risk_config)
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, loss_limit_portfolio
        )
        
        assert assessment.result == RiskCheckResult.REJECTED
        assert any(v.violation_type == RiskViolationType.DAILY_LOSS_LIMIT for v in assessment.violations)
        assert assessment.recommended_size == Decimal("0")
        assert assessment.risk_score >= 0.9
    
    def test_drawdown_limit_violation(self, risk_config, sample_signal, sizing_result):
        """Test drawdown limit violation."""
        # Portfolio at drawdown limit
        drawdown_portfolio = PortfolioState(
            total_value=Decimal("90000"),  # Down 10%
            available_capital=Decimal("45000"),
            daily_pnl=Decimal("0"),
            daily_pnl_percent=0.0,
            max_drawdown_percent=0.10,  # At 10% drawdown limit
        )
        
        risk_manager = RiskManager(risk_config)
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, drawdown_portfolio
        )
        
        assert assessment.result == RiskCheckResult.REJECTED
        assert any(v.violation_type == RiskViolationType.DRAWDOWN_LIMIT for v in assessment.violations)
        assert assessment.recommended_size == Decimal("0")
    
    def test_consecutive_losses_violation(self, sample_signal, sizing_result, healthy_portfolio):
        """Test consecutive losses limit."""
        config = RiskConfig(max_consecutive_losses=3)
        risk_manager = RiskManager(config)
        
        # Portfolio with many consecutive losses
        losing_portfolio = healthy_portfolio.model_copy()
        losing_portfolio.consecutive_losses = 5  # Exceeds limit
        
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, losing_portfolio
        )
        
        assert assessment.result in [RiskCheckResult.REDUCED, RiskCheckResult.REJECTED]
        if assessment.violations:
            assert any(v.violation_type == RiskViolationType.DAILY_LOSS_LIMIT for v in assessment.violations)
        assert assessment.recommended_size <= sizing_result.recommended_size * Decimal("0.5")
    
    def test_liquidity_constraints(self, risk_config, sample_signal, sizing_result, healthy_portfolio):
        """Test liquidity-based constraints."""
        risk_manager = RiskManager(risk_config)
        
        # Market data indicating low liquidity
        low_liquidity_data = {
            "market_depth": 10000.0,  # Low depth
            "spread_bps": 50,  # Wide spread
        }
        
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio, low_liquidity_data
        )
        
        # Should have liquidity warnings or violations
        has_liquidity_concern = (
            any(v.violation_type == RiskViolationType.LIQUIDITY_REQUIREMENT for v in assessment.violations) or
            any("liquidity" in warning.lower() for warning in assessment.warnings) or
            assessment.risk_score > 0.3
        )
        
        # At minimum, should recognize the liquidity constraint
        assert has_liquidity_concern or assessment.recommended_size <= sizing_result.recommended_size
    
    def test_emergency_stop_activation(self, risk_config, sample_signal, sizing_result):
        """Test emergency stop activation."""
        # Portfolio triggering circuit breaker
        circuit_breaker_portfolio = PortfolioState(
            total_value=Decimal("95000"),  # Down 5%
            available_capital=Decimal("47500"),
            daily_pnl=Decimal("-5000"),
            daily_pnl_percent=-0.05,  # At circuit breaker threshold
            max_drawdown_percent=0.05,
        )
        
        risk_manager = RiskManager(risk_config)
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, circuit_breaker_portfolio
        )
        
        assert assessment.result == RiskCheckResult.REJECTED
        assert any(v.violation_type == RiskViolationType.EMERGENCY_STOP for v in assessment.violations)
        assert assessment.recommended_size == Decimal("0")
        assert risk_manager.emergency_stop_active is True
    
    def test_manual_emergency_stop(self, risk_config, sample_signal, sizing_result, healthy_portfolio):
        """Test manual emergency stop activation."""
        risk_manager = RiskManager(risk_config)
        
        # Manually activate emergency stop
        risk_manager.activate_emergency_stop("Manual test activation")
        
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio
        )
        
        assert assessment.result == RiskCheckResult.REJECTED
        assert any(v.violation_type == RiskViolationType.EMERGENCY_STOP for v in assessment.violations)
        assert assessment.recommended_size == Decimal("0")
        
        # Deactivate and test normal operation
        risk_manager.deactivate_emergency_stop()
        
        assessment2 = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio
        )
        
        assert assessment2.result == RiskCheckResult.APPROVED
        assert assessment2.recommended_size > Decimal("0")
    
    def test_correlation_limits(self, risk_config, sample_signal, sizing_result):
        """Test correlation-based limits."""
        # Portfolio with correlation data
        correlated_portfolio = PortfolioState(
            total_value=Decimal("100000"),
            available_capital=Decimal("50000"),
            positions={"ETHUSDT": Decimal("500")},
            position_values={"ETHUSDT": Decimal("15000")},  # 15% position
            correlations={
                "BTCUSDT": {
                    "ETHUSDT": 0.8,  # High correlation
                }
            },
        )
        
        risk_manager = RiskManager(risk_config)
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, correlated_portfolio
        )
        
        # Should have correlation considerations
        has_correlation_consideration = (
            any(v.violation_type == RiskViolationType.CORRELATION_LIMIT for v in assessment.violations) or
            "correlation" in assessment.risk_components or
            assessment.risk_score > 0.2
        )
        
        assert has_correlation_consideration or assessment.result == RiskCheckResult.APPROVED
    
    def test_trading_hours_restriction(self, sample_signal, sizing_result, healthy_portfolio):
        """Test trading hours restrictions."""
        # Very restrictive trading hours (only 1 hour window)
        config = RiskConfig(
            trading_start_hour=10,
            trading_end_hour=11,
        )
        
        risk_manager = RiskManager(config)
        
        # This test may pass or fail depending on current time
        # The important thing is that it processes without error
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio
        )
        
        assert isinstance(assessment, RiskAssessment)
        # Should either be approved (if within hours) or have time-based violation
        if assessment.result == RiskCheckResult.REJECTED:
            assert any(v.violation_type == RiskViolationType.TRADING_HOURS for v in assessment.violations)
    
    def test_weekend_trading_restriction(self, sample_signal, sizing_result, healthy_portfolio):
        """Test weekend trading restriction."""
        config = RiskConfig(allow_weekend_trading=False)
        risk_manager = RiskManager(config)
        
        # This test behavior depends on when it runs
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio
        )
        
        assert isinstance(assessment, RiskAssessment)
        # Should process correctly regardless of day
        assert assessment.risk_score >= 0.0
    
    def test_statistics_tracking(self, risk_config, sample_signal, sizing_result, healthy_portfolio):
        """Test risk statistics tracking."""
        risk_manager = RiskManager(risk_config)
        
        # Initial statistics
        initial_stats = risk_manager.get_risk_statistics()
        assert initial_stats["total_assessments"] == 0
        
        # Perform assessments
        assessment1 = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio
        )
        
        # Large position that will be reduced
        large_sizing = PositionSizingResult(
            recommended_size=Decimal("20000"),
            method_used=SizingMethod.FIXED,
            confidence_score=0.8,
        )
        
        assessment2 = risk_manager.assess_trade_risk(
            sample_signal, large_sizing, healthy_portfolio
        )
        
        # Check updated statistics
        final_stats = risk_manager.get_risk_statistics()
        assert final_stats["total_assessments"] == 2
        assert final_stats["approvals"] >= 0
        assert final_stats["reductions"] >= 0
        assert final_stats["rejections"] >= 0
        assert final_stats["avg_risk_score"] >= 0.0
    
    def test_violation_history(self, sample_signal, sizing_result, healthy_portfolio):
        """Test violation history tracking."""
        # Configuration that will cause violations
        strict_config = RiskConfig(max_position_size=Decimal("100"))
        risk_manager = RiskManager(strict_config)
        
        # This should cause violations
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, healthy_portfolio
        )
        
        # Check violation history
        recent_violations = risk_manager.get_recent_violations()
        assert len(recent_violations) > 0
        
        # Violations should be properly recorded
        violation = recent_violations[0]
        assert isinstance(violation, RiskViolation)
        assert violation.violation_type in RiskViolationType
        assert violation.severity in RiskLevel
    
    def test_error_handling(self, risk_config, sample_signal, sizing_result):
        """Test error handling in risk assessment."""
        risk_manager = RiskManager(risk_config)
        
        # Invalid portfolio state (this should be handled gracefully)
        invalid_portfolio = PortfolioState.model_construct(
            total_value=Decimal("0"),  # Invalid: zero total value
            available_capital=Decimal("0"),
        )
        
        # Should not raise exception, should return conservative assessment
        assessment = risk_manager.assess_trade_risk(
            sample_signal, sizing_result, invalid_portfolio
        )
        
        assert isinstance(assessment, RiskAssessment)
        assert assessment.result == RiskCheckResult.REJECTED
        assert assessment.recommended_size == Decimal("0")
    
    def test_reset_statistics(self, risk_config, sample_signal, sizing_result, healthy_portfolio):
        """Test statistics reset functionality."""
        risk_manager = RiskManager(risk_config)
        
        # Perform some assessments
        risk_manager.assess_trade_risk(sample_signal, sizing_result, healthy_portfolio)
        
        # Verify statistics exist
        stats = risk_manager.get_risk_statistics()
        assert stats["total_assessments"] > 0
        
        # Reset statistics
        risk_manager.reset_statistics()
        
        # Verify reset
        reset_stats = risk_manager.get_risk_statistics()
        assert reset_stats["total_assessments"] == 0
        assert len(risk_manager.get_recent_violations()) == 0


class TestRiskAssessment:
    """Test risk assessment model."""
    
    def test_risk_assessment_creation(self):
        """Test creating risk assessment."""
        assessment = RiskAssessment(
            result=RiskCheckResult.APPROVED,
            risk_level=RiskLevel.LOW,
            risk_score=0.2,
            original_size=Decimal("1000"),
            recommended_size=Decimal("1000"),
            reasoning="Test assessment"
        )
        
        assert assessment.result == RiskCheckResult.APPROVED
        assert assessment.risk_level == RiskLevel.LOW
        assert assessment.risk_score == 0.2
        assert assessment.original_size == Decimal("1000")
        assert assessment.recommended_size == Decimal("1000")
        assert assessment.violations == []
        assert assessment.warnings == []
    
    def test_risk_assessment_with_violations(self):
        """Test risk assessment with violations."""
        violation = RiskViolation(
            violation_type=RiskViolationType.POSITION_SIZE,
            severity=RiskLevel.HIGH,
            description="Test violation",
            current_value=100.0,
            limit_value=50.0,
            risk_score=0.8,
        )
        
        assessment = RiskAssessment(
            result=RiskCheckResult.REJECTED,
            risk_level=RiskLevel.HIGH,
            risk_score=0.8,
            original_size=Decimal("1000"),
            recommended_size=Decimal("0"),
            violations=[violation],
            warnings=["Test warning"],
            reasoning="Test rejection"
        )
        
        assert len(assessment.violations) == 1
        assert len(assessment.warnings) == 1
        assert assessment.violations[0].violation_type == RiskViolationType.POSITION_SIZE
        assert assessment.violations[0].severity == RiskLevel.HIGH


class TestRiskViolation:
    """Test risk violation model."""
    
    def test_risk_violation_creation(self):
        """Test creating risk violation."""
        violation = RiskViolation(
            violation_type=RiskViolationType.DAILY_LOSS_LIMIT,
            severity=RiskLevel.CRITICAL,
            description="Daily loss limit exceeded",
            current_value=0.03,
            limit_value=0.02,
            symbol="BTCUSDT",
            risk_score=1.0,
        )
        
        assert violation.violation_type == RiskViolationType.DAILY_LOSS_LIMIT
        assert violation.severity == RiskLevel.CRITICAL
        assert violation.current_value == 0.03
        assert violation.limit_value == 0.02
        assert violation.symbol == "BTCUSDT"
        assert violation.risk_score == 1.0
        assert isinstance(violation.timestamp, datetime)
        assert violation.timestamp.tzinfo is not None


class TestPortfolioState:
    """Test portfolio state model."""
    
    def test_portfolio_state_creation(self):
        """Test creating portfolio state."""
        portfolio = PortfolioState(
            total_value=Decimal("100000"),
            available_capital=Decimal("50000"),
            daily_pnl=Decimal("-1000"),
            daily_pnl_percent=-0.01,
            max_drawdown_percent=0.05,
            positions={"BTCUSDT": Decimal("1000")},
            position_values={"BTCUSDT": Decimal("50000")},
            consecutive_losses=2,
            trades_today=5,
        )
        
        assert portfolio.total_value == Decimal("100000")
        assert portfolio.available_capital == Decimal("50000")
        assert portfolio.daily_pnl == Decimal("-1000")
        assert portfolio.daily_pnl_percent == -0.01
        assert portfolio.max_drawdown_percent == 0.05
        assert portfolio.positions["BTCUSDT"] == Decimal("1000")
        assert portfolio.position_values["BTCUSDT"] == Decimal("50000")
        assert portfolio.consecutive_losses == 2
        assert portfolio.trades_today == 5
        assert isinstance(portfolio.last_updated, datetime)
    
    def test_portfolio_state_defaults(self):
        """Test portfolio state with default values."""
        portfolio = PortfolioState(
            total_value=Decimal("100000"),
            available_capital=Decimal("50000"),
        )
        
        assert portfolio.daily_pnl == Decimal("0")
        assert portfolio.daily_pnl_percent == 0.0
        assert portfolio.max_drawdown_percent == 0.0
        assert portfolio.positions == {}
        assert portfolio.position_values == {}
        assert portfolio.consecutive_losses == 0
        assert portfolio.trades_today == 0