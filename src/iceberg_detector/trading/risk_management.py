"""Risk management system for iceberg detection trading.

This module provides comprehensive risk management controls including position limits,
drawdown management, correlation limits, and real-time risk monitoring to ensure
safe trading operations.
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .signals import TradingSignal, SignalType
from .position_sizing import PositionSizingResult

logger = logging.getLogger(__name__)


class RiskLevel(str, Enum):
    """Risk level classifications."""
    
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RiskCheckResult(str, Enum):
    """Results of risk checks."""
    
    APPROVED = "approved"
    REJECTED = "rejected"
    REDUCED = "reduced"
    WARNING = "warning"


class RiskViolationType(str, Enum):
    """Types of risk violations."""
    
    POSITION_SIZE = "position_size"
    PORTFOLIO_ALLOCATION = "portfolio_allocation"
    SYMBOL_CONCENTRATION = "symbol_concentration"
    SECTOR_CONCENTRATION = "sector_concentration"
    DAILY_LOSS_LIMIT = "daily_loss_limit"
    DRAWDOWN_LIMIT = "drawdown_limit"
    VOLATILITY_LIMIT = "volatility_limit"
    CORRELATION_LIMIT = "correlation_limit"
    LEVERAGE_LIMIT = "leverage_limit"
    LIQUIDITY_REQUIREMENT = "liquidity_requirement"
    TRADING_HOURS = "trading_hours"
    EMERGENCY_STOP = "emergency_stop"


class RiskConfig(BaseModel):
    """Risk management configuration."""
    
    # Position limits
    max_position_size: Decimal = Field(default=Decimal("50000"), gt=0)
    max_portfolio_allocation: float = Field(default=0.05, gt=0, le=1.0)  # 5% max per position
    max_symbol_allocation: float = Field(default=0.02, gt=0, le=1.0)  # 2% max per symbol
    max_sector_allocation: float = Field(default=0.15, gt=0, le=1.0)  # 15% max per sector
    
    # Loss limits
    max_daily_loss_percent: float = Field(default=0.02, gt=0, le=1.0)  # 2% daily loss limit
    max_drawdown_percent: float = Field(default=0.10, gt=0, le=1.0)  # 10% max drawdown
    max_consecutive_losses: int = Field(default=5, gt=0)
    
    # Leverage and margin
    max_leverage: float = Field(default=2.0, gt=1.0)
    margin_requirement: float = Field(default=0.5, gt=0, le=1.0)  # 50% margin
    
    # Volatility controls
    max_portfolio_volatility: float = Field(default=0.15, gt=0)  # 15% annualized
    volatility_lookback_days: int = Field(default=30, gt=0)
    
    # Correlation controls
    max_correlation_exposure: float = Field(default=0.3, gt=0, le=1.0)  # 30% to correlated assets
    correlation_threshold: float = Field(default=0.7, gt=0, le=1.0)
    correlation_lookback_days: int = Field(default=60, gt=0)
    
    # Liquidity requirements
    min_market_depth_ratio: float = Field(default=0.05, gt=0)  # Position < 5% of market depth
    max_market_impact_bps: int = Field(default=20, gt=0)  # Max 20bps market impact
    
    # Time-based controls
    trading_start_hour: int = Field(default=0, ge=0, le=23)  # UTC hours
    trading_end_hour: int = Field(default=23, ge=0, le=23)
    allow_weekend_trading: bool = Field(default=True)
    
    # Emergency controls
    enable_emergency_stop: bool = Field(default=True)
    circuit_breaker_loss_percent: float = Field(default=0.05, gt=0)  # 5% circuit breaker
    
    # Alert thresholds
    warning_drawdown_percent: float = Field(default=0.05, gt=0)  # 5% warning level
    warning_daily_loss_percent: float = Field(default=0.01, gt=0)  # 1% warning level
    
    @field_validator("trading_end_hour")
    @classmethod
    def validate_trading_hours(cls, v: int, info) -> int:
        """Validate trading hours."""
        if "trading_start_hour" in info.data and v < info.data["trading_start_hour"]:
            raise ValueError("trading_end_hour must be >= trading_start_hour")
        return v


class RiskViolation(BaseModel):
    """A risk management violation."""
    
    violation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    
    violation_type: RiskViolationType = Field(..., description="Type of violation")
    severity: RiskLevel = Field(..., description="Severity level")
    
    description: str = Field(..., description="Human-readable description")
    current_value: float = Field(..., description="Current metric value")
    limit_value: float = Field(..., description="Limit that was violated")
    
    # Associated trade/signal
    signal_id: str | None = Field(None, description="Related signal ID")
    symbol: str | None = Field(None, description="Related symbol")
    
    # Risk metrics
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Risk score for violation")
    
    # Additional context
    metadata: dict[str, Any] = Field(default_factory=dict)


class RiskAssessment(BaseModel):
    """Complete risk assessment for a trading decision."""
    
    assessment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    
    # Assessment result
    result: RiskCheckResult = Field(..., description="Overall assessment result")
    risk_level: RiskLevel = Field(..., description="Assessed risk level")
    risk_score: float = Field(..., ge=0.0, le=1.0, description="Composite risk score")
    
    # Original and adjusted recommendations
    original_size: Decimal = Field(..., description="Original position size")
    recommended_size: Decimal = Field(..., description="Risk-adjusted position size")
    size_adjustment_factor: float = Field(default=1.0, description="Size adjustment applied")
    
    # Violations and warnings
    violations: list[RiskViolation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    
    # Risk breakdown
    risk_components: dict[str, float] = Field(default_factory=dict)
    
    # Market context
    market_conditions: dict[str, Any] = Field(default_factory=dict)
    
    # Reasoning
    reasoning: str = Field(..., description="Assessment reasoning")


class PortfolioState(BaseModel):
    """Current portfolio state for risk calculations."""
    
    # Portfolio metrics
    total_value: Decimal = Field(..., gt=0)
    available_capital: Decimal = Field(..., ge=0)
    used_margin: Decimal = Field(default=Decimal("0"), ge=0)
    
    # Performance metrics
    daily_pnl: Decimal = Field(default=Decimal("0"))
    daily_pnl_percent: float = Field(default=0.0)
    max_drawdown: Decimal = Field(default=Decimal("0"), ge=0)
    max_drawdown_percent: float = Field(default=0.0, ge=0)
    
    # Position data
    positions: dict[str, Decimal] = Field(default_factory=dict)  # symbol -> size
    position_values: dict[str, Decimal] = Field(default_factory=dict)  # symbol -> value
    
    # Sector/correlation data
    sector_exposures: dict[str, Decimal] = Field(default_factory=dict)  # sector -> exposure
    correlations: dict[str, dict[str, float]] = Field(default_factory=dict)  # correlations matrix
    
    # Risk metrics
    portfolio_volatility: float = Field(default=0.0, ge=0)
    beta: float = Field(default=1.0)
    var_95: Decimal = Field(default=Decimal("0"))  # 95% Value at Risk
    
    # Trading statistics
    consecutive_losses: int = Field(default=0, ge=0)
    trades_today: int = Field(default=0, ge=0)
    
    # Timestamps
    last_updated: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RiskManager:
    """Comprehensive risk management system."""
    
    def __init__(self, config: RiskConfig | None = None):
        """Initialize risk manager.
        
        Args:
            config: Risk management configuration
        """
        self.config = config or RiskConfig()
        self.emergency_stop_active = False
        self.risk_overrides = {}  # For temporary risk parameter adjustments
        
        # Risk monitoring
        self.violation_history: list[RiskViolation] = []
        self.assessment_history: list[RiskAssessment] = []
        
        # Performance tracking
        self.risk_statistics = {
            "total_assessments": 0,
            "approvals": 0,
            "rejections": 0,
            "reductions": 0,
            "avg_risk_score": 0.0,
            "violation_count": 0,
        }
        
        logger.info(f"Initialized risk manager with config: {config}")
    
    def assess_trade_risk(
        self,
        signal: TradingSignal,
        sizing_result: PositionSizingResult,
        portfolio_state: PortfolioState,
        market_data: dict[str, Any] | None = None
    ) -> RiskAssessment:
        """Perform comprehensive risk assessment for a trade.
        
        Args:
            signal: Trading signal to assess
            sizing_result: Position sizing recommendation
            portfolio_state: Current portfolio state
            market_data: Additional market data
            
        Returns:
            Risk assessment with decision and adjustments
        """
        try:
            assessment_start = datetime.now(UTC)
            violations = []
            warnings = []
            risk_components = {}
            
            original_size = sizing_result.recommended_size
            adjusted_size = original_size
            adjustment_factor = 1.0
            
            # Check emergency stop
            if self._is_emergency_stop_active(portfolio_state):
                violations.append(RiskViolation(
                    violation_type=RiskViolationType.EMERGENCY_STOP,
                    severity=RiskLevel.CRITICAL,
                    description="Emergency stop is active - all trading suspended",
                    current_value=float(abs(portfolio_state.daily_pnl_percent)),
                    limit_value=self.config.circuit_breaker_loss_percent,
                    signal_id=signal.signal_id,
                    symbol=signal.symbol,
                    risk_score=1.0,
                ))
            
            # Position size checks
            size_risk = self._check_position_size(original_size, signal, portfolio_state)
            if size_risk:
                violations.extend(size_risk["violations"])
                warnings.extend(size_risk["warnings"])
                risk_components["position_size"] = size_risk["risk_score"]
                if size_risk["adjustment_factor"] < adjustment_factor:
                    adjustment_factor = size_risk["adjustment_factor"]
            
            # Portfolio allocation checks
            allocation_risk = self._check_portfolio_allocation(
                original_size, signal, portfolio_state, market_data
            )
            if allocation_risk:
                violations.extend(allocation_risk["violations"])
                warnings.extend(allocation_risk["warnings"])
                risk_components["allocation"] = allocation_risk["risk_score"]
                if allocation_risk["adjustment_factor"] < adjustment_factor:
                    adjustment_factor = allocation_risk["adjustment_factor"]
            
            # Liquidity checks
            liquidity_risk = self._check_liquidity(original_size, signal, market_data)
            if liquidity_risk:
                violations.extend(liquidity_risk["violations"])
                warnings.extend(liquidity_risk["warnings"])
                risk_components["liquidity"] = liquidity_risk["risk_score"]
                if liquidity_risk["adjustment_factor"] < adjustment_factor:
                    adjustment_factor = liquidity_risk["adjustment_factor"]
            
            # Drawdown and loss limit checks
            drawdown_risk = self._check_drawdown_limits(signal, portfolio_state)
            if drawdown_risk:
                violations.extend(drawdown_risk["violations"])
                warnings.extend(drawdown_risk["warnings"])
                risk_components["drawdown"] = drawdown_risk["risk_score"]
                if drawdown_risk["adjustment_factor"] < adjustment_factor:
                    adjustment_factor = drawdown_risk["adjustment_factor"]
            
            # Correlation checks
            correlation_risk = self._check_correlation_limits(
                signal, portfolio_state, market_data
            )
            if correlation_risk:
                violations.extend(correlation_risk["violations"])
                warnings.extend(correlation_risk["warnings"])
                risk_components["correlation"] = correlation_risk["risk_score"]
                if correlation_risk["adjustment_factor"] < adjustment_factor:
                    adjustment_factor = correlation_risk["adjustment_factor"]
            
            # Time-based checks
            time_risk = self._check_trading_hours()
            if time_risk:
                violations.extend(time_risk["violations"])
                warnings.extend(time_risk["warnings"])
                risk_components["timing"] = time_risk["risk_score"]
            
            # Apply size adjustment
            adjusted_size = original_size * Decimal(str(adjustment_factor))
            
            # Determine overall result
            if any(v.severity == RiskLevel.CRITICAL for v in violations):
                result = RiskCheckResult.REJECTED
                risk_level = RiskLevel.CRITICAL
                adjusted_size = Decimal("0")
            elif violations:
                if adjustment_factor < 1.0:
                    result = RiskCheckResult.REDUCED
                else:
                    result = RiskCheckResult.REJECTED
                risk_level = max((v.severity for v in violations), key=lambda x: ["low", "medium", "high", "critical"].index(x.value))
            elif warnings:
                result = RiskCheckResult.WARNING
                risk_level = RiskLevel.MEDIUM
            else:
                result = RiskCheckResult.APPROVED
                risk_level = RiskLevel.LOW
            
            # Calculate composite risk score
            risk_score = self._calculate_composite_risk_score(risk_components, violations)
            
            # Generate reasoning
            reasoning = self._generate_risk_reasoning(
                result, violations, warnings, adjustment_factor, risk_score
            )
            
            # Create assessment
            assessment = RiskAssessment(
                result=result,
                risk_level=risk_level,
                risk_score=risk_score,
                original_size=original_size,
                recommended_size=adjusted_size,
                size_adjustment_factor=adjustment_factor,
                violations=violations,
                warnings=warnings,
                risk_components=risk_components,
                market_conditions=market_data or {},
                reasoning=reasoning,
            )
            
            # Record assessment and update statistics
            self._record_assessment(assessment)
            
            logger.info(
                f"Risk assessment completed for {signal.symbol}: "
                f"{result.value} (risk_score={risk_score:.3f}, "
                f"adjustment={adjustment_factor:.3f})"
            )
            
            return assessment
            
        except Exception as e:
            logger.error(f"Risk assessment failed for {signal.symbol}: {e}")
            # Return conservative assessment on error
            return RiskAssessment(
                result=RiskCheckResult.REJECTED,
                risk_level=RiskLevel.CRITICAL,
                risk_score=1.0,
                original_size=sizing_result.recommended_size,
                recommended_size=Decimal("0"),
                violations=[RiskViolation(
                    violation_type=RiskViolationType.EMERGENCY_STOP,
                    severity=RiskLevel.CRITICAL,
                    description=f"Risk assessment error: {e}",
                    current_value=1.0,
                    limit_value=0.0,
                    signal_id=signal.signal_id,
                    symbol=signal.symbol,
                    risk_score=1.0,
                )],
                reasoning=f"Risk assessment failed with error: {e}",
            )
    
    def _check_position_size(
        self,
        position_size: Decimal,
        signal: TradingSignal,
        portfolio_state: PortfolioState
    ) -> dict[str, Any] | None:
        """Check position size limits.
        
        Args:
            position_size: Proposed position size
            signal: Trading signal
            portfolio_state: Portfolio state
            
        Returns:
            Risk check result or None if no issues
        """
        violations = []
        warnings = []
        adjustment_factor = 1.0
        risk_score = 0.0
        
        # Basic position size limit
        if position_size > self.config.max_position_size:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.POSITION_SIZE,
                severity=RiskLevel.HIGH,
                description=f"Position size {position_size} exceeds maximum {self.config.max_position_size}",
                current_value=float(position_size),
                limit_value=float(self.config.max_position_size),
                signal_id=signal.signal_id,
                symbol=signal.symbol,
                risk_score=0.8,
            ))
            adjustment_factor = min(adjustment_factor, float(self.config.max_position_size / position_size))
            risk_score = 0.8
        
        # Check available capital
        if position_size > portfolio_state.available_capital:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.POSITION_SIZE,
                severity=RiskLevel.CRITICAL,
                description=f"Insufficient capital: need {position_size}, have {portfolio_state.available_capital}",
                current_value=float(position_size),
                limit_value=float(portfolio_state.available_capital),
                signal_id=signal.signal_id,
                symbol=signal.symbol,
                risk_score=1.0,
            ))
            if portfolio_state.available_capital > 0:
                adjustment_factor = min(adjustment_factor, float(portfolio_state.available_capital / position_size))
            else:
                adjustment_factor = 0.0
            risk_score = max(risk_score, 1.0)
        
        if violations or warnings or risk_score > 0:
            return {
                "violations": violations,
                "warnings": warnings,
                "adjustment_factor": adjustment_factor,
                "risk_score": risk_score,
            }
        
        return None
    
    def _check_portfolio_allocation(
        self,
        position_size: Decimal,
        signal: TradingSignal,
        portfolio_state: PortfolioState,
        market_data: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Check portfolio allocation limits.
        
        Args:
            position_size: Proposed position size
            signal: Trading signal
            portfolio_state: Portfolio state
            market_data: Market data
            
        Returns:
            Risk check result or None if no issues
        """
        violations = []
        warnings = []
        adjustment_factor = 1.0
        risk_score = 0.0
        
        # Calculate position as percentage of portfolio
        position_percent = float(position_size / portfolio_state.total_value)
        
        # Portfolio allocation limit
        if position_percent > self.config.max_portfolio_allocation:
            severity = RiskLevel.HIGH if position_percent > self.config.max_portfolio_allocation * 1.5 else RiskLevel.MEDIUM
            violations.append(RiskViolation(
                violation_type=RiskViolationType.PORTFOLIO_ALLOCATION,
                severity=severity,
                description=f"Position allocation {position_percent:.1%} exceeds limit {self.config.max_portfolio_allocation:.1%}",
                current_value=position_percent,
                limit_value=self.config.max_portfolio_allocation,
                signal_id=signal.signal_id,
                symbol=signal.symbol,
                risk_score=0.7 if severity == RiskLevel.HIGH else 0.5,
            ))
            adjustment_factor = min(adjustment_factor, self.config.max_portfolio_allocation / position_percent)
            risk_score = 0.7 if severity == RiskLevel.HIGH else 0.5
        
        # Symbol concentration limit
        existing_position = portfolio_state.position_values.get(signal.symbol, Decimal("0"))
        total_symbol_value = existing_position + position_size
        symbol_percent = float(total_symbol_value / portfolio_state.total_value)
        
        if symbol_percent > self.config.max_symbol_allocation:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.SYMBOL_CONCENTRATION,
                severity=RiskLevel.MEDIUM,
                description=f"Symbol allocation {symbol_percent:.1%} exceeds limit {self.config.max_symbol_allocation:.1%}",
                current_value=symbol_percent,
                limit_value=self.config.max_symbol_allocation,
                signal_id=signal.signal_id,
                symbol=signal.symbol,
                risk_score=0.6,
            ))
            # Calculate how much we can actually add to this symbol
            available_allocation = self.config.max_symbol_allocation - float(existing_position / portfolio_state.total_value)
            if available_allocation > 0:
                max_additional = portfolio_state.total_value * Decimal(str(available_allocation))
                adjustment_factor = min(adjustment_factor, float(max_additional / position_size))
            else:
                adjustment_factor = 0.0
            risk_score = max(risk_score, 0.6)
        
        if violations or warnings or risk_score > 0:
            return {
                "violations": violations,
                "warnings": warnings,
                "adjustment_factor": adjustment_factor,
                "risk_score": risk_score,
            }
        
        return None
    
    def _check_liquidity(
        self,
        position_size: Decimal,
        signal: TradingSignal,
        market_data: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Check liquidity requirements.
        
        Args:
            position_size: Proposed position size
            signal: Trading signal
            market_data: Market data
            
        Returns:
            Risk check result or None if no issues
        """
        if not market_data:
            return None
        
        violations = []
        warnings = []
        adjustment_factor = 1.0
        risk_score = 0.0
        
        # Market depth check
        market_depth = market_data.get("market_depth")
        if market_depth:
            depth_ratio = float(position_size) / market_depth
            if depth_ratio > self.config.min_market_depth_ratio:
                severity = RiskLevel.HIGH if depth_ratio > 0.2 else RiskLevel.MEDIUM
                violations.append(RiskViolation(
                    violation_type=RiskViolationType.LIQUIDITY_REQUIREMENT,
                    severity=severity,
                    description=f"Position size {depth_ratio:.1%} of market depth exceeds {self.config.min_market_depth_ratio:.1%} limit",
                    current_value=depth_ratio,
                    limit_value=self.config.min_market_depth_ratio,
                    signal_id=signal.signal_id,
                    symbol=signal.symbol,
                    risk_score=0.8 if severity == RiskLevel.HIGH else 0.5,
                ))
                adjustment_factor = min(adjustment_factor, self.config.min_market_depth_ratio / depth_ratio)
                risk_score = 0.8 if severity == RiskLevel.HIGH else 0.5
        
        # Market impact check
        spread_bps = market_data.get("spread_bps", 0)
        if spread_bps > self.config.max_market_impact_bps:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.LIQUIDITY_REQUIREMENT,
                severity=RiskLevel.MEDIUM,
                description=f"Spread {spread_bps}bps exceeds maximum impact {self.config.max_market_impact_bps}bps",
                current_value=spread_bps,
                limit_value=self.config.max_market_impact_bps,
                signal_id=signal.signal_id,
                symbol=signal.symbol,
                risk_score=0.4,
            ))
            risk_score = max(risk_score, 0.4)
        
        if violations or warnings or risk_score > 0:
            return {
                "violations": violations,
                "warnings": warnings,
                "adjustment_factor": adjustment_factor,
                "risk_score": risk_score,
            }
        
        return None
    
    def _check_drawdown_limits(
        self,
        signal: TradingSignal,
        portfolio_state: PortfolioState
    ) -> dict[str, Any] | None:
        """Check drawdown and loss limits.
        
        Args:
            signal: Trading signal
            portfolio_state: Portfolio state
            
        Returns:
            Risk check result or None if no issues
        """
        violations = []
        warnings = []
        adjustment_factor = 1.0
        risk_score = 0.0
        
        # Daily loss limit check
        if abs(portfolio_state.daily_pnl_percent) >= self.config.max_daily_loss_percent:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.DAILY_LOSS_LIMIT,
                severity=RiskLevel.CRITICAL,
                description=f"Daily loss {abs(portfolio_state.daily_pnl_percent):.1%} exceeds limit {self.config.max_daily_loss_percent:.1%}",
                current_value=abs(portfolio_state.daily_pnl_percent),
                limit_value=self.config.max_daily_loss_percent,
                signal_id=signal.signal_id,
                symbol=signal.symbol,
                risk_score=1.0,
            ))
            adjustment_factor = 0.0  # No trading on daily loss limit
            risk_score = 1.0
        elif abs(portfolio_state.daily_pnl_percent) >= self.config.warning_daily_loss_percent:
            warnings.append(f"Daily loss approaching limit: {abs(portfolio_state.daily_pnl_percent):.1%}")
            risk_score = 0.3
        
        # Drawdown limit check
        if portfolio_state.max_drawdown_percent >= self.config.max_drawdown_percent:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.DRAWDOWN_LIMIT,
                severity=RiskLevel.CRITICAL,
                description=f"Drawdown {portfolio_state.max_drawdown_percent:.1%} exceeds limit {self.config.max_drawdown_percent:.1%}",
                current_value=portfolio_state.max_drawdown_percent,
                limit_value=self.config.max_drawdown_percent,
                signal_id=signal.signal_id,
                symbol=signal.symbol,
                risk_score=1.0,
            ))
            adjustment_factor = 0.0  # No trading on drawdown limit
            risk_score = 1.0
        elif portfolio_state.max_drawdown_percent >= self.config.warning_drawdown_percent:
            warnings.append(f"Drawdown approaching limit: {portfolio_state.max_drawdown_percent:.1%}")
            risk_score = max(risk_score, 0.4)
        
        # Consecutive losses check
        if portfolio_state.consecutive_losses >= self.config.max_consecutive_losses:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.DAILY_LOSS_LIMIT,
                severity=RiskLevel.HIGH,
                description=f"Consecutive losses {portfolio_state.consecutive_losses} exceeds limit {self.config.max_consecutive_losses}",
                current_value=portfolio_state.consecutive_losses,
                limit_value=self.config.max_consecutive_losses,
                signal_id=signal.signal_id,
                symbol=signal.symbol,
                risk_score=0.7,
            ))
            adjustment_factor = min(adjustment_factor, 0.5)  # Reduce size after many losses
            risk_score = max(risk_score, 0.7)
        
        if violations or warnings or risk_score > 0:
            return {
                "violations": violations,
                "warnings": warnings,
                "adjustment_factor": adjustment_factor,
                "risk_score": risk_score,
            }
        
        return None
    
    def _check_correlation_limits(
        self,
        signal: TradingSignal,
        portfolio_state: PortfolioState,
        market_data: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        """Check correlation exposure limits.
        
        Args:
            signal: Trading signal
            portfolio_state: Portfolio state
            market_data: Market data
            
        Returns:
            Risk check result or None if no issues
        """
        violations = []
        warnings = []
        adjustment_factor = 1.0
        risk_score = 0.0
        
        # Check correlations if available
        if signal.symbol in portfolio_state.correlations:
            correlations = portfolio_state.correlations[signal.symbol]
            
            # Calculate exposure to correlated assets
            correlated_exposure = Decimal("0")
            for other_symbol, correlation in correlations.items():
                if abs(correlation) >= self.config.correlation_threshold:
                    exposure = portfolio_state.position_values.get(other_symbol, Decimal("0"))
                    correlated_exposure += exposure
            
            # Check if adding this position would exceed correlation limit
            total_exposure = correlated_exposure + signal.size_recommendation or Decimal("0")
            exposure_percent = float(total_exposure / portfolio_state.total_value)
            
            if exposure_percent > self.config.max_correlation_exposure:
                violations.append(RiskViolation(
                    violation_type=RiskViolationType.CORRELATION_LIMIT,
                    severity=RiskLevel.MEDIUM,
                    description=f"Correlated exposure {exposure_percent:.1%} exceeds limit {self.config.max_correlation_exposure:.1%}",
                    current_value=exposure_percent,
                    limit_value=self.config.max_correlation_exposure,
                    signal_id=signal.signal_id,
                    symbol=signal.symbol,
                    risk_score=0.5,
                ))
                
                # Calculate adjustment to stay within limit
                max_additional = (portfolio_state.total_value * Decimal(str(self.config.max_correlation_exposure))) - correlated_exposure
                if max_additional > 0 and signal.size_recommendation:
                    adjustment_factor = min(adjustment_factor, float(max_additional / signal.size_recommendation))
                else:
                    adjustment_factor = 0.0
                risk_score = 0.5
        
        if violations or warnings or risk_score > 0:
            return {
                "violations": violations,
                "warnings": warnings,
                "adjustment_factor": adjustment_factor,
                "risk_score": risk_score,
            }
        
        return None
    
    def _check_trading_hours(self) -> dict[str, Any] | None:
        """Check trading hours restrictions.
        
        Returns:
            Risk check result or None if no issues
        """
        violations = []
        warnings = []
        risk_score = 0.0
        
        now = datetime.now(UTC)
        current_hour = now.hour
        is_weekend = now.weekday() >= 5  # Saturday = 5, Sunday = 6
        
        # Weekend trading check
        if is_weekend and not self.config.allow_weekend_trading:
            violations.append(RiskViolation(
                violation_type=RiskViolationType.TRADING_HOURS,
                severity=RiskLevel.HIGH,
                description="Weekend trading is not allowed",
                current_value=1.0,
                limit_value=0.0,
                risk_score=0.8,
            ))
            risk_score = 0.8
        
        # Trading hours check
        if (self.config.trading_start_hour <= self.config.trading_end_hour and 
            not (self.config.trading_start_hour <= current_hour <= self.config.trading_end_hour)):
            violations.append(RiskViolation(
                violation_type=RiskViolationType.TRADING_HOURS,
                severity=RiskLevel.MEDIUM,
                description=f"Trading outside allowed hours ({self.config.trading_start_hour}-{self.config.trading_end_hour} UTC)",
                current_value=current_hour,
                limit_value=self.config.trading_end_hour,
                risk_score=0.6,
            ))
            risk_score = 0.6
        
        if violations or warnings or risk_score > 0:
            return {
                "violations": violations,
                "warnings": warnings,
                "adjustment_factor": 0.0 if violations else 1.0,
                "risk_score": risk_score,
            }
        
        return None
    
    def _is_emergency_stop_active(self, portfolio_state: PortfolioState) -> bool:
        """Check if emergency stop should be activated.
        
        Args:
            portfolio_state: Portfolio state
            
        Returns:
            True if emergency stop should be active
        """
        if not self.config.enable_emergency_stop:
            return False
        
        # Check if manually activated
        if self.emergency_stop_active:
            return True
        
        # Check circuit breaker conditions
        if abs(portfolio_state.daily_pnl_percent) >= self.config.circuit_breaker_loss_percent:
            self.emergency_stop_active = True
            logger.critical(
                f"Emergency stop activated due to circuit breaker: "
                f"daily loss {abs(portfolio_state.daily_pnl_percent):.1%} >= "
                f"{self.config.circuit_breaker_loss_percent:.1%}"
            )
            return True
        
        return False
    
    def _calculate_composite_risk_score(
        self,
        risk_components: dict[str, float],
        violations: list[RiskViolation]
    ) -> float:
        """Calculate composite risk score.
        
        Args:
            risk_components: Individual risk component scores
            violations: Risk violations
            
        Returns:
            Composite risk score (0.0 - 1.0)
        """
        if not risk_components and not violations:
            return 0.0
        
        # Weight components
        component_weights = {
            "position_size": 0.2,
            "allocation": 0.25,
            "liquidity": 0.15,
            "drawdown": 0.3,
            "correlation": 0.1,
            "timing": 0.05,
        }
        
        # Calculate weighted average of components
        weighted_score = 0.0
        total_weight = 0.0
        
        for component, score in risk_components.items():
            weight = component_weights.get(component, 0.1)
            weighted_score += score * weight
            total_weight += weight
        
        if total_weight > 0:
            component_score = weighted_score / total_weight
        else:
            component_score = 0.0
        
        # Factor in violations
        violation_score = 0.0
        if violations:
            severity_weights = {
                RiskLevel.LOW: 0.2,
                RiskLevel.MEDIUM: 0.5,
                RiskLevel.HIGH: 0.8,
                RiskLevel.CRITICAL: 1.0,
            }
            max_violation_score = max(
                (severity_weights[v.severity] for v in violations),
                default=0.0
            )
            violation_score = max_violation_score
        
        # Combine component and violation scores
        return max(component_score, violation_score)
    
    def _generate_risk_reasoning(
        self,
        result: RiskCheckResult,
        violations: list[RiskViolation],
        warnings: list[str],
        adjustment_factor: float,
        risk_score: float
    ) -> str:
        """Generate human-readable risk assessment reasoning.
        
        Args:
            result: Assessment result
            violations: Risk violations
            warnings: Warning messages
            adjustment_factor: Size adjustment factor
            risk_score: Composite risk score
            
        Returns:
            Reasoning text
        """
        if result == RiskCheckResult.APPROVED:
            return f"Trade approved with risk score {risk_score:.3f}. All risk checks passed."
        
        reasoning_parts = [f"Trade {result.value} with risk score {risk_score:.3f}."]
        
        if violations:
            violation_summary = {}
            for violation in violations:
                violation_type = violation.violation_type.value
                if violation_type not in violation_summary:
                    violation_summary[violation_type] = []
                violation_summary[violation_type].append(violation.severity.value)
            
            violation_text = ", ".join([
                f"{vtype} ({max(severities)})" for vtype, severities in violation_summary.items()
            ])
            reasoning_parts.append(f"Risk violations: {violation_text}.")
        
        if adjustment_factor < 1.0:
            reasoning_parts.append(f"Position size reduced by {(1-adjustment_factor)*100:.1f}%.")
        
        if warnings:
            reasoning_parts.append(f"Warnings: {len(warnings)} risk conditions approaching limits.")
        
        return " ".join(reasoning_parts)
    
    def _record_assessment(self, assessment: RiskAssessment) -> None:
        """Record risk assessment for monitoring and statistics.
        
        Args:
            assessment: Risk assessment to record
        """
        # Add to history (keep last 1000)
        self.assessment_history.append(assessment)
        if len(self.assessment_history) > 1000:
            self.assessment_history.pop(0)
        
        # Add violations to history
        for violation in assessment.violations:
            self.violation_history.append(violation)
        if len(self.violation_history) > 1000:
            self.violation_history.pop(0)
        
        # Update statistics
        self.risk_statistics["total_assessments"] += 1
        
        if assessment.result == RiskCheckResult.APPROVED:
            self.risk_statistics["approvals"] += 1
        elif assessment.result == RiskCheckResult.REJECTED:
            self.risk_statistics["rejections"] += 1
        elif assessment.result == RiskCheckResult.REDUCED:
            self.risk_statistics["reductions"] += 1
        
        # Update average risk score (exponential moving average)
        alpha = 0.1
        self.risk_statistics["avg_risk_score"] = (
            (1 - alpha) * self.risk_statistics["avg_risk_score"] +
            alpha * assessment.risk_score
        )
        
        self.risk_statistics["violation_count"] += len(assessment.violations)
    
    def activate_emergency_stop(self, reason: str = "Manual activation") -> None:
        """Manually activate emergency stop.
        
        Args:
            reason: Reason for activation
        """
        self.emergency_stop_active = True
        logger.critical(f"Emergency stop activated: {reason}")
    
    def deactivate_emergency_stop(self) -> None:
        """Deactivate emergency stop."""
        self.emergency_stop_active = False
        logger.info("Emergency stop deactivated")
    
    def get_risk_statistics(self) -> dict[str, Any]:
        """Get risk management statistics.
        
        Returns:
            Statistics dictionary
        """
        return self.risk_statistics.copy()
    
    def get_recent_violations(self, limit: int = 10) -> list[RiskViolation]:
        """Get recent risk violations.
        
        Args:
            limit: Maximum number of violations to return
            
        Returns:
            List of recent violations
        """
        return self.violation_history[-limit:] if self.violation_history else []
    
    def reset_statistics(self) -> None:
        """Reset risk management statistics."""
        self.risk_statistics = {
            "total_assessments": 0,
            "approvals": 0,
            "rejections": 0,
            "reductions": 0,
            "avg_risk_score": 0.0,
            "violation_count": 0,
        }
        self.violation_history.clear()
        self.assessment_history.clear()
        logger.info("Reset risk management statistics")


class RiskManagerError(Exception):
    """Exception raised by risk manager."""
    pass