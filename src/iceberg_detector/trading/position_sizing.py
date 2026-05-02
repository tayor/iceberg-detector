"""Position sizing algorithms for iceberg order detection system.

This module provides various position sizing strategies that determine how much capital
to allocate to trades based on iceberg detection signals, risk parameters, and
portfolio constraints.
"""

import logging
from abc import ABC, abstractmethod
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .signals import TradingSignal

logger = logging.getLogger(__name__)


class SizingMethod(str, Enum):
    """Position sizing methods available."""
    
    FIXED = "fixed"
    PERCENT_CAPITAL = "percent_capital"
    VOLATILITY_ADJUSTED = "volatility_adjusted"
    KELLY_CRITERION = "kelly_criterion"
    EQUAL_RISK = "equal_risk"
    LIQUIDITY_ADJUSTED = "liquidity_adjusted"


class PositionSizingConfig(BaseModel):
    """Configuration for position sizing algorithms."""
    
    # Base sizing parameters
    default_sizing_method: SizingMethod = Field(
        default=SizingMethod.VOLATILITY_ADJUSTED
    )
    base_position_size: Decimal = Field(default=Decimal("1000"), gt=0)
    max_position_size: Decimal = Field(default=Decimal("10000"), gt=0)
    min_position_size: Decimal = Field(default=Decimal("100"), gt=0)
    
    # Portfolio constraints
    max_portfolio_allocation: float = Field(
        default=0.05, gt=0, le=1.0
    )  # 5% max per position
    max_single_symbol_allocation: float = Field(
        default=0.02, gt=0, le=1.0
    )  # 2% max per symbol
    
    # Risk-based sizing
    target_risk_per_trade: float = Field(
        default=0.01, gt=0, le=0.1
    )  # 1% portfolio risk
    max_risk_per_trade: float = Field(default=0.03, gt=0, le=0.2)  # 3% max risk
    
    # Volatility adjustments
    volatility_lookback_days: int = Field(default=20, gt=0)
    volatility_target: float = Field(default=0.02, gt=0)  # 2% daily vol target
    volatility_scaling_factor: float = Field(default=1.0, gt=0)
    
    # Kelly criterion parameters
    kelly_lookback_trades: int = Field(default=100, gt=0)
    kelly_win_rate: float = Field(default=0.55, gt=0, lt=1.0)
    kelly_avg_win_loss_ratio: float = Field(default=1.2, gt=0)
    kelly_max_fraction: float = Field(default=0.25, gt=0, le=1.0)  # Cap Kelly at 25%
    
    # Liquidity adjustments
    max_market_impact_bps: int = Field(default=10, gt=0)  # Max 10bps market impact
    liquidity_scaling_threshold: Decimal = Field(default=Decimal("50000"), gt=0)
    
    @field_validator("max_position_size")
    @classmethod
    def validate_max_position_size(cls, v: Decimal, info) -> Decimal:
        """Ensure max position size is greater than min."""
        if "min_position_size" in info.data and v <= info.data["min_position_size"]:
            raise ValueError("max_position_size must be greater than min_position_size")
        return v


class PositionSizingResult(BaseModel):
    """Result from position sizing calculation."""
    
    # Sizing results
    recommended_size: Decimal = Field(..., description="Recommended position size")
    method_used: SizingMethod = Field(..., description="Sizing method used")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Sizing confidence")
    
    # Risk metrics
    estimated_risk_amount: Decimal = Field(default=Decimal("0"), description="Estimated $ risk")
    estimated_risk_percent: float = Field(default=0.0, description="Estimated % portfolio risk")
    risk_reward_ratio: float | None = Field(None, description="Risk/reward ratio")
    
    # Constraints applied
    constraints_applied: list[str] = Field(default_factory=list, description="Constraints that limited size")
    scaling_factors: dict[str, float] = Field(default_factory=dict, description="Applied scaling factors")
    
    # Supporting data
    market_data: dict[str, float] = Field(default_factory=dict, description="Market data used")
    calculation_metadata: dict[str, Any] = Field(default_factory=dict, description="Calculation details")


class PositionSizer(ABC):
    """Abstract base class for position sizing algorithms."""
    
    def __init__(self, config: PositionSizingConfig | None = None):
        """Initialize position sizer.
        
        Args:
            config: Position sizing configuration
        """
        self.config = config or PositionSizingConfig()
        logger.info(f"Initialized {self.__class__.__name__} with config: {config}")
    
    @abstractmethod
    def calculate_position_size(
        self,
        signal: TradingSignal,
        portfolio_value: Decimal,
        current_positions: dict[str, Decimal] | None = None,
        market_data: dict[str, float] | None = None
    ) -> PositionSizingResult:
        """Calculate position size for a trading signal.
        
        Args:
            signal: Trading signal to size
            portfolio_value: Total portfolio value
            current_positions: Current positions by symbol
            market_data: Additional market data for sizing
            
        Returns:
            Position sizing result
        """
        pass
    
    def _apply_constraints(
        self,
        base_size: Decimal,
        signal: TradingSignal,
        portfolio_value: Decimal,
        current_positions: dict[str, Decimal] | None = None
    ) -> tuple[Decimal, list[str]]:
        """Apply position sizing constraints.
        
        Args:
            base_size: Base calculated position size
            signal: Trading signal
            portfolio_value: Total portfolio value
            current_positions: Current positions by symbol
            
        Returns:
            Tuple of (constrained_size, constraints_applied)
        """
        constrained_size = base_size
        constraints = []
        current_positions = current_positions or {}
        
        # Minimum size constraint
        if constrained_size < self.config.min_position_size:
            constrained_size = self.config.min_position_size
            constraints.append("min_position_size")
        
        # Maximum size constraint
        if constrained_size > self.config.max_position_size:
            constrained_size = self.config.max_position_size
            constraints.append("max_position_size")
        
        return constrained_size, constraints
    
    def _calculate_volatility_adjustment(
        self,
        signal: TradingSignal,
        market_data: dict[str, float] | None = None
    ) -> float:
        """Calculate volatility-based adjustment factor.
        
        Args:
            signal: Trading signal
            market_data: Market data containing volatility
            
        Returns:
            Volatility adjustment factor (1.0 = no adjustment)
        """
        if not market_data:
            return 1.0
        
        current_volatility = market_data.get("volatility", self.config.volatility_target)
        
        if current_volatility <= 0:
            return 1.0
        
        # Scale inversely with volatility
        volatility_ratio = self.config.volatility_target / current_volatility
        
        # Apply scaling factor and bound the adjustment
        adjustment = volatility_ratio * self.config.volatility_scaling_factor
        return max(0.1, min(5.0, adjustment))  # Bound between 10% and 500%
    
    def _calculate_liquidity_adjustment(
        self,
        signal: TradingSignal,
        base_size: Decimal,
        market_data: dict[str, float] | None = None
    ) -> float:
        """Calculate liquidity-based adjustment factor.
        
        Args:
            signal: Trading signal
            base_size: Base position size
            market_data: Market data containing liquidity metrics
            
        Returns:
            Liquidity adjustment factor (1.0 = no adjustment)
        """
        if not market_data:
            return 1.0
        
        # Get market depth from market data
        market_depth = market_data.get("market_depth", float(self.config.liquidity_scaling_threshold))
        
        if market_depth <= 0:
            return 0.1  # Very illiquid, reduce size significantly
        
        # Calculate potential market impact
        impact_ratio = float(base_size) / market_depth
        
        if impact_ratio <= 0.01:  # Less than 1% of market depth
            return 1.0
        elif impact_ratio <= 0.05:  # 1-5% of market depth
            return 0.8
        elif impact_ratio <= 0.10:  # 5-10% of market depth
            return 0.5
        else:  # More than 10% of market depth
            return 0.2


class FixedSizer(PositionSizer):
    """Fixed position sizing strategy."""
    
    def calculate_position_size(
        self,
        signal: TradingSignal,
        portfolio_value: Decimal,
        current_positions: dict[str, Decimal] | None = None,
        market_data: dict[str, float] | None = None
    ) -> PositionSizingResult:
        """Calculate fixed position size.
        
        Args:
            signal: Trading signal to size
            portfolio_value: Total portfolio value
            current_positions: Current positions by symbol
            market_data: Additional market data for sizing
            
        Returns:
            Position sizing result
        """
        # Use fixed base size, potentially adjusted by signal strength
        base_size = self.config.base_position_size
        
        # Adjust for signal strength
        strength_multipliers = {
            "weak": 0.5,
            "moderate": 1.0,
            "strong": 1.5,
            "very_strong": 2.0
        }
        
        strength_multiplier = strength_multipliers.get(signal.strength.value, 1.0)
        base_size = base_size * Decimal(str(strength_multiplier))
        
        # Apply liquidity adjustment
        liquidity_factor = self._calculate_liquidity_adjustment(signal, base_size, market_data)
        adjusted_size = base_size * Decimal(str(liquidity_factor))
        
        # Apply constraints
        final_size, constraints = self._apply_constraints(
            adjusted_size, signal, portfolio_value, current_positions
        )
        
        # Calculate risk metrics
        risk_amount = Decimal("0")
        risk_percent = 0.0
        
        if signal.stop_price and signal.target_price:
            risk_per_unit = abs((signal.limit_price or signal.target_price) - signal.stop_price)
            risk_amount = final_size * risk_per_unit
            risk_percent = float(risk_amount / portfolio_value)
        
        return PositionSizingResult(
            recommended_size=final_size,
            method_used=SizingMethod.FIXED,
            confidence_score=0.8,  # High confidence for simple method
            estimated_risk_amount=risk_amount,
            estimated_risk_percent=risk_percent,
            constraints_applied=constraints,
            scaling_factors={
                "strength_multiplier": strength_multiplier,
                "liquidity_factor": liquidity_factor,
            },
            market_data=market_data or {},
            calculation_metadata={
                "base_size": float(self.config.base_position_size),
                "strength": signal.strength.value,
            }
        )


class VolatilityBasedSizer(PositionSizer):
    """Volatility-adjusted position sizing strategy."""
    
    def calculate_position_size(
        self,
        signal: TradingSignal,
        portfolio_value: Decimal,
        current_positions: dict[str, Decimal] | None = None,
        market_data: dict[str, float] | None = None
    ) -> PositionSizingResult:
        """Calculate volatility-adjusted position size.
        
        Args:
            signal: Trading signal to size
            portfolio_value: Total portfolio value
            current_positions: Current positions by symbol
            market_data: Additional market data for sizing
            
        Returns:
            Position sizing result
        """
        # Start from the configured capital allocation and scale it by volatility.
        target_risk_amount = portfolio_value * Decimal(str(self.config.target_risk_per_trade))
        base_size = self.config.base_position_size
        risk_per_unit = None
        if signal.stop_price and (signal.limit_price or signal.target_price):
            entry_price = signal.limit_price or signal.target_price
            risk_per_unit = abs(entry_price - signal.stop_price)
        
        # Apply volatility adjustment
        volatility_factor = self._calculate_volatility_adjustment(signal, market_data)
        adjusted_size = base_size * Decimal(str(volatility_factor))
        
        # Apply signal confidence adjustment
        confidence_factor = signal.confidence_score
        adjusted_size = adjusted_size * Decimal(str(confidence_factor))
        
        # Apply liquidity adjustment
        liquidity_factor = self._calculate_liquidity_adjustment(signal, adjusted_size, market_data)
        adjusted_size = adjusted_size * Decimal(str(liquidity_factor))
        
        # Apply constraints
        final_size, constraints = self._apply_constraints(
            adjusted_size, signal, portfolio_value, current_positions
        )
        
        # Calculate final risk metrics
        risk_amount = Decimal("0")
        risk_percent = 0.0
        
        if signal.stop_price and (signal.limit_price or signal.target_price):
            entry_price = signal.limit_price or signal.target_price
            risk_per_unit = abs(entry_price - signal.stop_price)
            risk_amount = final_size * risk_per_unit
            risk_percent = float(risk_amount / portfolio_value)
        
        return PositionSizingResult(
            recommended_size=final_size,
            method_used=SizingMethod.VOLATILITY_ADJUSTED,
            confidence_score=0.9,  # High confidence for volatility-based sizing
            estimated_risk_amount=risk_amount,
            estimated_risk_percent=risk_percent,
            constraints_applied=constraints,
            scaling_factors={
                "volatility_factor": volatility_factor,
                "confidence_factor": confidence_factor,
                "liquidity_factor": liquidity_factor,
            },
            market_data=market_data or {},
            calculation_metadata={
                "target_risk_amount": float(target_risk_amount),
                "risk_per_unit": float(risk_per_unit) if risk_per_unit is not None else None,
                "volatility": market_data.get("volatility") if market_data else None,
            }
        )


class KellyCriterionSizer(PositionSizer):
    """Kelly criterion position sizing strategy."""
    
    def calculate_position_size(
        self,
        signal: TradingSignal,
        portfolio_value: Decimal,
        current_positions: dict[str, Decimal] | None = None,
        market_data: dict[str, float] | None = None
    ) -> PositionSizingResult:
        """Calculate Kelly criterion-based position size.
        
        Args:
            signal: Trading signal to size
            portfolio_value: Total portfolio value
            current_positions: Current positions by symbol
            market_data: Additional market data for sizing
            
        Returns:
            Position sizing result
        """
        # Use configured Kelly parameters or try to extract from signal/market data
        win_rate = self.config.kelly_win_rate
        avg_win_loss_ratio = self.config.kelly_avg_win_loss_ratio
        
        # Try to get historical performance from market data
        if market_data:
            win_rate = market_data.get("historical_win_rate", win_rate)
            avg_win_loss_ratio = market_data.get("avg_win_loss_ratio", avg_win_loss_ratio)
        
        # Adjust win rate based on signal confidence
        adjusted_win_rate = min(0.95, win_rate * signal.confidence_score)
        
        # Calculate Kelly fraction: f = (bp - q) / b
        # where b = odds received on the wager (avg_win_loss_ratio)
        #       p = probability of winning (adjusted_win_rate)
        #       q = probability of losing (1 - adjusted_win_rate)
        
        b = avg_win_loss_ratio
        p = adjusted_win_rate
        q = 1.0 - p
        
        kelly_fraction = (b * p - q) / b
        
        # Cap the Kelly fraction at configured maximum
        kelly_fraction = max(0.0, min(self.config.kelly_max_fraction, kelly_fraction))
        
        # Calculate position size as fraction of portfolio
        base_size = portfolio_value * Decimal(str(kelly_fraction))
        
        # Apply volatility adjustment
        volatility_factor = self._calculate_volatility_adjustment(signal, market_data)
        adjusted_size = base_size * Decimal(str(volatility_factor))
        
        # Apply liquidity adjustment
        liquidity_factor = self._calculate_liquidity_adjustment(signal, adjusted_size, market_data)
        adjusted_size = adjusted_size * Decimal(str(liquidity_factor))
        
        # Apply constraints
        final_size, constraints = self._apply_constraints(
            adjusted_size, signal, portfolio_value, current_positions
        )
        
        # Calculate risk metrics
        risk_amount = Decimal("0")
        risk_percent = 0.0
        
        if signal.stop_price and (signal.limit_price or signal.target_price):
            entry_price = signal.limit_price or signal.target_price
            risk_per_unit = abs(entry_price - signal.stop_price)
            risk_amount = final_size * risk_per_unit
            risk_percent = float(risk_amount / portfolio_value)
        
        # Calculate confidence based on Kelly parameters
        confidence_score = min(1.0, kelly_fraction * 2.0)  # Higher Kelly = higher confidence
        
        return PositionSizingResult(
            recommended_size=final_size,
            method_used=SizingMethod.KELLY_CRITERION,
            confidence_score=confidence_score,
            estimated_risk_amount=risk_amount,
            estimated_risk_percent=risk_percent,
            constraints_applied=constraints,
            scaling_factors={
                "kelly_fraction": kelly_fraction,
                "volatility_factor": volatility_factor,
                "liquidity_factor": liquidity_factor,
            },
            market_data=market_data or {},
            calculation_metadata={
                "win_rate": win_rate,
                "adjusted_win_rate": adjusted_win_rate,
                "avg_win_loss_ratio": avg_win_loss_ratio,
                "raw_kelly_fraction": (b * p - q) / b,
            }
        )


class EqualRiskSizer(PositionSizer):
    """Equal risk position sizing strategy.
    
    This strategy sizes positions so that each trade risks the same dollar amount.
    """
    
    def calculate_position_size(
        self,
        signal: TradingSignal,
        portfolio_value: Decimal,
        current_positions: dict[str, Decimal] | None = None,
        market_data: dict[str, float] | None = None
    ) -> PositionSizingResult:
        """Calculate equal risk position size.
        
        Args:
            signal: Trading signal to size
            portfolio_value: Total portfolio value
            current_positions: Current positions by symbol
            market_data: Additional market data for sizing
            
        Returns:
            Position sizing result
        """
        # Calculate target risk amount
        target_risk_amount = portfolio_value * Decimal(str(self.config.target_risk_per_trade))
        
        # Adjust risk based on signal confidence
        adjusted_risk_amount = target_risk_amount * Decimal(str(signal.confidence_score))
        
        # Calculate position size based on stop loss distance
        if signal.stop_price and (signal.limit_price or signal.target_price):
            entry_price = signal.limit_price or signal.target_price
            risk_per_unit = abs(entry_price - signal.stop_price)
            
            if risk_per_unit > 0:
                base_size = adjusted_risk_amount / risk_per_unit
            else:
                base_size = self.config.base_position_size
        else:
            # If no stop loss, use volatility-based risk estimate
            volatility = market_data.get("volatility", 0.02) if market_data else 0.02
            estimated_risk_per_unit = (signal.target_price or signal.limit_price or Decimal("100")) * Decimal(str(volatility))
            base_size = adjusted_risk_amount / estimated_risk_per_unit
        
        # Apply liquidity adjustment
        liquidity_factor = self._calculate_liquidity_adjustment(signal, base_size, market_data)
        adjusted_size = base_size * Decimal(str(liquidity_factor))
        
        # Apply constraints
        final_size, constraints = self._apply_constraints(
            adjusted_size, signal, portfolio_value, current_positions
        )
        
        # Calculate final risk metrics
        risk_amount = Decimal("0")
        risk_percent = 0.0
        
        if signal.stop_price and (signal.limit_price or signal.target_price):
            entry_price = signal.limit_price or signal.target_price
            risk_per_unit = abs(entry_price - signal.stop_price)
            risk_amount = final_size * risk_per_unit
            risk_percent = float(risk_amount / portfolio_value)
        
        return PositionSizingResult(
            recommended_size=final_size,
            method_used=SizingMethod.EQUAL_RISK,
            confidence_score=0.85,  # High confidence for risk-based method
            estimated_risk_amount=risk_amount,
            estimated_risk_percent=risk_percent,
            constraints_applied=constraints,
            scaling_factors={
                "confidence_factor": signal.confidence_score,
                "liquidity_factor": liquidity_factor,
            },
            market_data=market_data or {},
            calculation_metadata={
                "target_risk_amount": float(target_risk_amount),
                "adjusted_risk_amount": float(adjusted_risk_amount),
            }
        )


class AdaptivePositionSizer(PositionSizer):
    """Adaptive position sizing that combines multiple strategies."""
    
    def __init__(self, config: PositionSizingConfig | None = None):
        """Initialize adaptive sizer with multiple strategies.
        
        Args:
            config: Position sizing configuration
        """
        super().__init__(config)
        
        # Initialize component sizers
        self.fixed_sizer = FixedSizer(config)
        self.volatility_sizer = VolatilityBasedSizer(config)
        self.kelly_sizer = KellyCriterionSizer(config)
        self.equal_risk_sizer = EqualRiskSizer(config)
        
        # Strategy weights (can be adjusted based on performance)
        self.strategy_weights = {
            SizingMethod.FIXED: 0.1,
            SizingMethod.VOLATILITY_ADJUSTED: 0.3,
            SizingMethod.KELLY_CRITERION: 0.3,
            SizingMethod.EQUAL_RISK: 0.3,
        }
    
    def calculate_position_size(
        self,
        signal: TradingSignal,
        portfolio_value: Decimal,
        current_positions: dict[str, Decimal] | None = None,
        market_data: dict[str, float] | None = None
    ) -> PositionSizingResult:
        """Calculate position size using adaptive approach.
        
        Args:
            signal: Trading signal to size
            portfolio_value: Total portfolio value
            current_positions: Current positions by symbol
            market_data: Additional market data for sizing
            
        Returns:
            Position sizing result
        """
        # Get results from all strategies
        results = {}
        
        try:
            results[SizingMethod.FIXED] = self.fixed_sizer.calculate_position_size(
                signal, portfolio_value, current_positions, market_data
            )
        except Exception as e:
            logger.warning(f"Fixed sizer failed: {e}")
        
        try:
            results[SizingMethod.VOLATILITY_ADJUSTED] = self.volatility_sizer.calculate_position_size(
                signal, portfolio_value, current_positions, market_data
            )
        except Exception as e:
            logger.warning(f"Volatility sizer failed: {e}")
        
        try:
            results[SizingMethod.KELLY_CRITERION] = self.kelly_sizer.calculate_position_size(
                signal, portfolio_value, current_positions, market_data
            )
        except Exception as e:
            logger.warning(f"Kelly sizer failed: {e}")
        
        try:
            results[SizingMethod.EQUAL_RISK] = self.equal_risk_sizer.calculate_position_size(
                signal, portfolio_value, current_positions, market_data
            )
        except Exception as e:
            logger.warning(f"Equal risk sizer failed: {e}")
        
        if not results:
            # Fallback to fixed sizing if all fail
            return FixedSizer(self.config).calculate_position_size(
                signal, portfolio_value, current_positions, market_data
            )
        
        # Calculate weighted average position size
        total_weight = 0.0
        weighted_size = Decimal("0")
        weighted_confidence = 0.0
        all_constraints = set()
        all_scaling_factors = {}
        
        for method, result in results.items():
            weight = self.strategy_weights.get(method, 0.0)
            if weight > 0:
                weighted_size += result.recommended_size * Decimal(str(weight))
                weighted_confidence += result.confidence_score * weight
                total_weight += weight
                all_constraints.update(result.constraints_applied)
                
                # Merge scaling factors with method prefix
                for key, value in result.scaling_factors.items():
                    all_scaling_factors[f"{method.value}_{key}"] = value
        
        if total_weight > 0:
            weighted_size = weighted_size / Decimal(str(total_weight))
            weighted_confidence = weighted_confidence / total_weight
        
        # Use the most conservative risk estimate
        min_risk_result = min(results.values(), key=lambda r: r.estimated_risk_percent)
        
        return PositionSizingResult(
            recommended_size=weighted_size,
            method_used=SizingMethod.VOLATILITY_ADJUSTED,  # Primary method
            confidence_score=weighted_confidence,
            estimated_risk_amount=min_risk_result.estimated_risk_amount,
            estimated_risk_percent=min_risk_result.estimated_risk_percent,
            constraints_applied=list(all_constraints),
            scaling_factors=all_scaling_factors,
            market_data=market_data or {},
            calculation_metadata={
                "individual_sizes": {method.value: float(result.recommended_size) for method, result in results.items()},
                "strategy_weights": self.strategy_weights,
                "total_weight": total_weight,
            }
        )
    
    def update_strategy_weights(self, performance_data: dict[SizingMethod, float]) -> None:
        """Update strategy weights based on performance.
        
        Args:
            performance_data: Performance scores by strategy (higher = better)
        """
        if not performance_data:
            return
        
        # Normalize performance scores
        total_performance = sum(performance_data.values())
        if total_performance <= 0:
            return
        
        # Update weights based on performance
        for method, performance in performance_data.items():
            if method in self.strategy_weights:
                self.strategy_weights[method] = performance / total_performance
        
        logger.info(f"Updated strategy weights: {self.strategy_weights}")


def create_position_sizer(
    method: SizingMethod,
    config: PositionSizingConfig | None = None
) -> PositionSizer:
    """Factory function to create position sizers.
    
    Args:
        method: Sizing method to use
        config: Position sizing configuration
        
    Returns:
        Configured position sizer
        
    Raises:
        ValueError: If method is not supported
    """
    if method == SizingMethod.FIXED:
        return FixedSizer(config)
    elif method == SizingMethod.VOLATILITY_ADJUSTED:
        return VolatilityBasedSizer(config)
    elif method == SizingMethod.KELLY_CRITERION:
        return KellyCriterionSizer(config)
    elif method == SizingMethod.EQUAL_RISK:
        return EqualRiskSizer(config)
    else:
        raise ValueError(f"Unsupported sizing method: {method}")
