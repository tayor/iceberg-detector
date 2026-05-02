"""Trading signal generation interface for iceberg detection system.

This module provides the core trading signal generation functionality that converts
iceberg detection events into actionable trading signals with appropriate timing,
sizing, and risk considerations.
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ..models.detection import DetectionEvent, DetectionResult, IcebergPattern

logger = logging.getLogger(__name__)


class SignalType(str, Enum):
    """Types of trading signals that can be generated."""
    
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
    CLOSE_LONG = "close_long"
    CLOSE_SHORT = "close_short"
    REDUCE_POSITION = "reduce_position"
    INCREASE_POSITION = "increase_position"


class SignalStrength(str, Enum):
    """Strength levels for trading signals."""
    
    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"
    VERY_STRONG = "very_strong"


class SignalUrgency(str, Enum):
    """Urgency levels for signal execution."""
    
    LOW = "low"          # Can wait for better prices
    MEDIUM = "medium"    # Execute within reasonable time
    HIGH = "high"        # Execute quickly
    IMMEDIATE = "immediate"  # Execute at market immediately


class TradingSignal(BaseModel):
    """A trading signal generated from iceberg detection."""
    
    # Signal identification
    signal_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    
    # Market context
    symbol: str = Field(..., description="Trading symbol")
    exchange: str = Field(..., description="Exchange identifier")
    
    # Signal details
    signal_type: SignalType = Field(..., description="Type of trading signal")
    strength: SignalStrength = Field(..., description="Signal strength")
    urgency: SignalUrgency = Field(default=SignalUrgency.MEDIUM, description="Execution urgency")
    
    # Price and size recommendations
    target_price: Decimal | None = Field(None, description="Recommended target price")
    stop_price: Decimal | None = Field(None, description="Stop loss price")
    limit_price: Decimal | None = Field(None, description="Limit order price")
    size_recommendation: Decimal | None = Field(None, description="Recommended position size")
    
    # Risk parameters
    max_position_size: Decimal | None = Field(None, description="Maximum position size")
    risk_score: float = Field(default=0.5, ge=0.0, le=1.0, description="Risk assessment score")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Signal confidence")
    
    # Timing parameters
    valid_until: datetime | None = Field(None, description="Signal expiry time")
    execution_window_seconds: int = Field(default=300, description="Recommended execution window")
    
    # Supporting information
    detection_events: list[DetectionEvent] = Field(default_factory=list, description="Supporting detections")
    reasoning: str = Field(..., description="Human-readable signal reasoning")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional signal metadata")
    
    # Market conditions
    market_context: dict[str, float] = Field(default_factory=dict, description="Market conditions at signal time")
    
    @field_validator("timestamp", "valid_until")
    @classmethod
    def validate_timestamps(cls, v: datetime | None) -> datetime | None:
        """Ensure timestamps are timezone-aware and in UTC."""
        if v is None:
            return v
        if v.tzinfo is None:
            v = v.replace(tzinfo=UTC)
        elif v.tzinfo != UTC:
            v = v.astimezone(UTC)
        return v
    
    @property
    def is_expired(self) -> bool:
        """Check if the signal has expired."""
        if self.valid_until is None:
            return False
        return datetime.now(UTC) > self.valid_until
    
    @property
    def is_long_signal(self) -> bool:
        """Check if this is a long (buy) signal."""
        return self.signal_type in [SignalType.BUY, SignalType.INCREASE_POSITION]
    
    @property
    def is_short_signal(self) -> bool:
        """Check if this is a short (sell) signal."""
        return self.signal_type in [SignalType.SELL, SignalType.CLOSE_LONG]
    
    @property
    def is_exit_signal(self) -> bool:
        """Check if this is a position exit signal."""
        return self.signal_type in [
            SignalType.CLOSE_LONG,
            SignalType.CLOSE_SHORT,
            SignalType.REDUCE_POSITION
        ]
    
    @property
    def priority_score(self) -> float:
        """Calculate a priority score for signal execution."""
        # Base score from strength and confidence
        strength_weights = {
            SignalStrength.WEAK: 0.25,
            SignalStrength.MODERATE: 0.5,
            SignalStrength.STRONG: 0.75,
            SignalStrength.VERY_STRONG: 1.0
        }
        
        urgency_weights = {
            SignalUrgency.LOW: 0.2,
            SignalUrgency.MEDIUM: 0.5,
            SignalUrgency.HIGH: 0.8,
            SignalUrgency.IMMEDIATE: 1.0
        }
        
        base_score = (
            strength_weights[self.strength] * 0.4 +
            self.confidence_score * 0.4 +
            urgency_weights[self.urgency] * 0.2
        )
        
        # Boost for exit signals (risk management)
        if self.is_exit_signal:
            base_score *= 1.2
        
        # Reduce for high risk
        base_score *= (1.0 - self.risk_score * 0.3)
        
        return min(1.0, base_score)


class SignalConfig(BaseModel):
    """Configuration for signal generation."""
    
    # Signal generation thresholds
    min_confidence_for_signal: float = Field(default=0.3, ge=0.0, le=1.0)
    min_strength_for_execution: SignalStrength = Field(default=SignalStrength.MODERATE)
    
    # Risk management
    max_risk_score: float = Field(default=0.8, ge=0.0, le=1.0)
    enable_risk_filtering: bool = Field(default=True)
    max_position_concentration: float = Field(default=0.1, ge=0.0, le=1.0)
    
    # Timing parameters
    default_signal_validity_minutes: int = Field(default=15, gt=0)
    min_execution_window_seconds: int = Field(default=30, gt=0)
    max_execution_window_seconds: int = Field(default=600, gt=0)
    
    # Pattern-specific weights
    pattern_signal_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "consistent_size": 0.8,
            "size_decay": 0.6,
            "time_persistence": 0.9,
            "volume_clustering": 0.7,
            "refill_pattern": 0.85,
            "market_impact_dampening": 0.75
        }
    )
    
    # Market condition filters
    min_market_depth_for_signal: Decimal = Field(default=Decimal("10000"))
    max_spread_bps_for_signal: int = Field(default=100, gt=0)
    
    # Signal generation controls
    enable_signal_aggregation: bool = Field(default=True)
    aggregation_window_seconds: int = Field(default=60, gt=0)
    max_signals_per_symbol_per_minute: int = Field(default=3, gt=0)


class SignalGenerationError(Exception):
    """Exception raised during signal generation."""
    pass


class SignalGenerator:
    """Generates trading signals from iceberg detection results."""
    
    def __init__(self, config: SignalConfig | None = None):
        """Initialize signal generator.
        
        Args:
            config: Signal generation configuration
        """
        self.config = config or SignalConfig()
        self.recent_signals: dict[str, list[TradingSignal]] = {}  # symbol -> signals
        self.signal_statistics = {
            "total_signals_generated": 0,
            "signals_by_type": {},
            "signals_by_strength": {},
            "avg_confidence": 0.0,
            "filtered_signals": 0,
        }
        
        logger.info(f"Initialized signal generator with config: {config}")
    
    def generate_signals(self, detection_result: DetectionResult) -> list[TradingSignal]:
        """Generate trading signals from a detection result.
        
        Args:
            detection_result: Iceberg detection result
            
        Returns:
            List of generated trading signals
            
        Raises:
            SignalGenerationError: If signal generation fails
        """
        try:
            if not detection_result.has_detections:
                logger.debug(f"No detections in result for {detection_result.symbol}")
                return []
            
            signals = []
            symbol = detection_result.symbol
            
            # Check rate limiting
            if self._is_rate_limited(symbol):
                logger.debug(f"Rate limiting active for {symbol}")
                return []
            
            # Generate signals for each significant detection
            for detection in detection_result.significant_detections:
                signal = self._generate_signal_for_detection(detection, detection_result)
                if signal:
                    signals.append(signal)
            
            # Apply aggregation if enabled
            if self.config.enable_signal_aggregation and len(signals) > 1:
                signals = self._aggregate_signals(signals)
            
            # Filter and validate signals
            valid_signals = []
            for signal in signals:
                if self._validate_signal(signal):
                    valid_signals.append(signal)
                    self._record_signal(signal)
                else:
                    self.signal_statistics["filtered_signals"] += 1
            
            logger.info(f"Generated {len(valid_signals)} signals for {symbol}")
            return valid_signals
            
        except Exception as e:
            logger.error(f"Error generating signals for {detection_result.symbol}: {e}")
            raise SignalGenerationError(f"Signal generation failed: {e}") from e
    
    def generate_signal_from_detection(self, detection: DetectionEvent) -> TradingSignal | None:
        """Generate a single trading signal from a detection event.
        
        Args:
            detection: Individual iceberg detection event
            
        Returns:
            Trading signal or None if no signal should be generated
        """
        try:
            # Check minimum confidence
            if detection.confidence_score < self.config.min_confidence_for_signal:
                return None
            
            # Determine signal type based on detection characteristics
            signal_type = self._determine_signal_type(detection)
            if signal_type == SignalType.HOLD:
                return None
            
            # Calculate signal strength
            strength = self._calculate_signal_strength(detection)
            
            # Calculate risk and confidence
            risk_score = self._assess_risk(detection)
            confidence = min(1.0, detection.confidence_score * self._get_pattern_confidence_multiplier(detection))
            
            # Determine urgency
            urgency = self._determine_urgency(detection, strength)
            
            # Calculate price targets
            target_price, stop_price, limit_price = self._calculate_price_targets(detection)
            
            # Determine position sizing recommendation
            size_recommendation = self._calculate_position_size(detection, risk_score)
            
            # Generate reasoning
            reasoning = self._generate_reasoning(detection, signal_type, strength)
            
            # Create signal
            signal = TradingSignal(
                symbol=detection.symbol,
                exchange=detection.exchange,
                signal_type=signal_type,
                strength=strength,
                urgency=urgency,
                target_price=target_price,
                stop_price=stop_price,
                limit_price=limit_price,
                size_recommendation=size_recommendation,
                max_position_size=size_recommendation * Decimal("2") if size_recommendation else None,
                risk_score=risk_score,
                confidence_score=confidence,
                valid_until=datetime.now(UTC) + timedelta(minutes=self.config.default_signal_validity_minutes),
                execution_window_seconds=max(
                    self.config.min_execution_window_seconds,
                    min(
                        self.config.max_execution_window_seconds,
                        int(300 / max(0.1, confidence))  # Higher confidence = faster execution
                    )
                ),
                detection_events=[detection],
                reasoning=reasoning,
                metadata={
                    "detection_id": detection.detection_id,
                    "detection_method": detection.method.value,
                    "patterns": [p.value for p in detection.patterns],
                    "hidden_ratio": detection.hidden_ratio,
                },
                market_context=detection.market_context,
            )
            
            return signal
            
        except Exception as e:
            logger.error(f"Error generating signal from detection {detection.detection_id}: {e}")
            return None
    
    def _generate_signal_for_detection(
        self, 
        detection: DetectionEvent, 
        detection_result: DetectionResult
    ) -> TradingSignal | None:
        """Generate a signal for a specific detection within a result.
        
        Args:
            detection: Detection event
            detection_result: Full detection result for context
            
        Returns:
            Trading signal or None
        """
        signal = self.generate_signal_from_detection(detection)
        if signal:
            # Enhance with additional context from full result
            signal.metadata.update({
                "analysis_id": detection_result.analysis_id,
                "total_detections": detection_result.detection_count,
                "processing_time_ms": detection_result.processing_time_ms,
                "orderbook_updates_analyzed": detection_result.orderbook_updates_analyzed,
            })
        
        return signal
    
    def _determine_signal_type(self, detection: DetectionEvent) -> SignalType:
        """Determine the type of signal based on detection characteristics.
        
        Args:
            detection: Detection event
            
        Returns:
            Recommended signal type
        """
        # Iceberg on bid side suggests someone is buying aggressively (hidden demand)
        # This could indicate upward price movement, so we might want to BUY
        if detection.side.value == "bid":
            # Strong iceberg on bid suggests accumulation
            if detection.confidence_score > 0.8 and detection.hidden_ratio > 0.7:
                return SignalType.BUY
            elif detection.confidence_score > 0.5:
                return SignalType.BUY  # Weaker signal but still bullish
        
        # Iceberg on ask side suggests someone is selling aggressively (hidden supply)
        # This could indicate downward pressure, so we might want to SELL or avoid buying
        elif detection.side.value == "ask":
            # Strong iceberg on ask suggests distribution
            if detection.confidence_score > 0.8 and detection.hidden_ratio > 0.7:
                return SignalType.SELL
            elif detection.confidence_score > 0.5:
                return SignalType.SELL  # Weaker signal but still bearish
        
        return SignalType.HOLD
    
    def _calculate_signal_strength(self, detection: DetectionEvent) -> SignalStrength:
        """Calculate signal strength based on detection characteristics.
        
        Args:
            detection: Detection event
            
        Returns:
            Signal strength level
        """
        # Combine multiple factors
        confidence_factor = detection.confidence_score
        size_factor = min(1.0, float(detection.estimated_size) / 50000.0)  # Normalize to 50k
        hidden_factor = detection.hidden_ratio
        pattern_factor = len(detection.patterns) / 6.0  # Max 6 patterns
        
        # Calculate composite strength
        strength_score = (
            confidence_factor * 0.4 +
            size_factor * 0.25 +
            hidden_factor * 0.25 +
            pattern_factor * 0.1
        )
        
        if strength_score >= 0.8:
            return SignalStrength.VERY_STRONG
        elif strength_score >= 0.6:
            return SignalStrength.STRONG
        elif strength_score >= 0.4:
            return SignalStrength.MODERATE
        else:
            return SignalStrength.WEAK
    
    def _assess_risk(self, detection: DetectionEvent) -> float:
        """Assess risk level for the detection.
        
        Args:
            detection: Detection event
            
        Returns:
            Risk score (0.0 = low risk, 1.0 = high risk)
        """
        risk_factors = []
        
        # Confidence risk (lower confidence = higher risk)
        risk_factors.append(1.0 - detection.confidence_score)
        
        # Market depth risk
        market_depth = detection.market_context.get("market_depth", 0)
        if market_depth < 10000:
            risk_factors.append(0.8)  # High risk in thin markets
        elif market_depth < 50000:
            risk_factors.append(0.4)  # Medium risk
        else:
            risk_factors.append(0.1)  # Low risk in deep markets
        
        # Spread risk
        spread_bps = detection.market_context.get("spread_bps", 0)
        if spread_bps > 100:
            risk_factors.append(0.9)  # High risk with wide spreads
        elif spread_bps > 50:
            risk_factors.append(0.5)  # Medium risk
        else:
            risk_factors.append(0.2)  # Low risk with tight spreads
        
        # Volatility risk
        volatility = detection.market_context.get("volatility", 0)
        if volatility > 0.05:  # 5% volatility
            risk_factors.append(0.8)
        elif volatility > 0.02:  # 2% volatility
            risk_factors.append(0.4)
        else:
            risk_factors.append(0.1)
        
        return min(1.0, sum(risk_factors) / len(risk_factors))
    
    def _get_pattern_confidence_multiplier(self, detection: DetectionEvent) -> float:
        """Get confidence multiplier based on detected patterns.
        
        Args:
            detection: Detection event
            
        Returns:
            Confidence multiplier
        """
        multiplier = 1.0
        
        for pattern in detection.patterns:
            pattern_weight = self.config.pattern_signal_weights.get(pattern.value, 0.5)
            multiplier *= (0.5 + pattern_weight * 0.5)  # Boost confidence for strong patterns
        
        return multiplier
    
    def _determine_urgency(self, detection: DetectionEvent, strength: SignalStrength) -> SignalUrgency:
        """Determine execution urgency for the signal.
        
        Args:
            detection: Detection event
            strength: Signal strength
            
        Returns:
            Execution urgency level
        """
        # Very strong signals with high confidence need immediate execution
        if strength == SignalStrength.VERY_STRONG and detection.confidence_score > 0.9:
            return SignalUrgency.IMMEDIATE
        
        # Strong signals need high urgency
        if strength == SignalStrength.STRONG:
            return SignalUrgency.HIGH
        
        # Moderate signals have medium urgency
        if strength == SignalStrength.MODERATE:
            return SignalUrgency.MEDIUM
        
        # Weak signals have low urgency
        return SignalUrgency.LOW
    
    def _calculate_price_targets(self, detection: DetectionEvent) -> tuple[Decimal | None, Decimal | None, Decimal | None]:
        """Calculate price targets for the signal.
        
        Args:
            detection: Detection event
            
        Returns:
            Tuple of (target_price, stop_price, limit_price)
        """
        current_price = detection.price_level
        
        # For buy signals (bid-side iceberg)
        if detection.side.value == "bid":
            # Target: expect price to move up as hidden demand is revealed
            target_price = current_price * Decimal("1.01")  # 1% upside
            
            # Stop: below the iceberg level (support level)
            stop_price = current_price * Decimal("0.995")  # 0.5% below
            
            # Limit: slightly above current price to ensure fill
            limit_price = current_price * Decimal("1.002")  # 0.2% above
            
        # For sell signals (ask-side iceberg)
        else:
            # Target: expect price to move down as hidden supply is revealed
            target_price = current_price * Decimal("0.99")  # 1% downside
            
            # Stop: above the iceberg level (resistance level)
            stop_price = current_price * Decimal("1.005")  # 0.5% above
            
            # Limit: slightly below current price to ensure fill
            limit_price = current_price * Decimal("0.998")  # 0.2% below
        
        return target_price, stop_price, limit_price
    
    def _calculate_position_size(self, detection: DetectionEvent, risk_score: float) -> Decimal:
        """Calculate recommended position size.
        
        Args:
            detection: Detection event
            risk_score: Risk assessment score
            
        Returns:
            Recommended position size
        """
        # Base size as a fraction of the detected iceberg
        base_size = detection.estimated_size * Decimal("0.1")  # 10% of iceberg size
        
        # Adjust for confidence
        confidence_adjustment = Decimal(str(detection.confidence_score))
        size = base_size * confidence_adjustment
        
        # Adjust for risk (higher risk = smaller position)
        risk_adjustment = Decimal(str(1.0 - risk_score * 0.5))
        size = size * risk_adjustment
        
        # Minimum and maximum bounds
        min_size = detection.visible_size * Decimal("0.5")  # At least half of visible size
        max_size = detection.estimated_size * Decimal("0.5")  # At most half of total iceberg
        
        return max(min_size, min(max_size, size))
    
    def _generate_reasoning(self, detection: DetectionEvent, signal_type: SignalType, strength: SignalStrength) -> str:
        """Generate human-readable reasoning for the signal.
        
        Args:
            detection: Detection event
            signal_type: Signal type
            strength: Signal strength
            
        Returns:
            Reasoning text
        """
        side_desc = "bid" if detection.side.value == "bid" else "ask"
        confidence_desc = f"{detection.confidence_score:.1%}"
        size_desc = f"{float(detection.estimated_size):,.0f}"
        hidden_desc = f"{detection.hidden_ratio:.1%}"
        
        patterns_desc = ", ".join([p.value.replace("_", " ") for p in detection.patterns])
        
        reasoning = (
            f"{strength.value.title()} {signal_type.value} signal based on iceberg detection "
            f"on {side_desc} side with {confidence_desc} confidence. "
            f"Estimated size: {size_desc} ({hidden_desc} hidden). "
            f"Detected patterns: {patterns_desc}."
        )
        
        if signal_type == SignalType.BUY:
            reasoning += " Hidden demand suggests potential upward price movement."
        elif signal_type == SignalType.SELL:
            reasoning += " Hidden supply suggests potential downward price pressure."
        
        return reasoning
    
    def _aggregate_signals(self, signals: list[TradingSignal]) -> list[TradingSignal]:
        """Aggregate multiple signals for the same symbol.
        
        Args:
            signals: List of signals to aggregate
            
        Returns:
            List of aggregated signals
        """
        if len(signals) <= 1:
            return signals
        
        # Group by signal type
        signal_groups = {}
        for signal in signals:
            signal_groups.setdefault(signal.signal_type, []).append(signal)
        
        aggregated = []
        
        for signal_type, group_signals in signal_groups.items():
            if len(group_signals) == 1:
                aggregated.extend(group_signals)
                continue
            
            # Create aggregated signal
            best_signal = max(group_signals, key=lambda s: s.confidence_score)
            
            # Combine detection events
            all_detections = []
            for signal in group_signals:
                all_detections.extend(signal.detection_events)
            
            # Average confidence and risk
            avg_confidence = sum(s.confidence_score for s in group_signals) / len(group_signals)
            avg_risk = sum(s.risk_score for s in group_signals) / len(group_signals)
            
            # Sum recommended sizes
            total_size = sum(s.size_recommendation or Decimal("0") for s in group_signals)
            
            # Create aggregated signal based on best signal
            aggregated_signal = TradingSignal(
                symbol=best_signal.symbol,
                exchange=best_signal.exchange,
                signal_type=signal_type,
                strength=best_signal.strength,
                urgency=best_signal.urgency,
                target_price=best_signal.target_price,
                stop_price=best_signal.stop_price,
                limit_price=best_signal.limit_price,
                size_recommendation=total_size,
                max_position_size=total_size * Decimal("1.5"),
                risk_score=avg_risk,
                confidence_score=avg_confidence,
                valid_until=best_signal.valid_until,
                execution_window_seconds=best_signal.execution_window_seconds,
                detection_events=all_detections,
                reasoning=f"Aggregated signal from {len(group_signals)} detections. " + best_signal.reasoning,
                metadata={
                    "aggregated_from": len(group_signals),
                    "individual_confidences": [s.confidence_score for s in group_signals],
                    **best_signal.metadata,
                },
                market_context=best_signal.market_context,
            )
            
            aggregated.append(aggregated_signal)
        
        return aggregated
    
    def _validate_signal(self, signal: TradingSignal) -> bool:
        """Validate a signal before emitting.
        
        Args:
            signal: Signal to validate
            
        Returns:
            True if signal is valid
        """
        # Check minimum strength requirement
        strength_order = {
            SignalStrength.WEAK: 0,
            SignalStrength.MODERATE: 1,
            SignalStrength.STRONG: 2,
            SignalStrength.VERY_STRONG: 3
        }
        
        if strength_order[signal.strength] < strength_order[self.config.min_strength_for_execution]:
            logger.debug(f"Signal filtered due to insufficient strength: {signal.strength}")
            return False
        
        # Check risk limits
        if self.config.enable_risk_filtering and signal.risk_score > self.config.max_risk_score:
            logger.debug(f"Signal filtered due to high risk: {signal.risk_score}")
            return False
        
        # Check market conditions
        if signal.market_context:
            market_depth = signal.market_context.get("market_depth", float("inf"))
            if market_depth < float(self.config.min_market_depth_for_signal):
                logger.debug(f"Signal filtered due to insufficient market depth: {market_depth}")
                return False
            
            spread_bps = signal.market_context.get("spread_bps", 0)
            if spread_bps > self.config.max_spread_bps_for_signal:
                logger.debug(f"Signal filtered due to wide spread: {spread_bps}bps")
                return False
        
        return True
    
    def _is_rate_limited(self, symbol: str) -> bool:
        """Check if signal generation is rate limited for a symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            True if rate limited
        """
        now = datetime.now(UTC)
        cutoff = now - timedelta(minutes=1)
        
        # Clean old signals
        if symbol in self.recent_signals:
            self.recent_signals[symbol] = [
                s for s in self.recent_signals[symbol]
                if s.timestamp > cutoff
            ]
        
        # Check rate limit
        recent_count = len(self.recent_signals.get(symbol, []))
        return recent_count >= self.config.max_signals_per_symbol_per_minute
    
    def _record_signal(self, signal: TradingSignal) -> None:
        """Record a generated signal for rate limiting and statistics.
        
        Args:
            signal: Generated signal
        """
        # Add to recent signals for rate limiting
        if signal.symbol not in self.recent_signals:
            self.recent_signals[signal.symbol] = []
        self.recent_signals[signal.symbol].append(signal)
        
        # Update statistics
        self.signal_statistics["total_signals_generated"] += 1
        
        type_key = signal.signal_type.value
        self.signal_statistics["signals_by_type"][type_key] = (
            self.signal_statistics["signals_by_type"].get(type_key, 0) + 1
        )
        
        strength_key = signal.strength.value
        self.signal_statistics["signals_by_strength"][strength_key] = (
            self.signal_statistics["signals_by_strength"].get(strength_key, 0) + 1
        )
        
        # Update average confidence (exponential moving average)
        alpha = 0.1
        self.signal_statistics["avg_confidence"] = (
            (1 - alpha) * self.signal_statistics["avg_confidence"] +
            alpha * signal.confidence_score
        )
    
    def get_statistics(self) -> dict[str, Any]:
        """Get signal generation statistics.
        
        Returns:
            Statistics dictionary
        """
        return self.signal_statistics.copy()
    
    def reset_statistics(self) -> None:
        """Reset signal generation statistics."""
        self.signal_statistics = {
            "total_signals_generated": 0,
            "signals_by_type": {},
            "signals_by_strength": {},
            "avg_confidence": 0.0,
            "filtered_signals": 0,
        }
        self.recent_signals.clear()
        logger.info("Reset signal generation statistics")