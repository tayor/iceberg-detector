"""Tests for position sizing strategies."""

from decimal import Decimal

import pytest

from iceberg_detector.trading.position_sizing import (
    AdaptivePositionSizer,
    EqualRiskSizer,
    FixedSizer,
    KellyCriterionSizer,
    PositionSizingConfig,
    SizingMethod,
    VolatilityBasedSizer,
    create_position_sizer,
)
from iceberg_detector.trading.signals import SignalStrength, SignalType, TradingSignal


def make_signal(**overrides) -> TradingSignal:
    data = {
        "symbol": "BTC-USDT",
        "exchange": "binance",
        "signal_type": SignalType.BUY,
        "strength": SignalStrength.STRONG,
        "confidence_score": 0.8,
        "reasoning": "test",
        "target_price": Decimal("100"),
        "stop_price": Decimal("95"),
        "limit_price": Decimal("99"),
    }
    data.update(overrides)
    return TradingSignal(**data)


def test_fixed_sizer_constraints():
    """Fixed sizer should respect max position size."""
    config = PositionSizingConfig(
        base_position_size=Decimal("2000"),
        max_position_size=Decimal("1500"),
        min_position_size=Decimal("100"),
        max_portfolio_allocation=1.0,
        max_single_symbol_allocation=1.0,
    )
    sizer = FixedSizer(config)

    result = sizer.calculate_position_size(
        make_signal(),
        portfolio_value=Decimal("10000"),
        market_data={"market_depth": 1000000},
    )

    assert result.recommended_size == Decimal("1500")
    assert "max_position_size" in result.constraints_applied


def test_volatility_sizer_adjustment():
    """Volatility adjustment should reduce sizing for high vol."""
    sizer = VolatilityBasedSizer()
    signal = make_signal()

    low_vol = sizer.calculate_position_size(
        signal,
        portfolio_value=Decimal("10000"),
        market_data={"volatility": 0.01, "market_depth": 1000000},
    )
    high_vol = sizer.calculate_position_size(
        signal,
        portfolio_value=Decimal("10000"),
        market_data={"volatility": 0.05, "market_depth": 1000000},
    )

    assert low_vol.recommended_size > high_vol.recommended_size


def test_kelly_sizer_caps_fraction():
    """Kelly sizing should respect max fraction cap."""
    config = PositionSizingConfig(kelly_max_fraction=0.1)
    sizer = KellyCriterionSizer(config)

    result = sizer.calculate_position_size(
        make_signal(),
        portfolio_value=Decimal("10000"),
        market_data={"historical_win_rate": 0.9, "avg_win_loss_ratio": 3.0},
    )

    assert result.scaling_factors["kelly_fraction"] <= 0.1


def test_equal_risk_sizer_without_stop():
    """Equal risk sizing should fall back to volatility estimate."""
    sizer = EqualRiskSizer()

    signal = make_signal(stop_price=None, limit_price=None)
    result = sizer.calculate_position_size(
        signal,
        portfolio_value=Decimal("10000"),
        market_data={"volatility": 0.02, "market_depth": 1000000},
    )

    assert result.recommended_size > 0
    assert result.method_used == SizingMethod.EQUAL_RISK


def test_adaptive_position_sizer_metadata():
    """Adaptive sizing should include per-strategy outputs."""
    sizer = AdaptivePositionSizer()

    result = sizer.calculate_position_size(
        make_signal(),
        portfolio_value=Decimal("10000"),
        market_data={"volatility": 0.02, "market_depth": 1000000},
    )

    assert result.calculation_metadata["individual_sizes"]
    assert result.calculation_metadata["strategy_weights"]


def test_create_position_sizer_factory():
    """Factory should create expected sizer implementations."""
    assert isinstance(create_position_sizer(SizingMethod.FIXED), FixedSizer)
    assert isinstance(
        create_position_sizer(SizingMethod.VOLATILITY_ADJUSTED), VolatilityBasedSizer
    )
    assert isinstance(
        create_position_sizer(SizingMethod.KELLY_CRITERION), KellyCriterionSizer
    )
    assert isinstance(create_position_sizer(SizingMethod.EQUAL_RISK), EqualRiskSizer)

    with pytest.raises(ValueError):
        create_position_sizer(SizingMethod.LIQUIDITY_ADJUSTED)
