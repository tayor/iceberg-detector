"""Order flow imbalance feature calculations.

This module implements various order flow imbalance metrics that are key indicators
for detecting iceberg orders. These features capture the asymmetry between buy and
sell side liquidity and order flow patterns.
"""

from datetime import datetime, timedelta
from decimal import Decimal

from ..data.models import OrderBook, Trade, TradeType


class OrderFlowImbalanceCalculator:
    """Calculator for order flow imbalance metrics.

    Provides various measures of order flow imbalance that can indicate
    the presence of hidden liquidity or iceberg orders.
    """

    def __init__(self, lookback_periods: list[int] | None = None):
        """Initialize calculator with lookback periods.

        Args:
            lookback_periods: List of lookback periods in seconds for rolling calculations
        """
        self.lookback_periods = lookback_periods or [
            30,
            60,
            300,
            900,
        ]  # 30s, 1m, 5m, 15m
        self._trade_history: list[tuple[datetime, Trade]] = []
        self._orderbook_history: list[tuple[datetime, OrderBook]] = []

    def add_trade(self, trade: Trade) -> None:
        """Add trade to history for rolling calculations."""
        self._trade_history.append((trade.timestamp, trade))
        self._cleanup_old_data()

    def add_orderbook(self, orderbook: OrderBook) -> None:
        """Add order book snapshot to history for rolling calculations."""
        self._orderbook_history.append((orderbook.timestamp, orderbook))
        self._cleanup_old_data()

    def _cleanup_old_data(self) -> None:
        """Remove data older than maximum lookback period."""
        if not self._trade_history and not self._orderbook_history:
            return

        max_lookback = max(self.lookback_periods)
        current_time = datetime.utcnow().replace(
            tzinfo=None
        )  # Make timezone-naive for comparison
        cutoff_time = current_time - timedelta(seconds=max_lookback)

        # Clean trade history
        self._trade_history = [
            (ts, trade)
            for ts, trade in self._trade_history
            if ts.replace(tzinfo=None) >= cutoff_time
        ]

        # Clean orderbook history
        self._orderbook_history = [
            (ts, ob)
            for ts, ob in self._orderbook_history
            if ts.replace(tzinfo=None) >= cutoff_time
        ]

    def calculate_static_imbalance(
        self, orderbook: OrderBook, levels: int = 5
    ) -> float:
        """Calculate static order book imbalance.

        Args:
            orderbook: Current order book snapshot
            levels: Number of price levels to consider

        Returns:
            Imbalance ratio [-1, 1] where -1 is all asks, +1 is all bids
        """
        bid_volume = sum(level.size for level in orderbook.bids.levels[:levels])
        ask_volume = sum(level.size for level in orderbook.asks.levels[:levels])

        total_volume = bid_volume + ask_volume
        if total_volume == 0:
            return 0.0

        # Return normalized imbalance: (bids - asks) / (bids + asks)
        return float((bid_volume - ask_volume) / total_volume)

    def calculate_weighted_imbalance(
        self, orderbook: OrderBook, levels: int = 5
    ) -> float:
        """Calculate price-weighted order book imbalance.

        Weights price levels by their distance from mid-price.
        Closer levels get higher weights.

        Args:
            orderbook: Current order book snapshot
            levels: Number of price levels to consider

        Returns:
            Weighted imbalance ratio
        """
        mid_price = orderbook.mid_price
        if not mid_price:
            return 0.0

        weighted_bid_volume = Decimal("0")
        weighted_ask_volume = Decimal("0")

        # Calculate weighted volumes
        for i, level in enumerate(orderbook.bids.levels[:levels]):
            weight = Decimal("1") / (
                Decimal(str(i + 1))
            )  # Weight decreases with distance
            price_weight = level.price / mid_price  # Higher prices get more weight
            weighted_bid_volume += level.size * weight * price_weight

        for i, level in enumerate(orderbook.asks.levels[:levels]):
            weight = Decimal("1") / (Decimal(str(i + 1)))
            price_weight = mid_price / level.price  # Lower prices get more weight
            weighted_ask_volume += level.size * weight * price_weight

        total_weighted = weighted_bid_volume + weighted_ask_volume
        if total_weighted == 0:
            return 0.0

        return float((weighted_bid_volume - weighted_ask_volume) / total_weighted)

    def calculate_order_count_imbalance(
        self, orderbook: OrderBook, levels: int = 5
    ) -> float:
        """Calculate imbalance based on order counts rather than volumes.

        Args:
            orderbook: Current order book snapshot
            levels: Number of price levels to consider

        Returns:
            Order count imbalance ratio
        """
        bid_orders = sum(level.order_count for level in orderbook.bids.levels[:levels])
        ask_orders = sum(level.order_count for level in orderbook.asks.levels[:levels])

        total_orders = bid_orders + ask_orders
        if total_orders == 0:
            return 0.0

        return float((bid_orders - ask_orders) / total_orders)

    def calculate_trade_flow_imbalance(
        self, period_seconds: int = 60
    ) -> dict[str, float]:
        """Calculate trade flow imbalance over specified period.

        Args:
            period_seconds: Lookback period in seconds

        Returns:
            Dictionary with trade flow metrics
        """
        if not self._trade_history:
            return {
                "volume_imbalance": 0.0,
                "count_imbalance": 0.0,
                "aggressive_buy_ratio": 0.0,
                "trade_intensity": 0.0,
            }

        cutoff_time = datetime.utcnow().replace(tzinfo=None) - timedelta(
            seconds=period_seconds
        )
        recent_trades = [
            trade
            for ts, trade in self._trade_history
            if ts.replace(tzinfo=None) >= cutoff_time
        ]

        if not recent_trades:
            return {
                "volume_imbalance": 0.0,
                "count_imbalance": 0.0,
                "aggressive_buy_ratio": 0.0,
                "trade_intensity": 0.0,
            }

        # Calculate volume and count imbalances
        buy_volume = sum(
            trade.size for trade in recent_trades if trade.side == TradeType.BUY
        )
        sell_volume = sum(
            trade.size for trade in recent_trades if trade.side == TradeType.SELL
        )
        buy_count = sum(1 for trade in recent_trades if trade.side == TradeType.BUY)
        sell_count = sum(1 for trade in recent_trades if trade.side == TradeType.SELL)

        total_volume = buy_volume + sell_volume
        total_count = buy_count + sell_count

        volume_imbalance = (
            float((buy_volume - sell_volume) / total_volume)
            if total_volume > 0
            else 0.0
        )
        count_imbalance = (
            float((buy_count - sell_count) / total_count) if total_count > 0 else 0.0
        )
        aggressive_buy_ratio = (
            float(buy_count / total_count) if total_count > 0 else 0.0
        )
        trade_intensity = len(recent_trades) / period_seconds  # trades per second

        return {
            "volume_imbalance": volume_imbalance,
            "count_imbalance": count_imbalance,
            "aggressive_buy_ratio": aggressive_buy_ratio,
            "trade_intensity": trade_intensity,
        }

    def calculate_rolling_imbalances(
        self, orderbook: OrderBook
    ) -> dict[str, dict[str, float]]:
        """Calculate imbalances over multiple time periods.

        Args:
            orderbook: Current order book snapshot

        Returns:
            Dictionary with imbalances for each lookback period
        """
        results = {}

        # Static imbalances (current snapshot)
        results["static"] = {
            "volume_imbalance": self.calculate_static_imbalance(orderbook),
            "weighted_imbalance": self.calculate_weighted_imbalance(orderbook),
            "order_count_imbalance": self.calculate_order_count_imbalance(orderbook),
        }

        # Rolling trade flow imbalances
        for period in self.lookback_periods:
            period_name = f"{period}s"
            results[period_name] = self.calculate_trade_flow_imbalance(period)

        return results

    def calculate_imbalance_momentum(self, orderbook: OrderBook) -> dict[str, float]:
        """Calculate momentum of imbalance changes.

        Measures how quickly imbalance is changing over time.

        Args:
            orderbook: Current order book snapshot

        Returns:
            Dictionary with momentum metrics
        """
        if len(self._orderbook_history) < 2:
            return {"volume_momentum": 0.0, "count_momentum": 0.0}

        # Get recent snapshots
        recent_snapshots = self._orderbook_history[-10:]  # Last 10 snapshots

        if len(recent_snapshots) < 2:
            return {"volume_momentum": 0.0, "count_momentum": 0.0}

        # Calculate imbalances for each snapshot
        volume_imbalances = []
        count_imbalances = []

        for _, ob in recent_snapshots:
            vol_imb = self.calculate_static_imbalance(ob)
            cnt_imb = self.calculate_order_count_imbalance(ob)
            volume_imbalances.append(vol_imb)
            count_imbalances.append(cnt_imb)

        # Calculate momentum as rate of change
        volume_momentum = 0.0
        count_momentum = 0.0

        if len(volume_imbalances) >= 2:
            volume_momentum = volume_imbalances[-1] - volume_imbalances[0]
            count_momentum = count_imbalances[-1] - count_imbalances[0]

        return {"volume_momentum": volume_momentum, "count_momentum": count_momentum}

    def get_all_features(self, orderbook: OrderBook) -> dict[str, float]:
        """Calculate all order flow imbalance features.

        Args:
            orderbook: Current order book snapshot

        Returns:
            Dictionary with all calculated features
        """
        features = {}

        # Rolling imbalances
        rolling_imbalances = self.calculate_rolling_imbalances(orderbook)
        for period, metrics in rolling_imbalances.items():
            for metric, value in metrics.items():
                features[f"imbalance_{period}_{metric}"] = value

        # Momentum features
        momentum = self.calculate_imbalance_momentum(orderbook)
        for metric, value in momentum.items():
            features[f"imbalance_{metric}"] = value

        return features

    def clear_history(self) -> None:
        """Clear all historical data."""
        self._trade_history.clear()
        self._orderbook_history.clear()
