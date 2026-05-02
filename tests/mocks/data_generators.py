"""Mock data generators for testing iceberg detection components.

This module provides realistic mock data generation for order books, trades,
and market scenarios to support comprehensive testing.
"""

import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from iceberg_detector.data.models import (
    OrderBook,
    OrderBookSide,
    OrderSide,
    Trade,
    TradeType,
)


class MockOrderBookGenerator:
    """Generates realistic mock order book data for testing."""

    def __init__(
        self,
        base_price: Decimal = Decimal("50000"),
        spread_bps: int = 10,
        depth_levels: int = 20,
        min_size: Decimal = Decimal("100"),
        max_size: Decimal = Decimal("10000"),
    ):
        """Initialize mock order book generator.

        Args:
            base_price: Base price for order book
            spread_bps: Bid-ask spread in basis points
            depth_levels: Number of price levels per side
            min_size: Minimum order size
            max_size: Maximum order size
        """
        self.base_price = base_price
        self.spread_bps = spread_bps
        self.depth_levels = depth_levels
        self.min_size = min_size
        self.max_size = max_size

    def generate_orderbook(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        timestamp: datetime | None = None,
    ) -> OrderBook:
        """Generate a single order book snapshot.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            timestamp: Book timestamp

        Returns:
            Generated order book
        """
        if timestamp is None:
            timestamp = datetime.now(UTC)

        # Calculate spread
        spread = self.base_price * Decimal(self.spread_bps) / Decimal("10000")
        bid_price = self.base_price - spread / 2
        ask_price = self.base_price + spread / 2

        # Generate bid side
        bids = OrderBookSide(side=OrderSide.BUY)
        for i in range(self.depth_levels):
            price = bid_price - Decimal(i) * Decimal("1")
            size = self._generate_size()
            order_count = random.randint(1, 5)
            bids.add_level(price, size, order_count)

        # Generate ask side
        asks = OrderBookSide(side=OrderSide.SELL)
        for i in range(self.depth_levels):
            price = ask_price + Decimal(i) * Decimal("1")
            size = self._generate_size()
            order_count = random.randint(1, 5)
            asks.add_level(price, size, order_count)

        return OrderBook(
            symbol=symbol, exchange=exchange, timestamp=timestamp, bids=bids, asks=asks
        )

    def generate_orderbook_sequence(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        start_time: datetime | None = None,
        count: int = 100,
        interval_seconds: int = 1,
    ) -> list[OrderBook]:
        """Generate a sequence of order books over time.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Start timestamp
            count: Number of order books to generate
            interval_seconds: Time interval between books

        Returns:
            List of order book snapshots
        """
        if start_time is None:
            start_time = datetime.now(UTC) - timedelta(seconds=count * interval_seconds)

        orderbooks = []
        for i in range(count):
            timestamp = start_time + timedelta(seconds=i * interval_seconds)

            # Add some price drift over time
            price_drift = Decimal(random.uniform(-0.01, 0.01))
            self.base_price = self.base_price * (Decimal("1") + price_drift)

            orderbook = self.generate_orderbook(symbol, exchange, timestamp)
            orderbooks.append(orderbook)

        return orderbooks

    def generate_iceberg_orderbook(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        timestamp: datetime | None = None,
        iceberg_side: OrderSide = OrderSide.BUY,
        iceberg_price_level: int = 0,
        visible_size: Decimal = Decimal("5000"),
        total_iceberg_size: Decimal = Decimal("50000"),
    ) -> OrderBook:
        """Generate an order book with an iceberg order present.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            timestamp: Book timestamp
            iceberg_side: Side where iceberg is located
            iceberg_price_level: Price level index for iceberg
            visible_size: Visible portion of iceberg
            total_iceberg_size: Total iceberg size (for metadata)

        Returns:
            Order book with iceberg characteristics
        """
        # Generate base order book
        orderbook = self.generate_orderbook(symbol, exchange, timestamp)

        # Modify the specified level to show iceberg characteristics
        if iceberg_side == OrderSide.BUY and iceberg_price_level < len(
            orderbook.bids.levels
        ):
            # Replace the level with iceberg-sized visible portion
            level = orderbook.bids.levels[iceberg_price_level]
            orderbook.bids.levels[iceberg_price_level] = type(level)(
                price=level.price, size=visible_size, order_count=level.order_count
            )
        elif iceberg_side == OrderSide.SELL and iceberg_price_level < len(
            orderbook.asks.levels
        ):
            level = orderbook.asks.levels[iceberg_price_level]
            orderbook.asks.levels[iceberg_price_level] = type(level)(
                price=level.price, size=visible_size, order_count=level.order_count
            )

        return orderbook

    def _generate_size(self) -> Decimal:
        """Generate a random order size."""
        # Use exponential distribution to simulate realistic order sizes
        lambda_param = 1.0 / float(self.max_size - self.min_size)
        random_size = random.expovariate(lambda_param)
        size = self.min_size + Decimal(
            str(min(random_size, float(self.max_size - self.min_size)))
        )
        return size.quantize(Decimal("0.01"))


class MockTradeGenerator:
    """Generates realistic mock trade data for testing."""

    def __init__(
        self,
        base_price: Decimal = Decimal("50000"),
        price_volatility: float = 0.001,
        min_trade_size: Decimal = Decimal("10"),
        max_trade_size: Decimal = Decimal("1000"),
    ):
        """Initialize mock trade generator.

        Args:
            base_price: Base trade price
            price_volatility: Price volatility factor
            min_trade_size: Minimum trade size
            max_trade_size: Maximum trade size
        """
        self.base_price = base_price
        self.price_volatility = price_volatility
        self.min_trade_size = min_trade_size
        self.max_trade_size = max_trade_size

    def generate_trade(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        timestamp: datetime | None = None,
        trade_id: str | None = None,
    ) -> Trade:
        """Generate a single trade.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            timestamp: Trade timestamp
            trade_id: Trade identifier

        Returns:
            Generated trade
        """
        if timestamp is None:
            timestamp = datetime.now(UTC)

        if trade_id is None:
            trade_id = f"trade_{random.randint(100000, 999999)}"

        # Generate price with some volatility
        price_change = Decimal(
            str(random.uniform(-self.price_volatility, self.price_volatility))
        )
        price = self.base_price * (Decimal("1") + price_change)

        # Generate size
        size_factor = random.expovariate(2.0)  # Exponential distribution
        size = self.min_trade_size + Decimal(str(size_factor)) * (
            self.max_trade_size - self.min_trade_size
        )
        size = size.quantize(Decimal("0.001"))

        # Random side
        side = random.choice([TradeType.BUY, TradeType.SELL])

        return Trade(
            trade_id=trade_id,
            symbol=symbol,
            exchange=exchange,
            price=price,
            size=size,
            side=side,
            timestamp=timestamp,
            buyer_order_id=f"buyer_{random.randint(10000, 99999)}",
            seller_order_id=f"seller_{random.randint(10000, 99999)}",
        )

    def generate_trade_sequence(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        start_time: datetime | None = None,
        count: int = 100,
        avg_interval_seconds: float = 5.0,
    ) -> list[Trade]:
        """Generate a sequence of trades over time.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            start_time: Start timestamp
            count: Number of trades to generate
            avg_interval_seconds: Average time between trades

        Returns:
            List of trades in chronological order
        """
        if start_time is None:
            start_time = datetime.now(UTC) - timedelta(
                seconds=count * avg_interval_seconds
            )

        trades = []
        current_time = start_time

        for i in range(count):
            # Random interval with Poisson-like distribution
            interval = random.expovariate(1.0 / avg_interval_seconds)
            current_time += timedelta(seconds=interval)

            # Update base price for trend
            if random.random() < 0.1:  # 10% chance of price update
                trend = Decimal(str(random.uniform(-0.005, 0.005)))
                self.base_price = self.base_price * (Decimal("1") + trend)

            trade = self.generate_trade(
                symbol=symbol,
                exchange=exchange,
                timestamp=current_time,
                trade_id=f"trade_{i:06d}",
            )
            trades.append(trade)

        return trades

    def generate_iceberg_trades(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        iceberg_price: Decimal = Decimal("50000"),
        iceberg_size: Decimal = Decimal("50000"),
        slice_size: Decimal = Decimal("5000"),
        start_time: datetime | None = None,
        execution_duration_minutes: int = 30,
    ) -> list[Trade]:
        """Generate trades that simulate iceberg order execution.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            iceberg_price: Price level of iceberg
            iceberg_size: Total iceberg size
            slice_size: Size of each visible slice
            start_time: Start of execution
            execution_duration_minutes: Total execution time

        Returns:
            List of trades simulating iceberg execution
        """
        if start_time is None:
            start_time = datetime.now(UTC) - timedelta(
                minutes=execution_duration_minutes
            )

        trades = []
        remaining_size = iceberg_size
        current_time = start_time
        trade_counter = 0

        while remaining_size > 0:
            # Size of this execution
            execution_size = min(slice_size, remaining_size)

            # Break execution into smaller pieces
            pieces = max(1, int(execution_size / Decimal("500")))  # ~500 per piece
            piece_size = execution_size / pieces

            for _ in range(pieces):
                # Add some time between pieces
                current_time += timedelta(seconds=random.uniform(10, 60))

                # Add some price noise but keep close to iceberg level
                price_noise = Decimal(str(random.uniform(-0.001, 0.001)))
                trade_price = iceberg_price * (Decimal("1") + price_noise)

                trade = Trade(
                    trade_id=f"iceberg_trade_{trade_counter:06d}",
                    symbol=symbol,
                    exchange=exchange,
                    price=trade_price,
                    size=piece_size.quantize(Decimal("0.001")),
                    side=TradeType.BUY,  # Assume buying iceberg
                    timestamp=current_time,
                    buyer_order_id=f"iceberg_buyer_{trade_counter}",
                    seller_order_id=f"seller_{random.randint(10000, 99999)}",
                )
                trades.append(trade)
                trade_counter += 1

            remaining_size -= execution_size

            # Wait before next slice appears
            if remaining_size > 0:
                current_time += timedelta(minutes=random.uniform(2, 8))

        return trades


class MockIcebergGenerator:
    """Generates complete iceberg scenarios with coordinated order book and trade data."""

    def __init__(self):
        """Initialize iceberg scenario generator."""
        self.orderbook_gen = MockOrderBookGenerator()
        self.trade_gen = MockTradeGenerator()

    def generate_iceberg_scenario(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        scenario_duration_minutes: int = 60,
        iceberg_size: Decimal = Decimal("100000"),
        visible_ratio: float = 0.1,
    ) -> tuple[list[OrderBook], list[Trade]]:
        """Generate a complete iceberg scenario with coordinated data.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            scenario_duration_minutes: Duration of scenario
            iceberg_size: Total iceberg size
            visible_ratio: Ratio of iceberg that's visible

        Returns:
            Tuple of (orderbooks, trades) showing iceberg behavior
        """
        visible_size = iceberg_size * Decimal(str(visible_ratio))
        iceberg_price = self.orderbook_gen.base_price

        start_time = datetime.now(UTC) - timedelta(minutes=scenario_duration_minutes)

        # Generate order book sequence with iceberg present
        orderbooks = []
        current_time = start_time

        # Pre-iceberg period
        pre_books = self.orderbook_gen.generate_orderbook_sequence(
            symbol, exchange, current_time, 20, 10
        )
        orderbooks.extend(pre_books)
        current_time += timedelta(seconds=20 * 10)

        # Iceberg period - show refill pattern
        for refill_cycle in range(5):  # 5 refill cycles
            # Show iceberg present
            for _ in range(10):
                orderbook = self.orderbook_gen.generate_iceberg_orderbook(
                    symbol,
                    exchange,
                    current_time,
                    iceberg_side=OrderSide.BUY,
                    iceberg_price_level=0,
                    visible_size=visible_size,
                )
                orderbooks.append(orderbook)
                current_time += timedelta(seconds=30)

            # Show depletion (size goes to normal)
            for _ in range(3):
                orderbook = self.orderbook_gen.generate_orderbook(
                    symbol, exchange, current_time
                )
                orderbooks.append(orderbook)
                current_time += timedelta(seconds=10)

            # Pause before refill
            current_time += timedelta(minutes=2)

        # Post-iceberg period
        post_books = self.orderbook_gen.generate_orderbook_sequence(
            symbol, exchange, current_time, 10, 10
        )
        orderbooks.extend(post_books)

        # Generate coordinated trades
        iceberg_trades = self.trade_gen.generate_iceberg_trades(
            symbol,
            exchange,
            iceberg_price,
            iceberg_size,
            visible_size,
            start_time + timedelta(minutes=5),
            scenario_duration_minutes - 10,
        )

        # Add some noise trades
        noise_trades = self.trade_gen.generate_trade_sequence(
            symbol, exchange, start_time, 100, 10
        )

        # Combine and sort trades
        all_trades = iceberg_trades + noise_trades
        all_trades.sort(key=lambda t: t.timestamp)

        return orderbooks, all_trades


class MockMarketDataGenerator:
    """Generates comprehensive market data scenarios for testing."""

    def __init__(self):
        """Initialize market data generator."""
        self.orderbook_gen = MockOrderBookGenerator()
        self.trade_gen = MockTradeGenerator()
        self.iceberg_gen = MockIcebergGenerator()

    def generate_market_session(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        session_hours: int = 24,
        include_icebergs: int = 3,
        market_volatility: str = "normal",
    ) -> tuple[list[OrderBook], list[Trade]]:
        """Generate a complete market trading session.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            session_hours: Duration in hours
            include_icebergs: Number of iceberg scenarios to include
            market_volatility: Market condition ("low", "normal", "high")

        Returns:
            Tuple of (orderbooks, trades) for the session
        """
        # Adjust parameters based on volatility
        volatility_params = {
            "low": {"price_vol": 0.0005, "spread_bps": 5, "trade_freq": 15},
            "normal": {"price_vol": 0.001, "spread_bps": 10, "trade_freq": 10},
            "high": {"price_vol": 0.005, "spread_bps": 25, "trade_freq": 5},
        }

        params = volatility_params.get(market_volatility, volatility_params["normal"])

        # Update generator parameters
        self.orderbook_gen.spread_bps = params["spread_bps"]
        self.trade_gen.price_volatility = params["price_vol"]

        start_time = datetime.now(UTC) - timedelta(hours=session_hours)

        all_orderbooks = []
        all_trades = []

        # Divide session into segments
        segment_duration = (
            session_hours * 60 // (include_icebergs + 1)
        )  # minutes per segment

        current_time = start_time

        for i in range(include_icebergs + 1):
            if i < include_icebergs:
                # Generate iceberg scenario
                segment_books, segment_trades = (
                    self.iceberg_gen.generate_iceberg_scenario(
                        symbol,
                        exchange,
                        segment_duration,
                        iceberg_size=Decimal(str(random.uniform(50000, 200000))),
                        visible_ratio=random.uniform(0.05, 0.3),
                    )
                )
            else:
                # Generate normal market activity
                segment_books = self.orderbook_gen.generate_orderbook_sequence(
                    symbol,
                    exchange,
                    current_time,
                    segment_duration,
                    30,  # Every 30 seconds
                )
                segment_trades = self.trade_gen.generate_trade_sequence(
                    symbol,
                    exchange,
                    current_time,
                    segment_duration * 6,
                    params["trade_freq"],  # trades per segment
                )

            all_orderbooks.extend(segment_books)
            all_trades.extend(segment_trades)
            current_time += timedelta(minutes=segment_duration)

        # Sort everything by timestamp
        all_orderbooks.sort(key=lambda ob: ob.timestamp)
        all_trades.sort(key=lambda t: t.timestamp)

        return all_orderbooks, all_trades

    def generate_stress_test_data(
        self,
        symbol: str = "BTCUSDT",
        exchange: str = "binance",
        data_points: int = 10000,
        error_rate: float = 0.01,
    ) -> tuple[list[OrderBook], list[Trade]]:
        """Generate stress test data with edge cases and errors.

        Args:
            symbol: Trading symbol
            exchange: Exchange name
            data_points: Number of data points to generate
            error_rate: Fraction of data with errors/edge cases

        Returns:
            Tuple of (orderbooks, trades) including edge cases
        """
        orderbooks = []
        trades = []

        start_time = datetime.now(UTC) - timedelta(seconds=data_points)

        for i in range(data_points):
            timestamp = start_time + timedelta(seconds=i)

            # Occasionally generate edge cases
            if random.random() < error_rate:
                # Generate problematic data
                if random.random() < 0.3:
                    # Empty order book
                    orderbook = OrderBook(
                        symbol=symbol,
                        exchange=exchange,
                        timestamp=timestamp,
                        bids=OrderBookSide(side=OrderSide.BUY),
                        asks=OrderBookSide(side=OrderSide.SELL),
                    )
                elif random.random() < 0.5:
                    # Crossed book
                    orderbook = self.orderbook_gen.generate_orderbook(
                        symbol, exchange, timestamp
                    )
                    # Force crossed book by making bid > ask
                    if orderbook.bids.levels and orderbook.asks.levels:
                        orderbook.bids.levels[0] = type(orderbook.bids.levels[0])(
                            price=orderbook.asks.levels[0].price + Decimal("10"),
                            size=orderbook.bids.levels[0].size,
                            order_count=orderbook.bids.levels[0].order_count,
                        )
                else:
                    # Extremely wide spread
                    self.orderbook_gen.spread_bps = 1000  # 10% spread
                    orderbook = self.orderbook_gen.generate_orderbook(
                        symbol, exchange, timestamp
                    )
                    self.orderbook_gen.spread_bps = 10  # Reset

                orderbooks.append(orderbook)

            else:
                # Generate normal data
                orderbook = self.orderbook_gen.generate_orderbook(
                    symbol, exchange, timestamp
                )
                orderbooks.append(orderbook)

            # Generate corresponding trade
            if random.random() < 0.8:  # 80% chance of trade per orderbook
                trade = self.trade_gen.generate_trade(symbol, exchange, timestamp)
                trades.append(trade)

        return orderbooks, trades


class MockFeatureGenerator:
    """Generates mock feature vectors for testing."""

    def __init__(self):
        """Initialize feature generator."""
        self.feature_names = [
            "volume_clustering_iceberg_probability",
            "trade_size_60s_iceberg_probability",
            "trade_size_300s_iceberg_probability",
            "persistence_iceberg_candidates",
            "persistence_avg_lifetime",
            "persistence_max_lifetime",
            "imbalance_volume_momentum",
            "imbalance_trade_momentum",
            "volume_concentration_bid_gini",
            "volume_concentration_ask_gini",
            "volume_concentration_gini_asymmetry",
            "volume_profile_cluster_ratio",
            "volume_profile_outlier_ratio",
            "trade_size_60s_mean",
            "trade_size_60s_std",
            "trade_size_300s_mean",
            "trade_size_300s_std",
        ]

    def generate_features(
        self, iceberg_probability: float = 0.0, add_noise: bool = True
    ) -> dict[str, float]:
        """Generate feature vector.

        Args:
            iceberg_probability: Likelihood that this represents iceberg (0-1)
            add_noise: Whether to add realistic noise

        Returns:
            Dictionary of feature values
        """
        features = {}

        # Base feature values
        base_values = {
            "volume_clustering_iceberg_probability": iceberg_probability,
            "trade_size_60s_iceberg_probability": iceberg_probability,
            "trade_size_300s_iceberg_probability": iceberg_probability * 0.8,
            "persistence_iceberg_candidates": iceberg_probability * 3.0,
            "persistence_avg_lifetime": 300.0 + iceberg_probability * 600.0,
            "persistence_max_lifetime": 600.0 + iceberg_probability * 1200.0,
            "imbalance_volume_momentum": random.uniform(-0.5, 0.5),
            "imbalance_trade_momentum": random.uniform(-0.3, 0.3),
            "volume_concentration_bid_gini": 0.3 + iceberg_probability * 0.4,
            "volume_concentration_ask_gini": 0.3 + random.uniform(0, 0.4),
            "volume_concentration_gini_asymmetry": iceberg_probability * 0.3,
            "volume_profile_cluster_ratio": 0.2 + iceberg_probability * 0.6,
            "volume_profile_outlier_ratio": 0.1 + iceberg_probability * 0.2,
            "trade_size_60s_mean": 100.0 + random.uniform(-30, 30),
            "trade_size_60s_std": 50.0 + random.uniform(-20, 20),
            "trade_size_300s_mean": 120.0 + random.uniform(-40, 40),
            "trade_size_300s_std": 60.0 + random.uniform(-25, 25),
        }

        for name in self.feature_names:
            base_value = base_values.get(name, 0.0)

            if add_noise:
                # Add realistic noise
                noise_factor = random.uniform(0.8, 1.2)
                noise = random.uniform(-0.05, 0.05)
                value = base_value * noise_factor + noise

                # Clamp probability features to [0, 1]
                if "probability" in name or "ratio" in name:
                    value = max(0.0, min(1.0, value))
                elif "gini" in name:
                    value = max(0.0, min(1.0, value))

            else:
                value = base_value

            features[name] = value

        return features

    def generate_feature_sequence(
        self,
        count: int = 100,
        iceberg_periods: list[tuple[int, int]] = None,
        base_iceberg_prob: float = 0.8,
    ) -> list[dict[str, float]]:
        """Generate sequence of feature vectors with iceberg periods.

        Args:
            count: Number of feature vectors
            iceberg_periods: List of (start, end) indices for iceberg periods
            base_iceberg_prob: Probability during iceberg periods

        Returns:
            List of feature dictionaries
        """
        if iceberg_periods is None:
            iceberg_periods = [(20, 40), (70, 85)]

        features_sequence = []

        for i in range(count):
            # Check if we're in an iceberg period
            in_iceberg = any(start <= i <= end for start, end in iceberg_periods)

            if in_iceberg:
                prob = base_iceberg_prob + random.uniform(-0.1, 0.1)
                prob = max(0.0, min(1.0, prob))
            else:
                prob = random.uniform(0.0, 0.3)  # Background probability

            features = self.generate_features(prob, add_noise=True)
            features_sequence.append(features)

        return features_sequence
