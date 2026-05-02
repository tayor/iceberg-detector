"""Price level persistence tracking for iceberg detection.

This module tracks how long price levels persist in the order book,
which can indicate the presence of large hidden orders being slowly executed.
"""

from datetime import datetime, timedelta
from decimal import Decimal

from ..data.models import OrderBook, OrderSide


class PriceLevelTracker:
    """Tracks individual price level over time."""

    def __init__(
        self,
        price: Decimal,
        side: OrderSide,
        initial_size: Decimal,
        initial_orders: int,
        timestamp: datetime,
    ):
        self.price = price
        self.side = side
        self.initial_size = initial_size
        self.initial_orders = initial_orders
        self.first_seen = timestamp
        self.last_seen = timestamp
        self.max_size = initial_size
        self.min_size = initial_size
        self.size_history: list[tuple[datetime, Decimal, int]] = [
            (timestamp, initial_size, initial_orders)
        ]
        self.is_active = True

    def update(self, size: Decimal, orders: int, timestamp: datetime) -> None:
        """Update price level with new data."""
        self.last_seen = timestamp
        self.max_size = max(self.max_size, size)
        self.min_size = min(self.min_size, size)
        self.size_history.append((timestamp, size, orders))

        # Keep only recent history (last 1000 updates or 1 hour)
        cutoff_time = timestamp - timedelta(hours=1)
        self.size_history = [
            (ts, sz, ord_cnt)
            for ts, sz, ord_cnt in self.size_history
            if ts >= cutoff_time
        ][
            -1000:
        ]  # Keep last 1000 updates

    def mark_inactive(self, timestamp: datetime) -> None:
        """Mark price level as removed from order book."""
        self.is_active = False
        self.last_seen = timestamp

    @property
    def lifetime_seconds(self) -> float:
        """Get lifetime of price level in seconds."""
        return (
            self.last_seen.replace(tzinfo=None) - self.first_seen.replace(tzinfo=None)
        ).total_seconds()

    @property
    def size_volatility(self) -> float:
        """Calculate volatility of size changes."""
        if len(self.size_history) < 2:
            return 0.0

        sizes = [float(size) for _, size, _ in self.size_history]
        mean_size = sum(sizes) / len(sizes)
        variance = sum((size - mean_size) ** 2 for size in sizes) / len(sizes)
        return variance**0.5

    @property
    def replenishment_count(self) -> int:
        """Count number of times size increased (potential replenishments)."""
        if len(self.size_history) < 2:
            return 0

        replenishments = 0
        for i in range(1, len(self.size_history)):
            prev_size = self.size_history[i - 1][1]
            curr_size = self.size_history[i][1]
            if curr_size > prev_size:
                replenishments += 1

        return replenishments


class PricePersistenceAnalyzer:
    """Analyzes price level persistence patterns for iceberg detection.

    Tracks how long price levels persist and how they change over time,
    looking for patterns that indicate large hidden orders.
    """

    def __init__(self, max_tracking_hours: int = 24):
        """Initialize persistence analyzer.

        Args:
            max_tracking_hours: Maximum hours to track price levels
        """
        self.max_tracking_hours = max_tracking_hours
        self._active_levels: dict[tuple[OrderSide, Decimal], PriceLevelTracker] = {}
        self._completed_levels: list[PriceLevelTracker] = []
        self._last_cleanup = datetime.utcnow().replace(tzinfo=None)

    def update_order_book(self, orderbook: OrderBook) -> None:
        """Update tracking with new order book snapshot."""
        self._cleanup_old_data(orderbook.timestamp)

        # Track current levels
        current_levels: set[tuple[OrderSide, Decimal]] = set()

        # Process bid levels
        for level in orderbook.bids.levels:
            key = (OrderSide.BUY, level.price)
            current_levels.add(key)

            if key in self._active_levels:
                # Update existing level
                self._active_levels[key].update(
                    level.size, level.order_count, orderbook.timestamp
                )
            else:
                # New level
                tracker = PriceLevelTracker(
                    level.price,
                    OrderSide.BUY,
                    level.size,
                    level.order_count,
                    orderbook.timestamp,
                )
                self._active_levels[key] = tracker

        # Process ask levels
        for level in orderbook.asks.levels:
            key = (OrderSide.SELL, level.price)
            current_levels.add(key)

            if key in self._active_levels:
                # Update existing level
                self._active_levels[key].update(
                    level.size, level.order_count, orderbook.timestamp
                )
            else:
                # New level
                tracker = PriceLevelTracker(
                    level.price,
                    OrderSide.SELL,
                    level.size,
                    level.order_count,
                    orderbook.timestamp,
                )
                self._active_levels[key] = tracker

        # Mark missing levels as inactive
        for key, tracker in list(self._active_levels.items()):
            if key not in current_levels:
                tracker.mark_inactive(orderbook.timestamp)
                self._completed_levels.append(tracker)
                del self._active_levels[key]

    def _cleanup_old_data(self, current_time: datetime) -> None:
        """Remove old tracking data."""
        if (
            current_time.replace(tzinfo=None) - self._last_cleanup.replace(tzinfo=None)
        ).total_seconds() < 3600:  # Cleanup hourly
            return

        cutoff_time = current_time.replace(tzinfo=None) - timedelta(
            hours=self.max_tracking_hours
        )

        # Clean completed levels
        self._completed_levels = [
            level
            for level in self._completed_levels
            if level.last_seen.replace(tzinfo=None) >= cutoff_time
        ]

        self._last_cleanup = current_time.replace(tzinfo=None)

    def calculate_persistence_metrics(
        self, min_lifetime_seconds: float = 60
    ) -> dict[str, float]:
        """Calculate price level persistence metrics.

        Args:
            min_lifetime_seconds: Minimum lifetime to consider for analysis

        Returns:
            Dictionary with persistence metrics
        """
        # Combine active and completed levels for analysis
        all_levels = list(self._active_levels.values()) + self._completed_levels

        # Filter by minimum lifetime
        qualifying_levels = [
            level
            for level in all_levels
            if level.lifetime_seconds >= min_lifetime_seconds
        ]

        if not qualifying_levels:
            return {
                "avg_lifetime": 0.0,
                "max_lifetime": 0.0,
                "persistent_level_count": 0.0,
                "avg_replenishments": 0.0,
                "high_replenishment_ratio": 0.0,
            }

        # Calculate metrics
        lifetimes = [level.lifetime_seconds for level in qualifying_levels]
        replenishments = [level.replenishment_count for level in qualifying_levels]

        avg_lifetime = sum(lifetimes) / len(lifetimes)
        max_lifetime = max(lifetimes)
        avg_replenishments = sum(replenishments) / len(replenishments)

        # Count levels with high replenishment activity (>= 3 replenishments)
        high_replenishment_levels = sum(1 for r in replenishments if r >= 3)
        high_replenishment_ratio = high_replenishment_levels / len(qualifying_levels)

        return {
            "avg_lifetime": avg_lifetime,
            "max_lifetime": max_lifetime,
            "persistent_level_count": float(len(qualifying_levels)),
            "avg_replenishments": avg_replenishments,
            "high_replenishment_ratio": high_replenishment_ratio,
        }

    def calculate_side_asymmetry(self) -> dict[str, float]:
        """Calculate asymmetry between bid and ask persistence."""
        all_levels = list(self._active_levels.values()) + self._completed_levels

        bid_levels = [level for level in all_levels if level.side == OrderSide.BUY]
        ask_levels = [level for level in all_levels if level.side == OrderSide.SELL]

        def calculate_side_metrics(levels: list[PriceLevelTracker]) -> dict[str, float]:
            if not levels:
                return {"avg_lifetime": 0.0, "avg_replenishments": 0.0}

            lifetimes = [level.lifetime_seconds for level in levels]
            replenishments = [level.replenishment_count for level in levels]

            return {
                "avg_lifetime": sum(lifetimes) / len(lifetimes),
                "avg_replenishments": sum(replenishments) / len(replenishments),
            }

        bid_metrics = calculate_side_metrics(bid_levels)
        ask_metrics = calculate_side_metrics(ask_levels)

        return {
            "bid_avg_lifetime": bid_metrics["avg_lifetime"],
            "ask_avg_lifetime": ask_metrics["avg_lifetime"],
            "bid_avg_replenishments": bid_metrics["avg_replenishments"],
            "ask_avg_replenishments": ask_metrics["avg_replenishments"],
            "lifetime_asymmetry": bid_metrics["avg_lifetime"]
            - ask_metrics["avg_lifetime"],
            "replenishment_asymmetry": bid_metrics["avg_replenishments"]
            - ask_metrics["avg_replenishments"],
        }

    def identify_iceberg_candidates(
        self,
        min_lifetime_seconds: float = 300,
        min_replenishments: int = 3,
        min_volatility: float = 0.1,
    ) -> list[dict]:
        """Identify price levels that may be iceberg orders.

        Args:
            min_lifetime_seconds: Minimum lifetime to consider
            min_replenishments: Minimum replenishment count
            min_volatility: Minimum size volatility

        Returns:
            List of candidate iceberg levels with metadata
        """
        candidates = []
        all_levels = list(self._active_levels.values()) + self._completed_levels

        for level in all_levels:
            if (
                level.lifetime_seconds >= min_lifetime_seconds
                and level.replenishment_count >= min_replenishments
                and level.size_volatility >= min_volatility
            ):

                candidate_info = {
                    "price": float(level.price),
                    "side": level.side.value,
                    "lifetime_seconds": level.lifetime_seconds,
                    "replenishment_count": level.replenishment_count,
                    "size_volatility": level.size_volatility,
                    "initial_size": float(level.initial_size),
                    "max_size": float(level.max_size),
                    "min_size": float(level.min_size),
                    "is_active": level.is_active,
                    "iceberg_score": self._calculate_iceberg_score(level),
                }
                candidates.append(candidate_info)

        # Sort by iceberg score (highest first)
        candidates.sort(key=lambda x: x["iceberg_score"], reverse=True)
        return candidates

    def _calculate_iceberg_score(self, level: PriceLevelTracker) -> float:
        """Calculate iceberg likelihood score for a price level."""
        # Factors that increase iceberg likelihood:
        # 1. Long lifetime
        # 2. Multiple replenishments
        # 3. High size volatility
        # 4. Consistent presence

        # Normalize factors
        lifetime_score = min(level.lifetime_seconds / 3600, 1.0)  # Max 1 hour
        replenishment_score = min(
            level.replenishment_count / 10, 1.0
        )  # Max 10 replenishments
        volatility_score = min(
            level.size_volatility / float(level.max_size), 1.0
        )  # Relative volatility

        # Weight the factors
        score = (
            lifetime_score * 0.4 + replenishment_score * 0.4 + volatility_score * 0.2
        )

        return score

    def get_current_persistent_levels(self, min_age_seconds: float = 60) -> list[dict]:
        """Get currently active persistent levels.

        Args:
            min_age_seconds: Minimum age to consider persistent

        Returns:
            List of persistent level information
        """
        current_time = datetime.utcnow().replace(tzinfo=None)
        persistent_levels = []

        for level in self._active_levels.values():
            age = (current_time - level.first_seen.replace(tzinfo=None)).total_seconds()
            if age >= min_age_seconds:
                level_info = {
                    "price": float(level.price),
                    "side": level.side.value,
                    "age_seconds": age,
                    "current_size": (
                        float(level.size_history[-1][1]) if level.size_history else 0.0
                    ),
                    "replenishment_count": level.replenishment_count,
                    "size_volatility": level.size_volatility,
                }
                persistent_levels.append(level_info)

        return persistent_levels

    def get_all_features(self) -> dict[str, float]:
        """Calculate all price persistence features.

        Returns:
            Dictionary with all calculated features
        """
        features = {}

        # Basic persistence metrics
        persistence = self.calculate_persistence_metrics()
        for key, value in persistence.items():
            features[f"persistence_{key}"] = value

        # Side asymmetry metrics
        asymmetry = self.calculate_side_asymmetry()
        for key, value in asymmetry.items():
            features[f"persistence_{key}"] = value

        # Count current persistent levels
        current_persistent = self.get_current_persistent_levels()
        features["persistence_current_count"] = float(len(current_persistent))

        # Iceberg candidate count
        candidates = self.identify_iceberg_candidates()
        features["persistence_iceberg_candidates"] = float(len(candidates))

        if candidates:
            features["persistence_max_iceberg_score"] = max(
                c["iceberg_score"] for c in candidates
            )
            features["persistence_avg_iceberg_score"] = sum(
                c["iceberg_score"] for c in candidates
            ) / len(candidates)
        else:
            features["persistence_max_iceberg_score"] = 0.0
            features["persistence_avg_iceberg_score"] = 0.0

        return features

    def clear_history(self) -> None:
        """Clear all tracking data."""
        self._active_levels.clear()
        self._completed_levels.clear()
