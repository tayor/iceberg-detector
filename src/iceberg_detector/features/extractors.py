"""Backward-compatible feature extractor facade.

Historically this package exposed ``FeatureExtractor`` from this module.
The compatibility class keeps that import path working for legacy callers
and integration tests that still patch/spec this type directly.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any


class FeatureExtractor:
    """Legacy-compatible feature extractor interface."""

    def extract_features(
        self,
        order_book_data: list[dict[str, Any]],
        trade_data: list[dict[str, Any]] | None = None,
    ) -> dict[str, float | Decimal]:
        """Extract a compact feature dictionary from raw snapshots."""
        if not order_book_data:
            return {}

        latest_snapshot = order_book_data[-1]
        bid_volume = self._to_float(latest_snapshot.get("bid_volume"))
        ask_volume = self._to_float(latest_snapshot.get("ask_volume"))
        total_volume = bid_volume + ask_volume

        volume_imbalance = (
            (bid_volume - ask_volume) / total_volume if total_volume > 0 else 0.0
        )
        depth_ratio = bid_volume / ask_volume if ask_volume > 0 else 0.0

        features: dict[str, float | Decimal] = {
            "volume_imbalance": volume_imbalance,
            "order_book_depth_ratio": depth_ratio,
            "spread": self._calculate_spread(latest_snapshot),
        }

        if trade_data:
            trade_volumes = [self._to_float(trade.get("volume")) for trade in trade_data]
            if trade_volumes:
                avg_trade_volume = sum(trade_volumes) / len(trade_volumes)
                max_trade_volume = max(trade_volumes)
                hidden_order_probability = (
                    min(max_trade_volume / (avg_trade_volume * 5), 1.0)
                    if avg_trade_volume > 0
                    else 0.0
                )
                features["avg_trade_volume"] = avg_trade_volume
                features["hidden_order_probability"] = hidden_order_probability

        return features

    @staticmethod
    def _to_float(value: Any) -> float:
        if value is None:
            return 0.0
        if isinstance(value, Decimal):
            return float(value)
        return float(value)

    @staticmethod
    def _to_decimal(value: Any) -> Decimal:
        if value is None:
            return Decimal("0")
        if isinstance(value, Decimal):
            return value
        return Decimal(str(value))

    def _calculate_spread(self, snapshot: dict[str, Any]) -> Decimal:
        bid_price = self._to_decimal(snapshot.get("bid_price"))
        ask_price = self._to_decimal(snapshot.get("ask_price"))
        return ask_price - bid_price
