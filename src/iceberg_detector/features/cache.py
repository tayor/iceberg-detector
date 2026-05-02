"""Feature caching mechanism for performance optimization.

This module provides efficient caching of computed features to avoid
redundant calculations and improve real-time processing performance.
"""

import hashlib
import json
import pickle
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from ..data.models import OrderBook, Trade


class FeatureCache:
    """Thread-safe LRU cache for computed features.

    Provides both in-memory and persistent disk-based caching
    of expensive feature calculations.
    """

    def __init__(
        self,
        max_memory_items: int = 10000,
        cache_dir: Path | None = None,
        ttl_seconds: int = 3600,
        auto_cleanup_interval: int = 300,
    ):
        """Initialize feature cache.

        Args:
            max_memory_items: Maximum items in memory cache
            cache_dir: Directory for persistent cache (None disables disk cache)
            ttl_seconds: Time-to-live for cache entries in seconds
            auto_cleanup_interval: Interval for automatic cleanup in seconds
        """
        self.max_memory_items = max_memory_items
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.ttl_seconds = ttl_seconds
        self.auto_cleanup_interval = auto_cleanup_interval

        # Initialize memory cache
        self._memory_cache: OrderedDict[str, dict] = OrderedDict()
        self._cache_lock = threading.RLock()

        # Setup disk cache
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Last cleanup time
        self._last_cleanup = datetime.utcnow()

    def _generate_cache_key(
        self,
        orderbook: OrderBook | None = None,
        trades: list[Trade] | None = None,
        feature_type: str = "",
        params: dict | None = None,
    ) -> str:
        """Generate a unique cache key for the given inputs.

        Args:
            orderbook: Order book snapshot
            trades: List of trades
            feature_type: Type of feature being cached
            params: Additional parameters

        Returns:
            Unique cache key string
        """
        key_components = []

        # Add feature type
        if feature_type:
            key_components.append(f"type:{feature_type}")

        # Add orderbook hash
        if orderbook:
            ob_data = {
                "symbol": orderbook.symbol,
                "timestamp": orderbook.timestamp.isoformat(),
                "sequence": orderbook.sequence_number,
                "bid_levels": len(orderbook.bids.levels),
                "ask_levels": len(orderbook.asks.levels),
            }
            ob_str = json.dumps(ob_data, sort_keys=True)
            key_components.append(f"ob:{hashlib.md5(ob_str.encode()).hexdigest()[:16]}")

        # Add trades hash
        if trades:
            trades_data = []
            for trade in trades[-100:]:  # Use last 100 trades for key
                trades_data.append(
                    {
                        "id": trade.trade_id,
                        "size": str(trade.size),
                        "price": str(trade.price),
                        "timestamp": trade.timestamp.isoformat(),
                    }
                )
            trades_str = json.dumps(trades_data, sort_keys=True)
            key_components.append(
                f"trades:{hashlib.md5(trades_str.encode()).hexdigest()[:16]}"
            )

        # Add parameters hash
        if params:
            params_str = json.dumps(params, sort_keys=True)
            key_components.append(
                f"params:{hashlib.md5(params_str.encode()).hexdigest()[:16]}"
            )

        # Create final key
        cache_key = "|".join(key_components)
        return hashlib.sha256(cache_key.encode()).hexdigest()

    def _is_expired(self, timestamp: datetime) -> bool:
        """Check if cache entry is expired."""
        return (datetime.utcnow() - timestamp).total_seconds() > self.ttl_seconds

    def _cleanup_expired(self) -> None:
        """Remove expired entries from memory cache."""
        current_time = datetime.utcnow()

        # Only cleanup if enough time has passed
        if (
            current_time - self._last_cleanup
        ).total_seconds() < self.auto_cleanup_interval:
            return

        with self._cache_lock:
            expired_keys = []
            for key, entry in self._memory_cache.items():
                if self._is_expired(entry["timestamp"]):
                    expired_keys.append(key)

            for key in expired_keys:
                del self._memory_cache[key]

        self._last_cleanup = current_time

    def get(
        self,
        orderbook: OrderBook | None = None,
        trades: list[Trade] | None = None,
        feature_type: str = "",
        params: dict | None = None,
    ) -> dict[str, float] | None:
        """Get cached features if available.

        Args:
            orderbook: Order book snapshot
            trades: List of trades
            feature_type: Type of feature
            params: Additional parameters

        Returns:
            Cached features or None if not found/expired
        """
        cache_key = self._generate_cache_key(orderbook, trades, feature_type, params)

        # Check memory cache first
        with self._cache_lock:
            if cache_key in self._memory_cache:
                entry = self._memory_cache[cache_key]

                if not self._is_expired(entry["timestamp"]):
                    # Move to end (LRU)
                    self._memory_cache.move_to_end(cache_key)
                    return entry["features"]
                else:
                    # Remove expired entry
                    del self._memory_cache[cache_key]

        # Check disk cache if enabled
        if self.cache_dir:
            cache_file = self.cache_dir / f"{cache_key}.pkl"
            if cache_file.exists():
                try:
                    # SECURITY: Pickle loads from trusted local cache directory only.
                    # Files are created by this application via put() method.
                    # Cache directory should have restricted permissions.
                    with open(cache_file, "rb") as f:
                        entry = pickle.load(f)

                    if not self._is_expired(entry["timestamp"]):
                        # Load into memory cache
                        with self._cache_lock:
                            self._memory_cache[cache_key] = entry
                            self._memory_cache.move_to_end(cache_key)

                            # Maintain size limit
                            if len(self._memory_cache) > self.max_memory_items:
                                self._memory_cache.popitem(last=False)

                        return entry["features"]
                    else:
                        # Remove expired file
                        cache_file.unlink()

                except (pickle.PickleError, OSError):
                    # Handle corrupted cache files
                    try:
                        cache_file.unlink()
                    except OSError:
                        pass

        return None

    def put(
        self,
        features: dict[str, float],
        orderbook: OrderBook | None = None,
        trades: list[Trade] | None = None,
        feature_type: str = "",
        params: dict | None = None,
    ) -> None:
        """Cache computed features.

        Args:
            features: Computed features to cache
            orderbook: Order book snapshot used
            trades: List of trades used
            feature_type: Type of feature
            params: Additional parameters
        """
        cache_key = self._generate_cache_key(orderbook, trades, feature_type, params)
        current_time = datetime.utcnow()

        entry = {
            "features": features.copy(),
            "timestamp": current_time,
            "feature_type": feature_type,
        }

        # Store in memory cache
        with self._cache_lock:
            self._memory_cache[cache_key] = entry
            self._memory_cache.move_to_end(cache_key)

            # Maintain size limit
            if len(self._memory_cache) > self.max_memory_items:
                self._memory_cache.popitem(last=False)

        # Store in disk cache if enabled
        if self.cache_dir:
            cache_file = self.cache_dir / f"{cache_key}.pkl"
            try:
                with open(cache_file, "wb") as f:
                    pickle.dump(entry, f)
            except (pickle.PickleError, OSError):
                # Silently ignore disk cache errors
                pass

        # Periodic cleanup
        self._cleanup_expired()

    def invalidate(self, pattern: str = "") -> int:
        """Invalidate cache entries matching pattern.

        Args:
            pattern: Pattern to match in feature_type

        Returns:
            Number of invalidated entries
        """
        invalidated_count = 0

        # Invalidate memory cache
        with self._cache_lock:
            if not pattern:
                # Clear all
                invalidated_count = len(self._memory_cache)
                self._memory_cache.clear()
            else:
                # Clear matching pattern
                keys_to_remove = []
                for key, entry in self._memory_cache.items():
                    if pattern in entry.get("feature_type", ""):
                        keys_to_remove.append(key)

                for key in keys_to_remove:
                    del self._memory_cache[key]
                    invalidated_count += 1

        # Invalidate disk cache if enabled
        if self.cache_dir and self.cache_dir.exists():
            try:
                for cache_file in self.cache_dir.glob("*.pkl"):
                    if not pattern:
                        # Remove all files
                        cache_file.unlink()
                        invalidated_count += 1
                    else:
                        # Check file content for pattern match
                        try:
                            with open(cache_file, "rb") as f:
                                entry = pickle.load(f)
                            if pattern in entry.get("feature_type", ""):
                                cache_file.unlink()
                                invalidated_count += 1
                        except (pickle.PickleError, OSError):
                            # Remove corrupted files
                            cache_file.unlink()

            except OSError:
                pass

        return invalidated_count

    def get_cache_stats(self) -> dict[str, int | float]:
        """Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        with self._cache_lock:
            memory_size = len(self._memory_cache)

        disk_size = 0
        disk_size_bytes = 0

        if self.cache_dir and self.cache_dir.exists():
            try:
                cache_files = list(self.cache_dir.glob("*.pkl"))
                disk_size = len(cache_files)
                disk_size_bytes = sum(f.stat().st_size for f in cache_files)
            except OSError:
                pass

        return {
            "memory_entries": memory_size,
            "disk_entries": disk_size,
            "disk_size_bytes": disk_size_bytes,
            "max_memory_items": self.max_memory_items,
            "ttl_seconds": self.ttl_seconds,
        }

    def cleanup_all(self) -> dict[str, int]:
        """Force cleanup of expired entries.

        Returns:
            Dictionary with cleanup statistics
        """
        memory_cleaned = 0
        disk_cleaned = 0

        # Clean memory cache
        with self._cache_lock:
            expired_keys = []
            for key, entry in self._memory_cache.items():
                if self._is_expired(entry["timestamp"]):
                    expired_keys.append(key)

            for key in expired_keys:
                del self._memory_cache[key]
                memory_cleaned += 1

        # Clean disk cache
        if self.cache_dir and self.cache_dir.exists():
            try:
                for cache_file in self.cache_dir.glob("*.pkl"):
                    try:
                        with open(cache_file, "rb") as f:
                            entry = pickle.load(f)
                        if self._is_expired(entry["timestamp"]):
                            cache_file.unlink()
                            disk_cleaned += 1
                    except (pickle.PickleError, OSError):
                        # Remove corrupted files
                        cache_file.unlink()
                        disk_cleaned += 1
            except OSError:
                pass

        self._last_cleanup = datetime.utcnow()

        return {"memory_cleaned": memory_cleaned, "disk_cleaned": disk_cleaned}


class CachedFeatureCalculator:
    """Wrapper that adds caching to feature calculators.

    Automatically handles cache lookups and storage for feature calculations.
    """

    def __init__(self, cache: FeatureCache):
        """Initialize cached calculator.

        Args:
            cache: Feature cache instance to use
        """
        self.cache = cache

    def get_cached_features(
        self,
        calculator_func,
        feature_type: str,
        orderbook: OrderBook | None = None,
        trades: list[Trade] | None = None,
        **kwargs,
    ) -> dict[str, float]:
        """Get features with automatic caching.

        Args:
            calculator_func: Function that calculates features
            feature_type: Type identifier for the features
            orderbook: Order book snapshot
            trades: List of trades
            **kwargs: Additional arguments for calculator function

        Returns:
            Dictionary with calculated features
        """
        # Try to get from cache first
        cached_features = self.cache.get(
            orderbook=orderbook, trades=trades, feature_type=feature_type, params=kwargs
        )

        if cached_features is not None:
            return cached_features

        # Calculate features
        if orderbook and trades:
            features = calculator_func(orderbook, trades, **kwargs)
        elif orderbook:
            features = calculator_func(orderbook, **kwargs)
        elif trades:
            features = calculator_func(trades, **kwargs)
        else:
            features = calculator_func(**kwargs)

        # Cache the results
        self.cache.put(
            features=features,
            orderbook=orderbook,
            trades=trades,
            feature_type=feature_type,
            params=kwargs,
        )

        return features
