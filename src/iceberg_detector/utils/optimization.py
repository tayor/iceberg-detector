"""Numba JIT compilation utilities for performance optimization.

This module provides decorators and utilities for applying Numba JIT compilation
to computationally intensive functions in the iceberg detection system,
particularly for array operations and mathematical calculations.
"""

import functools
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union

import numpy as np

HAS_NUMBA = False
prange = range

_NUMBA_STATE = {
    "loaded": False,
    "available": False,
    "numba": None,
    "jit": None,
    "njit": None,
    "prange": None,
}


def _load_numba() -> Dict[str, Any]:
    """Load numba lazily to avoid import-time side effects."""
    global HAS_NUMBA, prange

    if _NUMBA_STATE["loaded"]:
        return _NUMBA_STATE

    _NUMBA_STATE["loaded"] = True
    try:
        import numba as _numba
        from numba import jit as _jit, njit as _njit, prange as _prange
        _NUMBA_STATE.update(
            {
                "available": True,
                "numba": _numba,
                "jit": _jit,
                "njit": _njit,
                "prange": _prange,
            }
        )
        HAS_NUMBA = True
        prange = _prange
    except Exception:
        HAS_NUMBA = False
    return _NUMBA_STATE


def _noop_decorator(func: Callable) -> Callable:
    return func


F = TypeVar('F', bound=Callable[..., Any])


class OptimizationError(Exception):
    """Base exception for optimization errors."""
    pass


def requires_numba(func: Callable) -> Callable:
    """Decorator to check if Numba is available before calling function.
    
    Args:
        func: Function to check
    
    Returns:
        Wrapped function that raises error if Numba not available
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not _load_numba()["available"]:
            raise OptimizationError(
                f"Numba is required for {func.__name__} but is not installed. "
                "Install with: pip install numba"
            )
        return func(*args, **kwargs)
    return wrapper


def jit_fallback(
    fallback_func: Optional[Callable] = None,
    warn_fallback: bool = True,
    **jit_kwargs
) -> Callable[[F], F]:
    """Decorator that applies JIT compilation with fallback support.
    
    If Numba is not available or JIT compilation fails, falls back to
    the original function or a specified fallback function.
    
    Args:
        fallback_func: Optional fallback function to use instead of original
        warn_fallback: Whether to warn when falling back
        **jit_kwargs: Arguments to pass to Numba jit decorator
    
    Returns:
        Decorated function
    """
    def decorator(func: F) -> F:
        compiled = {"fn": None, "attempted": False}

        def _resolve() -> Callable:
            state = _load_numba()
            if not state["available"]:
                if warn_fallback:
                    warnings.warn(
                        f"Numba not available, using fallback for {func.__name__}",
                        UserWarning
                    )
                return fallback_func or func

            try:
                return state["jit"](**jit_kwargs)(func)
            except Exception as e:
                if warn_fallback:
                    warnings.warn(
                        f"Failed to apply JIT to {func.__name__}, using fallback: {e}",
                        UserWarning
                    )
                return fallback_func or func

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not compiled["attempted"]:
                compiled["fn"] = _resolve()
                compiled["attempted"] = True
            try:
                return compiled["fn"](*args, **kwargs)
            except Exception as e:
                if warn_fallback:
                    warnings.warn(
                        f"JIT execution failed for {func.__name__}, "
                        f"using fallback: {e}",
                        UserWarning
                    )
                return (fallback_func or func)(*args, **kwargs)

        return wrapper  # type: ignore
    
    return decorator


def njit_if_available(**jit_kwargs) -> Callable[[F], F]:
    """Decorator that applies njit if Numba is available, otherwise returns original.
    
    Args:
        **jit_kwargs: Arguments to pass to Numba njit decorator
    
    Returns:
        Decorated function
    """
    def decorator(func: F) -> F:
        compiled = {"fn": None, "attempted": False}

        def _resolve() -> Callable:
            state = _load_numba()
            if not state["available"]:
                return func
            try:
                return state["njit"](**jit_kwargs)(func)
            except Exception as e:
                warnings.warn(
                    f"Failed to apply njit to {func.__name__}, using fallback: {e}",
                    UserWarning
                )
                return func

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if not compiled["attempted"]:
                compiled["fn"] = _resolve()
                compiled["attempted"] = True
            return compiled["fn"](*args, **kwargs)

        return wrapper  # type: ignore
    
    return decorator


# Optimized mathematical operations for order flow calculations
@njit_if_available(cache=True, fastmath=True)
def fast_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Fast rolling mean calculation using Numba.
    
    Args:
        values: Input array
        window: Rolling window size
    
    Returns:
        Array of rolling means
    """
    n = len(values)
    result = np.empty(n)
    
    for i in range(n):
        start = max(0, i - window + 1)
        end = i + 1
        result[i] = np.mean(values[start:end])
    
    return result


@njit_if_available(cache=True, fastmath=True)
def fast_rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    """Fast rolling standard deviation calculation using Numba.
    
    Args:
        values: Input array
        window: Rolling window size
    
    Returns:
        Array of rolling standard deviations
    """
    n = len(values)
    result = np.empty(n)
    
    for i in range(n):
        start = max(0, i - window + 1)
        end = i + 1
        window_values = values[start:end]
        result[i] = np.std(window_values)
    
    return result


@njit_if_available(cache=True, fastmath=True)
def fast_ema(values: np.ndarray, alpha: float) -> np.ndarray:
    """Fast exponential moving average calculation using Numba.
    
    Args:
        values: Input array
        alpha: Smoothing factor (0 < alpha <= 1)
    
    Returns:
        Array of exponential moving averages
    """
    n = len(values)
    result = np.empty(n)
    result[0] = values[0]
    
    for i in range(1, n):
        result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]
    
    return result


@njit_if_available(cache=True, fastmath=True)
def fast_vwap(prices: np.ndarray, volumes: np.ndarray, window: int) -> np.ndarray:
    """Fast Volume Weighted Average Price calculation using Numba.
    
    Args:
        prices: Price array
        volumes: Volume array
        window: Rolling window size
    
    Returns:
        Array of VWAP values
    """
    n = len(prices)
    result = np.empty(n)
    
    for i in range(n):
        start = max(0, i - window + 1)
        end = i + 1
        window_prices = prices[start:end]
        window_volumes = volumes[start:end]
        
        total_value = np.sum(window_prices * window_volumes)
        total_volume = np.sum(window_volumes)
        
        result[i] = total_value / total_volume if total_volume > 0 else 0.0
    
    return result


@njit_if_available(cache=True, fastmath=True)
def fast_order_flow_imbalance(
    bid_volumes: np.ndarray,
    ask_volumes: np.ndarray,
    bid_prices: np.ndarray,
    ask_prices: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast order flow imbalance calculation using Numba.
    
    Calculates multiple imbalance metrics:
    1. Volume imbalance: (bid_vol - ask_vol) / (bid_vol + ask_vol)
    2. Price-weighted imbalance
    3. Depth imbalance
    
    Args:
        bid_volumes: Array of bid volumes
        ask_volumes: Array of ask volumes
        bid_prices: Array of bid prices
        ask_prices: Array of ask prices
    
    Returns:
        Tuple of (volume_imbalance, price_weighted_imbalance, depth_imbalance)
    """
    n = len(bid_volumes)
    volume_imbalance = np.empty(n)
    price_weighted_imbalance = np.empty(n)
    depth_imbalance = np.empty(n)
    
    for i in range(n):
        bid_vol = bid_volumes[i]
        ask_vol = ask_volumes[i]
        bid_price = bid_prices[i]
        ask_price = ask_prices[i]
        
        # Volume imbalance
        total_vol = bid_vol + ask_vol
        if total_vol > 0:
            volume_imbalance[i] = (bid_vol - ask_vol) / total_vol
        else:
            volume_imbalance[i] = 0.0
        
        # Price-weighted imbalance
        bid_value = bid_vol * bid_price
        ask_value = ask_vol * ask_price
        total_value = bid_value + ask_value
        if total_value > 0:
            price_weighted_imbalance[i] = (bid_value - ask_value) / total_value
        else:
            price_weighted_imbalance[i] = 0.0
        
        # Depth imbalance (price distance weighted)
        if ask_price > 0 and bid_price > 0:
            spread = ask_price - bid_price
            if spread > 0:
                mid_price = (ask_price + bid_price) / 2
                bid_distance = abs(bid_price - mid_price)
                ask_distance = abs(ask_price - mid_price)
                weighted_bid = bid_vol / (1 + bid_distance)
                weighted_ask = ask_vol / (1 + ask_distance)
                total_weighted = weighted_bid + weighted_ask
                if total_weighted > 0:
                    depth_imbalance[i] = (weighted_bid - weighted_ask) / total_weighted
                else:
                    depth_imbalance[i] = 0.0
            else:
                depth_imbalance[i] = 0.0
        else:
            depth_imbalance[i] = 0.0
    
    return volume_imbalance, price_weighted_imbalance, depth_imbalance


@njit_if_available(cache=True, fastmath=True)
def fast_trade_flow_imbalance(
    trade_prices: np.ndarray,
    trade_volumes: np.ndarray,
    trade_sides: np.ndarray,  # 1 for buy, -1 for sell, 0 for unknown
    window: int
) -> np.ndarray:
    """Fast trade flow imbalance calculation using Numba.
    
    Args:
        trade_prices: Array of trade prices
        trade_volumes: Array of trade volumes
        trade_sides: Array of trade sides (1 for buy, -1 for sell)
        window: Rolling window size
    
    Returns:
        Array of trade flow imbalance values
    """
    n = len(trade_prices)
    result = np.empty(n)
    
    for i in range(n):
        start = max(0, i - window + 1)
        end = i + 1
        
        buy_volume = 0.0
        sell_volume = 0.0
        
        for j in range(start, end):
            volume = trade_volumes[j]
            side = trade_sides[j]
            
            if side > 0:  # Buy
                buy_volume += volume
            elif side < 0:  # Sell
                sell_volume += volume
        
        total_volume = buy_volume + sell_volume
        if total_volume > 0:
            result[i] = (buy_volume - sell_volume) / total_volume
        else:
            result[i] = 0.0
    
    return result


@njit_if_available(cache=True, fastmath=True)
def fast_price_persistence(
    prices: np.ndarray,
    volumes: np.ndarray,
    window: int
) -> np.ndarray:
    """Fast price persistence calculation using Numba.
    
    Measures how long prices persist at certain levels,
    weighted by volume.
    
    Args:
        prices: Array of prices
        volumes: Array of volumes
        window: Rolling window size
    
    Returns:
        Array of price persistence values
    """
    n = len(prices)
    result = np.empty(n)
    
    for i in range(n):
        start = max(0, i - window + 1)
        end = i + 1
        
        if end - start < 2:
            result[i] = 0.0
            continue
        
        window_prices = prices[start:end]
        window_volumes = volumes[start:end]
        
        # Calculate price changes
        price_changes = np.diff(window_prices)
        persistence = 0.0
        total_weight = 0.0
        
        for j in range(len(price_changes)):
            if j + 1 < len(window_volumes):
                weight = window_volumes[j + 1]
                if price_changes[j] == 0:
                    persistence += weight
                total_weight += weight
        
        if total_weight > 0:
            result[i] = persistence / total_weight
        else:
            result[i] = 0.0
    
    return result


@njit_if_available(cache=True, fastmath=True, parallel=True)
def fast_feature_matrix_calculation(
    prices: np.ndarray,
    volumes: np.ndarray,
    bid_volumes: np.ndarray,
    ask_volumes: np.ndarray,
    bid_prices: np.ndarray,
    ask_prices: np.ndarray,
    window_sizes: np.ndarray
) -> np.ndarray:
    """Fast calculation of multiple features for machine learning.
    
    Calculates multiple features in parallel using Numba's parallel processing.
    
    Args:
        prices: Price array
        volumes: Volume array
        bid_volumes: Bid volume array
        ask_volumes: Ask volume array
        bid_prices: Bid price array
        ask_prices: Ask price array
        window_sizes: Array of window sizes to use
    
    Returns:
        Feature matrix with shape (n_samples, n_features)
    """
    n_samples = len(prices)
    n_windows = len(window_sizes)
    # Features per window: rolling_mean, rolling_std, vwap, volume_imbalance
    n_features = n_windows * 4
    
    features = np.empty((n_samples, n_features))
    
    # Calculate features for each window size
    for w_idx in prange(n_windows):
        window = window_sizes[w_idx]
        base_idx = w_idx * 4
        
        # Rolling mean
        features[:, base_idx] = fast_rolling_mean(prices, window)
        
        # Rolling std
        features[:, base_idx + 1] = fast_rolling_std(prices, window)
        
        # VWAP
        features[:, base_idx + 2] = fast_vwap(prices, volumes, window)
        
        # Volume imbalance
        vol_imb, _, _ = fast_order_flow_imbalance(
            bid_volumes, ask_volumes, bid_prices, ask_prices
        )
        features[:, base_idx + 3] = fast_rolling_mean(vol_imb, window)
    
    return features


@njit_if_available(cache=True, fastmath=True)
def fast_zscore_normalization(values: np.ndarray, window: int) -> np.ndarray:
    """Fast rolling z-score normalization using Numba.
    
    Args:
        values: Input array
        window: Rolling window size for mean and std calculation
    
    Returns:
        Array of z-score normalized values
    """
    n = len(values)
    result = np.empty(n)
    
    for i in range(n):
        start = max(0, i - window + 1)
        end = i + 1
        window_values = values[start:end]
        
        mean_val = np.mean(window_values)
        std_val = np.std(window_values)
        
        if std_val > 0:
            result[i] = (values[i] - mean_val) / std_val
        else:
            result[i] = 0.0
    
    return result


@njit_if_available(cache=True, fastmath=True)
def fast_percentile_rank(values: np.ndarray, window: int) -> np.ndarray:
    """Fast rolling percentile rank calculation using Numba.
    
    Args:
        values: Input array
        window: Rolling window size
    
    Returns:
        Array of percentile ranks (0-1)
    """
    n = len(values)
    result = np.empty(n)
    
    for i in range(n):
        start = max(0, i - window + 1)
        end = i + 1
        window_values = values[start:end]
        current_value = values[i]
        
        # Count values less than current value
        count_less = 0
        window_size = len(window_values)
        
        for j in range(window_size):
            if window_values[j] < current_value:
                count_less += 1
        
        result[i] = count_less / window_size if window_size > 0 else 0.0
    
    return result


def create_optimized_function(
    func: Callable,
    signature: Optional[str] = None,
    **jit_kwargs
) -> Callable:
    """Create an optimized version of a function using Numba JIT.
    
    Args:
        func: Function to optimize
        signature: Optional Numba signature string
        **jit_kwargs: Additional arguments for Numba JIT
    
    Returns:
        Optimized function
    
    Raises:
        OptimizationError: If optimization fails
    """
    state = _load_numba()
    if not state["available"]:
        warnings.warn(
            f"Numba not available, returning original function {func.__name__}",
            UserWarning
        )
        return func
    
    try:
        jit_options = {'cache': True, 'fastmath': True}
        jit_options.update(jit_kwargs)
        
        if signature:
            jit_options['signature'] = signature
        
        return state["jit"](**jit_options)(func)
    
    except Exception as e:
        raise OptimizationError(f"Failed to optimize {func.__name__}: {e}")


def get_numba_info() -> Dict[str, Any]:
    """Get information about Numba installation and capabilities.
    
    Returns:
        Dictionary with Numba information
    """
    state = _load_numba()
    info = {
        'available': state["available"],
        'version': None,
        'threading_layer': None,
        'cpu_count': None,
        'cuda_available': False,
    }
    
    if state["available"]:
        numba_mod = state["numba"]
        info['version'] = numba_mod.__version__
        info['cpu_count'] = numba_mod.config.NUMBA_NUM_THREADS
        
        try:
            info['threading_layer'] = numba_mod.threading_layer()
        except (AttributeError, RuntimeError):
            info['threading_layer'] = 'unknown'
        
        try:
            from numba import cuda
            info['cuda_available'] = cuda.is_available()
        except (ImportError, AttributeError, RuntimeError):
            info['cuda_available'] = False
    
    return info


def print_numba_info() -> None:
    """Print information about Numba installation and capabilities."""
    info = get_numba_info()
    
    print("Numba JIT Compilation Information:")
    print("=" * 40)
    print(f"Available: {info['available']}")
    
    if info['available']:
        print(f"Version: {info['version']}")
        print(f"Threading layer: {info['threading_layer']}")
        print(f"CPU threads: {info['cpu_count']}")
        print(f"CUDA available: {info['cuda_available']}")
    else:
        print("Numba is not installed. Install with: pip install numba")


# Convenience functions for common optimizations
def optimize_array_function(func: Callable, **jit_kwargs) -> Callable:
    """Optimize a function that works with NumPy arrays.
    
    Args:
        func: Function to optimize
        **jit_kwargs: Additional JIT options
    
    Returns:
        Optimized function
    """
    default_options = {
        'cache': True,
        'fastmath': True,
        'nopython': True,
    }
    default_options.update(jit_kwargs)
    
    return jit_fallback(**default_options)(func)


def optimize_parallel_function(func: Callable, **jit_kwargs) -> Callable:
    """Optimize a function for parallel execution.
    
    Args:
        func: Function to optimize
        **jit_kwargs: Additional JIT options
    
    Returns:
        Optimized function
    """
    default_options = {
        'cache': True,
        'fastmath': True,
        'nopython': True,
        'parallel': True,
    }
    default_options.update(jit_kwargs)
    
    return jit_fallback(**default_options)(func)
