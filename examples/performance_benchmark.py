#!/usr/bin/env python3
"""Performance benchmark script for iceberg detector optimization utilities.

This script demonstrates the performance improvements achieved by using
the optimization utilities including Numba JIT compilation, parallel processing,
and memory-efficient data structures.

Usage:
    python examples/performance_benchmark.py
"""

import sys
import time
from pathlib import Path

import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from iceberg_detector.utils import (
    benchmark,
    fast_order_flow_imbalance,
    fast_rolling_mean,
    fast_rolling_std,
    fast_vwap,
    get_numba_info,
    parallel_array_operation,
    print_numba_info,
    timer,
    CircularBuffer,
    MemoryMonitor,
    ParallelConfig,
    WorkerPool,
)


def generate_test_data(n_samples: int = 100000) -> dict:
    """Generate test data for benchmarking.
    
    Args:
        n_samples: Number of samples to generate
    
    Returns:
        Dictionary with test data arrays
    """
    np.random.seed(42)  # For reproducible results
    
    return {
        'prices': np.random.uniform(100, 200, n_samples),
        'volumes': np.random.uniform(1, 1000, n_samples),
        'bid_prices': np.random.uniform(99, 199, n_samples),
        'ask_prices': np.random.uniform(101, 201, n_samples),
        'bid_volumes': np.random.uniform(1, 500, n_samples),
        'ask_volumes': np.random.uniform(1, 500, n_samples),
    }


def naive_rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Naive implementation of rolling mean for comparison."""
    result = np.empty(len(values))
    for i in range(len(values)):
        start = max(0, i - window + 1)
        end = i + 1
        result[i] = np.mean(values[start:end])
    return result


def naive_order_flow_imbalance(
    bid_volumes: np.ndarray,
    ask_volumes: np.ndarray
) -> np.ndarray:
    """Naive implementation of order flow imbalance for comparison."""
    result = np.empty(len(bid_volumes))
    for i in range(len(bid_volumes)):
        bid_vol = bid_volumes[i]
        ask_vol = ask_volumes[i]
        total_vol = bid_vol + ask_vol
        if total_vol > 0:
            result[i] = (bid_vol - ask_vol) / total_vol
        else:
            result[i] = 0.0
    return result


def benchmark_numba_optimization():
    """Benchmark Numba JIT optimization performance."""
    print("\n" + "="*60)
    print("NUMBA JIT OPTIMIZATION BENCHMARK")
    print("="*60)
    
    # Print Numba info
    print_numba_info()
    
    # Generate test data
    print(f"\nGenerating test data...")
    data = generate_test_data(50000)
    
    # Benchmark rolling mean
    print(f"\nBenchmarking Rolling Mean (window=50):")
    print("-" * 40)
    
    window = 50
    
    # Naive implementation
    with timer("Naive Rolling Mean", verbose=True):
        naive_result = naive_rolling_mean(data['prices'], window)
    
    # Optimized implementation
    with timer("Numba JIT Rolling Mean", verbose=True):
        fast_result = fast_rolling_mean(data['prices'], window)
    
    # Verify results are similar
    max_diff = np.max(np.abs(naive_result - fast_result))
    print(f"Maximum difference between implementations: {max_diff:.10f}")
    
    # Benchmark order flow imbalance
    print(f"\nBenchmarking Order Flow Imbalance:")
    print("-" * 40)
    
    # Naive implementation
    with timer("Naive Order Flow Imbalance", verbose=True):
        naive_imb = naive_order_flow_imbalance(
            data['bid_volumes'], 
            data['ask_volumes']
        )
    
    # Optimized implementation
    with timer("Numba JIT Order Flow Imbalance", verbose=True):
        fast_imb, _, _ = fast_order_flow_imbalance(
            data['bid_volumes'],
            data['ask_volumes'], 
            data['bid_prices'],
            data['ask_prices']
        )
    
    # VWAP benchmark
    print(f"\nBenchmarking VWAP (window=100):")
    print("-" * 40)
    
    def naive_vwap(prices, volumes, window):
        result = np.empty(len(prices))
        for i in range(len(prices)):
            start = max(0, i - window + 1)
            end = i + 1
            window_prices = prices[start:end]
            window_volumes = volumes[start:end]
            total_value = np.sum(window_prices * window_volumes)
            total_volume = np.sum(window_volumes)
            result[i] = total_value / total_volume if total_volume > 0 else 0.0
        return result
    
    vwap_window = 100
    
    with timer("Naive VWAP", verbose=True):
        naive_vwap_result = naive_vwap(
            data['prices'], 
            data['volumes'], 
            vwap_window
        )
    
    with timer("Numba JIT VWAP", verbose=True):
        fast_vwap_result = fast_vwap(
            data['prices'], 
            data['volumes'], 
            vwap_window
        )


def benchmark_parallel_processing():
    """Benchmark parallel processing performance."""
    print("\n" + "="*60)
    print("PARALLEL PROCESSING BENCHMARK")
    print("="*60)
    
    # Generate test data
    print(f"Generating test data...")
    n_arrays = 100
    array_size = 10000
    test_arrays = [
        np.random.randn(array_size) for _ in range(n_arrays)
    ]
    
    def expensive_operation(arr):
        """Simulate expensive computation."""
        result = np.copy(arr)
        for _ in range(10):
            result = np.sqrt(np.abs(result)) + 0.1
        return np.sum(result)
    
    print(f"\nProcessing {n_arrays} arrays of size {array_size}")
    print("-" * 40)
    
    # Sequential processing
    with timer("Sequential Processing", verbose=True):
        sequential_results = [expensive_operation(arr) for arr in test_arrays]
    
    # Parallel processing with different worker counts
    for n_workers in [2, 4, 8]:
        try:
            with timer(f"Parallel Processing ({n_workers} workers)", verbose=True):
                parallel_results = parallel_array_operation(
                    test_arrays,
                    expensive_operation,
                    n_workers=n_workers
                )
            
            # Verify results are the same
            max_diff = max(abs(a - b) for a, b in zip(sequential_results, parallel_results))
            print(f"  Max difference: {max_diff:.10f}")
            
        except Exception as e:
            print(f"  Error with {n_workers} workers: {e}")


def benchmark_memory_structures():
    """Benchmark memory-efficient data structures."""
    print("\n" + "="*60)
    print("MEMORY STRUCTURES BENCHMARK")
    print("="*60)
    
    # Monitor memory usage
    memory_monitor = MemoryMonitor()
    initial_memory = memory_monitor.get_memory_info()
    
    print(f"Initial memory usage: {initial_memory['process_rss_mb']:.2f} MB")
    
    # Benchmark circular buffer vs regular list
    n_items = 100000
    buffer_size = 1000
    
    print(f"\nComparing storage for {n_items} items (buffer size: {buffer_size}):")
    print("-" * 60)
    
    # Regular list (keeps all items)
    with timer("Regular List Storage", verbose=True):
        regular_list = []
        for i in range(n_items):
            regular_list.append(float(i))
    
    list_memory = memory_monitor.get_memory_info()
    list_memory_usage = list_memory['process_rss_mb'] - initial_memory['process_rss_mb']
    
    # Circular buffer (fixed size)
    with timer("Circular Buffer Storage", verbose=True):
        circular_buffer = CircularBuffer(buffer_size, dtype=float)
        for i in range(n_items):
            circular_buffer.append(float(i))
    
    buffer_memory = memory_monitor.get_memory_info()
    buffer_memory_usage = buffer_memory['process_rss_mb'] - list_memory['process_rss_mb']
    
    print(f"Regular list memory usage: {list_memory_usage:.2f} MB")
    print(f"Circular buffer memory usage: {buffer_memory_usage:.2f} MB")
    print(f"Memory savings: {list_memory_usage - buffer_memory_usage:.2f} MB")
    
    # Test access speed
    print(f"\nAccess Speed Comparison:")
    print("-" * 30)
    
    # List access (recent items)
    recent_items = 100
    with timer("List Recent Access", verbose=True):
        for _ in range(1000):
            recent_data = regular_list[-recent_items:]
            _ = np.array(recent_data)
    
    # Circular buffer access
    with timer("Circular Buffer Recent Access", verbose=True):
        for _ in range(1000):
            recent_data = circular_buffer.get_recent(recent_items)


def benchmark_feature_calculation():
    """Benchmark feature calculation performance."""
    print("\n" + "="*60)
    print("FEATURE CALCULATION BENCHMARK")
    print("="*60)
    
    # Generate test data
    data = generate_test_data(20000)
    
    # Define feature calculation functions
    def calculate_price_momentum(prices):
        return np.diff(prices)
    
    def calculate_volatility(prices):
        returns = np.diff(np.log(prices))
        return np.std(returns) * np.sqrt(252)  # Annualized volatility
    
    def calculate_volume_ratio(volumes):
        return volumes / np.mean(volumes)
    
    feature_functions = [
        calculate_price_momentum,
        calculate_volatility,
        calculate_volume_ratio,
    ]
    
    feature_names = [
        "price_momentum",
        "volatility", 
        "volume_ratio"
    ]
    
    print(f"Calculating {len(feature_functions)} features sequentially vs parallel:")
    print("-" * 60)
    
    # Sequential calculation
    with timer("Sequential Feature Calculation", verbose=True):
        sequential_features = {}
        for i, func in enumerate(feature_functions):
            sequential_features[feature_names[i]] = func(data['prices'])
    
    # Parallel calculation
    config = ParallelConfig(n_workers=4, use_processes=False)  # Use threads for smaller tasks
    
    with timer("Parallel Feature Calculation", verbose=True):
        with WorkerPool(config) as pool:
            # Submit all feature calculation tasks
            task_ids = []
            for i, func in enumerate(feature_functions):
                task_id = pool.submit(func, data['prices'], task_id=feature_names[i])
                task_ids.append(task_id)
            
            # Collect results
            parallel_features = {}
            for task_id in task_ids:
                result = pool.get_result(task_id)
                if result.error:
                    raise result.error
                parallel_features[result.task_id] = result.result


def benchmark_comprehensive():
    """Run comprehensive benchmarks with detailed profiling."""
    print("\n" + "="*80)
    print("COMPREHENSIVE PERFORMANCE BENCHMARK")
    print("="*80)
    
    # System information
    print(f"System Information:")
    print("-" * 30)
    import multiprocessing
    import platform
    
    print(f"Platform: {platform.system()} {platform.release()}")
    print(f"Python: {platform.python_version()}")
    print(f"CPU cores: {multiprocessing.cpu_count()}")
    
    numba_info = get_numba_info()
    if numba_info['available']:
        print(f"Numba: {numba_info['version']}")
        print(f"Numba threads: {numba_info['cpu_count']}")
    else:
        print("Numba: Not available")
    
    # Run all benchmarks
    try:
        benchmark_numba_optimization()
    except Exception as e:
        print(f"Numba benchmark failed: {e}")
    
    try:
        benchmark_parallel_processing()
    except Exception as e:
        print(f"Parallel processing benchmark failed: {e}")
    
    try:
        benchmark_memory_structures()
    except Exception as e:
        print(f"Memory structures benchmark failed: {e}")
    
    try:
        benchmark_feature_calculation()
    except Exception as e:
        print(f"Feature calculation benchmark failed: {e}")
    
    print("\n" + "="*80)
    print("BENCHMARK COMPLETE")
    print("="*80)


if __name__ == "__main__":
    benchmark_comprehensive()