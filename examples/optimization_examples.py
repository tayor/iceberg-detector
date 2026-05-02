#!/usr/bin/env python3
"""Examples demonstrating how to use optimization utilities in iceberg detection.

This script shows practical examples of applying performance optimizations
to real iceberg detection tasks including feature engineering, data processing,
and model inference.

Usage:
    python examples/optimization_examples.py
"""

import sys
import time
from pathlib import Path

import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from iceberg_detector.utils import (
    # Profiling
    benchmark,
    profile_calls,
    profile_memory,
    profile_time,
    timer,
    
    # Optimization
    fast_order_flow_imbalance,
    fast_rolling_mean,
    fast_vwap,
    jit_fallback,
    njit_if_available,
    
    # Memory
    CircularBuffer,
    MemoryMonitor,
    RollingWindow,
    memory_limit_context,
    pooled_array,
    
    # Parallel
    ParallelConfig,
    ParallelFeatureEngineer,
    WorkerPool,
    parallel_context,
    parallel_map,
)


def example_profiling_decorators():
    """Example: Using profiling decorators to identify bottlenecks."""
    print("\n" + "="*60)
    print("EXAMPLE: PROFILING DECORATORS")
    print("="*60)
    
    @profile_time(name="Feature Calculation")
    @profile_memory(name="Feature Calculation")
    @profile_calls()
    def calculate_expensive_feature(prices, volumes, window=100):
        """Calculate an expensive feature with profiling."""
        # Simulate expensive computation
        result = np.zeros(len(prices))
        
        for i in range(len(prices)):
            start = max(0, i - window + 1)
            end = i + 1
            
            # Multiple expensive operations
            window_prices = prices[start:end]
            window_volumes = volumes[start:end]
            
            # VWAP calculation
            total_value = np.sum(window_prices * window_volumes)
            total_volume = np.sum(window_volumes)
            vwap = total_value / total_volume if total_volume > 0 else 0
            
            # Volatility calculation
            if len(window_prices) > 1:
                returns = np.diff(np.log(window_prices))
                volatility = np.std(returns)
            else:
                volatility = 0
            
            result[i] = vwap * volatility
        
        return result
    
    # Generate test data
    np.random.seed(42)
    n_samples = 10000
    prices = np.random.uniform(100, 200, n_samples)
    volumes = np.random.uniform(1, 1000, n_samples)
    
    print("Calculating feature with profiling decorators...")
    feature_result = calculate_expensive_feature(prices, volumes)
    
    # Print profiling statistics
    from iceberg_detector.utils import print_global_stats
    print_global_stats()


def example_numba_optimization():
    """Example: Using Numba JIT compilation for numerical computations."""
    print("\n" + "="*60)
    print("EXAMPLE: NUMBA JIT OPTIMIZATION")
    print("="*60)
    
    # Create custom optimized function
    @njit_if_available(cache=True, fastmath=True)
    def optimized_iceberg_score(
        order_sizes, 
        order_intervals, 
        price_impact,
        volume_threshold=1000.0
    ):
        """Calculate iceberg detection score with Numba optimization."""
        n = len(order_sizes)
        scores = np.zeros(n)
        
        for i in range(n):
            # Size consistency check
            size_variance = 0.0
            if i >= 10:  # Need at least 10 observations
                recent_sizes = order_sizes[i-10:i+1]
                size_variance = np.var(recent_sizes)
            
            # Timing regularity check
            timing_regularity = 0.0
            if i >= 5:
                recent_intervals = order_intervals[i-5:i+1]
                mean_interval = np.mean(recent_intervals)
                timing_regularity = np.sum(np.abs(recent_intervals - mean_interval))
            
            # Volume threshold check
            volume_score = min(order_sizes[i] / volume_threshold, 1.0)
            
            # Price impact check (lower impact suggests hidden liquidity)
            impact_score = max(0, 1.0 - price_impact[i])
            
            # Combine scores
            scores[i] = (
                (1.0 / (1.0 + size_variance)) * 0.3 +
                (1.0 / (1.0 + timing_regularity)) * 0.2 + 
                volume_score * 0.3 +
                impact_score * 0.2
            )
        
        return scores
    
    # Generate test data
    np.random.seed(42)
    n_orders = 50000
    
    # Simulate iceberg orders (consistent sizes, regular intervals)
    order_sizes = np.concatenate([
        np.random.normal(1000, 50, n_orders // 2),  # Iceberg orders
        np.random.exponential(500, n_orders // 2),  # Regular orders
    ])
    
    order_intervals = np.concatenate([
        np.random.normal(30, 2, n_orders // 2),   # Regular intervals for icebergs
        np.random.exponential(15, n_orders // 2), # Irregular intervals for others
    ])
    
    price_impact = np.random.uniform(0, 0.1, n_orders)
    
    print(f"Calculating iceberg scores for {n_orders} orders...")
    
    with timer("Optimized Iceberg Score Calculation"):
        scores = optimized_iceberg_score(
            order_sizes, 
            order_intervals, 
            price_impact
        )
    
    # Analyze results
    high_score_orders = np.sum(scores > 0.7)
    print(f"Orders with high iceberg score (>0.7): {high_score_orders}")
    print(f"Average score: {np.mean(scores):.4f}")


def example_memory_efficient_processing():
    """Example: Memory-efficient processing of large order book data."""
    print("\n" + "="*60)
    print("EXAMPLE: MEMORY-EFFICIENT PROCESSING")
    print("="*60)
    
    # Simulate streaming order book data
    def generate_order_book_stream(n_updates=100000):
        """Generate simulated order book updates."""
        np.random.seed(42)
        for i in range(n_updates):
            yield {
                'timestamp': time.time() + i,
                'bid_price': np.random.uniform(99, 101),
                'ask_price': np.random.uniform(101, 103),
                'bid_volume': np.random.uniform(100, 1000),
                'ask_volume': np.random.uniform(100, 1000),
            }
    
    print("Processing order book stream with memory-efficient structures...")
    
    # Use circular buffers for fixed-memory storage
    buffer_size = 10000
    price_buffer = CircularBuffer(buffer_size, dtype=float)
    volume_buffer = CircularBuffer(buffer_size, dtype=float) 
    
    # Use rolling windows for statistics
    price_window = RollingWindow(1000)
    volume_window = RollingWindow(1000)
    
    # Monitor memory usage
    monitor = MemoryMonitor()
    initial_memory = monitor.get_memory_info()['process_rss_mb']
    
    with timer("Memory-Efficient Order Book Processing"):
        for i, update in enumerate(generate_order_book_stream()):
            # Calculate mid price and total volume
            mid_price = (update['bid_price'] + update['ask_price']) / 2
            total_volume = update['bid_volume'] + update['ask_volume']
            
            # Add to circular buffers (fixed memory)
            price_buffer.append(mid_price)
            volume_buffer.append(total_volume)
            
            # Update rolling statistics (constant memory)
            price_window.update(mid_price)
            volume_window.update(total_volume)
            
            # Calculate features using recent data only
            if i % 1000 == 0 and i > 0:
                current_memory = monitor.get_memory_info()['process_rss_mb']
                
                # Get recent price data for volatility calculation
                recent_prices = price_buffer.get_recent(100)
                if len(recent_prices) > 1:
                    returns = np.diff(np.log(recent_prices))
                    volatility = np.std(returns)
                else:
                    volatility = 0.0
                
                print(f"  Update {i:,}: Memory={current_memory:.2f}MB, "
                      f"Price={price_window.mean:.2f}, "
                      f"Volume={volume_window.mean:.0f}, "
                      f"Volatility={volatility:.6f}")
    
    final_memory = monitor.get_memory_info()['process_rss_mb']
    memory_usage = final_memory - initial_memory
    
    print(f"Total memory usage: {memory_usage:.2f} MB")
    print(f"Buffer capacity: {price_buffer.capacity} items")
    print(f"Final buffer size: {len(price_buffer)} items")


def example_parallel_feature_engineering():
    """Example: Parallel feature engineering for multiple time windows."""
    print("\n" + "="*60)
    print("EXAMPLE: PARALLEL FEATURE ENGINEERING")  
    print("="*60)
    
    # Generate large dataset
    np.random.seed(42)
    n_samples = 100000
    
    data = {
        'prices': np.random.uniform(100, 200, n_samples),
        'volumes': np.random.uniform(1, 1000, n_samples),
        'bid_prices': np.random.uniform(99, 199, n_samples),
        'ask_prices': np.random.uniform(101, 201, n_samples),
        'bid_volumes': np.random.uniform(1, 500, n_samples),
        'ask_volumes': np.random.uniform(1, 500, n_samples),
    }
    
    print(f"Engineering features for {n_samples} samples...")
    
    # Define feature calculation functions
    def rolling_mean_feature(prices, window):
        return fast_rolling_mean(prices, window)
    
    def vwap_feature(prices, volumes, window):
        return fast_vwap(prices, volumes, window)
    
    def imbalance_feature(bid_vols, ask_vols, bid_prices, ask_prices):
        vol_imb, price_imb, depth_imb = fast_order_flow_imbalance(
            bid_vols, ask_vols, bid_prices, ask_prices
        )
        return vol_imb
    
    # Sequential processing
    print("\nSequential feature engineering:")
    with timer("Sequential Processing"):
        sequential_features = {}
        
        # Multiple time windows
        windows = [10, 30, 60, 300, 900]
        for window in windows:
            sequential_features[f'rolling_mean_{window}'] = rolling_mean_feature(
                data['prices'], window
            )
            sequential_features[f'vwap_{window}'] = vwap_feature(
                data['prices'], data['volumes'], window
            )
        
        # Order flow imbalance
        sequential_features['order_flow_imbalance'] = imbalance_feature(
            data['bid_volumes'], data['ask_volumes'],
            data['bid_prices'], data['ask_prices']
        )
    
    print(f"Sequential features calculated: {len(sequential_features)}")
    
    # Parallel processing
    print(f"\nParallel feature engineering:")
    config = ParallelConfig(n_workers=4, use_processes=True)
    engineer = ParallelFeatureEngineer(config)
    
    with timer("Parallel Processing"):
        # Parallel rolling features
        rolling_features = engineer.rolling_features_parallel(
            data['prices'],
            windows,
            rolling_mean_feature
        )
        
        vwap_features = engineer.rolling_features_parallel(
            data['volumes'], # Using volumes as test data  
            windows,
            lambda data, window: fast_vwap(
                data, np.ones_like(data), window
            )
        )
        
        # Combine all features
        parallel_features = {**rolling_features, **vwap_features}
        
        # Add order flow imbalance
        parallel_features['order_flow_imbalance'] = imbalance_feature(
            data['bid_volumes'], data['ask_volumes'],
            data['bid_prices'], data['ask_prices']
        )
    
    print(f"Parallel features calculated: {len(parallel_features)}")


def example_optimized_model_inference():
    """Example: Optimized model inference with batching and pooling."""
    print("\n" + "="*60)
    print("EXAMPLE: OPTIMIZED MODEL INFERENCE")
    print("="*60)
    
    # Simulate a simple model inference function
    @njit_if_available(cache=True)
    def simple_iceberg_model(features):
        """Simple iceberg detection model."""
        n_samples, n_features = features.shape
        predictions = np.zeros(n_samples)
        
        # Simple weighted sum model
        weights = np.array([0.3, 0.2, 0.1, 0.15, 0.25])[:n_features]
        
        for i in range(n_samples):
            score = 0.0
            for j in range(n_features):
                score += features[i, j] * weights[j]
            predictions[i] = 1.0 / (1.0 + np.exp(-score))  # Sigmoid
        
        return predictions
    
    # Generate test data
    np.random.seed(42)
    n_samples = 100000
    n_features = 5
    
    print(f"Running inference on {n_samples} samples with {n_features} features...")
    
    # Regular processing (one large batch)
    with timer("Regular Batch Inference"):
        features = np.random.randn(n_samples, n_features)
        predictions = simple_iceberg_model(features)
    
    print(f"Regular inference completed: {len(predictions)} predictions")
    
    # Memory-efficient processing with array pooling
    print(f"\nMemory-efficient batched inference:")
    batch_size = 10000
    n_batches = n_samples // batch_size
    
    with timer("Pooled Batch Inference"):
        all_predictions = []
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, n_samples)
            batch_size_actual = end_idx - start_idx
            
            # Use pooled array for batch processing
            with pooled_array((batch_size_actual, n_features)) as batch_features:
                # Fill with random data (in practice, this would be real features)
                batch_features[:] = np.random.randn(batch_size_actual, n_features)
                
                # Run inference
                batch_predictions = simple_iceberg_model(batch_features)
                all_predictions.extend(batch_predictions)
    
    print(f"Pooled inference completed: {len(all_predictions)} predictions")
    
    # Verify results are similar
    subset_size = min(len(predictions), len(all_predictions))
    max_diff = np.max(np.abs(
        predictions[:subset_size] - np.array(all_predictions[:subset_size])
    ))
    print(f"Maximum prediction difference: {max_diff:.10f}")


def example_real_time_optimization():
    """Example: Real-time optimization with memory limits and monitoring."""
    print("\n" + "="*60)
    print("EXAMPLE: REAL-TIME OPTIMIZATION")
    print("="*60)
    
    # Simulate real-time trading data processing
    class RealTimeIcebergDetector:
        def __init__(self, memory_limit_mb=100):
            self.memory_limit = memory_limit_mb
            self.price_buffer = CircularBuffer(10000, dtype=float)
            self.volume_buffer = CircularBuffer(10000, dtype=float)
            self.feature_window = RollingWindow(1000)
            self.monitor = MemoryMonitor()
            
        @profile_calls()
        def process_market_data(self, price, volume):
            """Process incoming market data."""
            # Add to buffers
            self.price_buffer.append(price)
            self.volume_buffer.append(volume)
            
            # Calculate features
            if len(self.price_buffer) >= 100:
                recent_prices = self.price_buffer.get_recent(100)
                recent_volumes = self.volume_buffer.get_recent(100)
                
                # Fast VWAP calculation
                vwap = fast_vwap(recent_prices, recent_volumes, 50)
                current_vwap = vwap[-1] if len(vwap) > 0 else price
                
                # Update rolling statistics
                self.feature_window.update(current_vwap)
                
                return {
                    'vwap': current_vwap,
                    'vwap_mean': self.feature_window.mean,
                    'vwap_std': self.feature_window.std,
                }
            
            return None
        
        def check_memory_usage(self):
            """Check if memory usage is within limits."""
            memory_info = self.monitor.get_memory_info()
            if memory_info['process_rss_mb'] > self.memory_limit:
                print(f"Warning: Memory usage {memory_info['process_rss_mb']:.2f}MB "
                      f"exceeds limit {self.memory_limit}MB")
                return False
            return True
    
    print("Starting real-time iceberg detection simulation...")
    
    detector = RealTimeIcebergDetector(memory_limit_mb=150)
    
    # Simulate real-time data stream
    np.random.seed(42)
    n_updates = 50000
    
    with timer("Real-Time Processing"):
        iceberg_signals = []
        
        for i in range(n_updates):
            # Generate market data
            base_price = 100 + np.sin(i / 1000) * 10
            price = base_price + np.random.normal(0, 0.1)
            volume = np.random.uniform(100, 1000)
            
            # Process data
            features = detector.process_market_data(price, volume)
            
            if features and i % 10000 == 0:
                # Check for iceberg signals (simplified logic)
                vwap_deviation = abs(features['vwap'] - features['vwap_mean'])
                normalized_deviation = (
                    vwap_deviation / features['vwap_std'] 
                    if features['vwap_std'] > 0 else 0
                )
                
                is_iceberg = normalized_deviation < 0.5  # Low deviation suggests hidden liquidity
                iceberg_signals.append(is_iceberg)
                
                print(f"  Update {i:,}: VWAP={features['vwap']:.2f}, "
                      f"Deviation={normalized_deviation:.3f}, "
                      f"Iceberg={is_iceberg}")
                
                # Check memory usage
                detector.check_memory_usage()
    
    print(f"Processing complete. Iceberg signals detected: {sum(iceberg_signals)}")
    
    # Print final profiling stats
    from iceberg_detector.utils import print_global_stats
    print(f"\nFinal profiling statistics:")
    print_global_stats()


def run_all_examples():
    """Run all optimization examples."""
    print("="*80)
    print("ICEBERG DETECTOR OPTIMIZATION EXAMPLES")
    print("="*80)
    
    examples = [
        ("Profiling Decorators", example_profiling_decorators),
        ("Numba Optimization", example_numba_optimization), 
        ("Memory-Efficient Processing", example_memory_efficient_processing),
        ("Parallel Feature Engineering", example_parallel_feature_engineering),
        ("Optimized Model Inference", example_optimized_model_inference),
        ("Real-Time Optimization", example_real_time_optimization),
    ]
    
    for name, example_func in examples:
        try:
            print(f"\nRunning: {name}")
            example_func()
        except Exception as e:
            print(f"Example '{name}' failed: {e}")
    
    print("\n" + "="*80)
    print("ALL EXAMPLES COMPLETE")
    print("="*80)


if __name__ == "__main__":
    run_all_examples()