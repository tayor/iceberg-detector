"""Utility functions and helper modules.

This package provides performance optimization utilities including:
- Profiling tools for measuring performance and identifying bottlenecks
- Numba JIT compilation for numerical computations
- Memory optimization with circular buffers and streaming processing
- Parallel processing utilities for multicore execution
"""

from .profiling import (
    # Profiling decorators
    profile_calls,
    profile_time,
    profile_memory,
    profile_cprofile,
    profile_line,
    benchmark,
    
    # Context managers
    timer,
    memory_tracker,
    
    # Profiler classes
    PerformanceTimer,
    MemoryProfiler,
    FunctionProfiler,
    
    # Utility functions
    get_global_profiler,
    print_global_stats,
    reset_global_profiler,
)

from .optimization import (
    # JIT decorators
    jit_fallback,
    njit_if_available,
    
    # Optimized numerical functions
    fast_rolling_mean,
    fast_rolling_std,
    fast_ema,
    fast_vwap,
    fast_order_flow_imbalance,
    fast_trade_flow_imbalance,
    fast_price_persistence,
    fast_feature_matrix_calculation,
    fast_zscore_normalization,
    fast_percentile_rank,
    
    # Optimization utilities
    create_optimized_function,
    optimize_array_function,
    optimize_parallel_function,
    get_numba_info,
    print_numba_info,
)

from .memory import (
    # Memory-efficient data structures
    CircularBuffer,
    RollingWindow,
    MemoryPool,
    LRUCache,
    
    # Streaming processing
    StreamProcessor,
    DataFrameChunker,
    
    # Memory management
    MemoryMappedArray,
    MemoryMonitor,
    pooled_array,
    memory_limit_context,
    
    # Memory optimization functions
    optimize_dataframe_memory,
    clear_memory_caches,
    get_memory_usage_report,
    print_memory_report,
    get_memory_pool,
)

from .parallel import (
    # Parallel processing classes
    WorkerPool,
    ParallelFeatureEngineer,
    ParallelDataProcessor,
    AsyncTaskQueue,
    
    # Configuration
    ParallelConfig,
    TaskResult,
    
    # Decorators
    parallel_map,
    
    # Context managers
    parallel_context,
    
    # Utility functions
    get_optimal_workers,
    benchmark_parallel_performance,
    print_parallel_benchmark,
    parallel_array_operation,
    parallel_feature_calculation,
)

# Conditional imports
try:
    from .parallel import joblib_parallel
    __all_parallel = ['joblib_parallel']
except ImportError:
    __all_parallel = []

__all__ = [
    # Profiling
    'profile_calls',
    'profile_time', 
    'profile_memory',
    'profile_cprofile',
    'profile_line',
    'benchmark',
    'timer',
    'memory_tracker',
    'PerformanceTimer',
    'MemoryProfiler',
    'FunctionProfiler',
    'get_global_profiler',
    'print_global_stats',
    'reset_global_profiler',
    
    # Optimization
    'jit_fallback',
    'njit_if_available',
    'fast_rolling_mean',
    'fast_rolling_std',
    'fast_ema',
    'fast_vwap',
    'fast_order_flow_imbalance',
    'fast_trade_flow_imbalance',
    'fast_price_persistence',
    'fast_feature_matrix_calculation',
    'fast_zscore_normalization',
    'fast_percentile_rank',
    'create_optimized_function',
    'optimize_array_function',
    'optimize_parallel_function',
    'get_numba_info',
    'print_numba_info',
    
    # Memory
    'CircularBuffer',
    'RollingWindow',
    'MemoryPool',
    'LRUCache',
    'StreamProcessor',
    'DataFrameChunker',
    'MemoryMappedArray',
    'MemoryMonitor',
    'pooled_array',
    'memory_limit_context',
    'optimize_dataframe_memory',
    'clear_memory_caches',
    'get_memory_usage_report',
    'print_memory_report',
    'get_memory_pool',
    
    # Parallel
    'WorkerPool',
    'ParallelFeatureEngineer', 
    'ParallelDataProcessor',
    'AsyncTaskQueue',
    'ParallelConfig',
    'TaskResult',
    'parallel_map',
    'parallel_context',
    'get_optimal_workers',
    'benchmark_parallel_performance',
    'print_parallel_benchmark',
    'parallel_array_operation',
    'parallel_feature_calculation',
] + __all_parallel
