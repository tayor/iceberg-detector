"""Performance profiling utilities for the iceberg detector.

This module provides decorators and utilities for profiling function performance,
measuring execution time, memory usage, and identifying bottlenecks in the
iceberg detection system.
"""

import cProfile
import functools
import io
import pstats
import time
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union

try:
    import line_profiler
    HAS_LINE_PROFILER = True
except ImportError:
    HAS_LINE_PROFILER = False

import psutil


F = TypeVar('F', bound=Callable[..., Any])


class ProfilerError(Exception):
    """Base exception for profiling errors."""
    pass


class PerformanceTimer:
    """Context manager for timing code execution."""
    
    def __init__(self, name: str = "Operation", verbose: bool = True):
        """Initialize timer.
        
        Args:
            name: Name of the operation being timed
            verbose: Whether to print timing results
        """
        self.name = name
        self.verbose = verbose
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.elapsed_time: Optional[float] = None
    
    def __enter__(self) -> 'PerformanceTimer':
        """Start timing."""
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """End timing and optionally print results."""
        self.end_time = time.perf_counter()
        if self.start_time is not None:
            self.elapsed_time = self.end_time - self.start_time
            if self.verbose:
                print(f"{self.name}: {self.elapsed_time:.6f} seconds")


class MemoryProfiler:
    """Memory usage profiler."""
    
    def __init__(self):
        """Initialize memory profiler."""
        self.process = psutil.Process()
    
    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage.
        
        Returns:
            Dictionary with memory usage statistics in MB
        """
        memory_info = self.process.memory_info()
        return {
            'rss': memory_info.rss / 1024 / 1024,  # MB
            'vms': memory_info.vms / 1024 / 1024,  # MB
            'percent': self.process.memory_percent(),
        }
    
    @contextmanager
    def measure(self, name: str = "Operation"):
        """Context manager to measure memory usage during execution.
        
        Args:
            name: Name of the operation being measured
        """
        start_memory = self.get_memory_usage()
        yield
        end_memory = self.get_memory_usage()
        
        memory_delta = {
            key: end_memory[key] - start_memory[key]
            for key in start_memory.keys()
        }
        
        print(f"\n{name} Memory Usage:")
        print(f"  Before: RSS={start_memory['rss']:.2f}MB, "
              f"VMS={start_memory['vms']:.2f}MB")
        print(f"  After:  RSS={end_memory['rss']:.2f}MB, "
              f"VMS={end_memory['vms']:.2f}MB")
        print(f"  Delta:  RSS={memory_delta['rss']:.2f}MB, "
              f"VMS={memory_delta['vms']:.2f}MB")


class FunctionProfiler:
    """Profiler for tracking function call statistics."""
    
    def __init__(self):
        """Initialize function profiler."""
        self.call_counts: Dict[str, int] = defaultdict(int)
        self.total_times: Dict[str, float] = defaultdict(float)
        self.call_times: Dict[str, List[float]] = defaultdict(list)
    
    def record_call(self, func_name: str, execution_time: float) -> None:
        """Record a function call.
        
        Args:
            func_name: Name of the function
            execution_time: Execution time in seconds
        """
        self.call_counts[func_name] += 1
        self.total_times[func_name] += execution_time
        self.call_times[func_name].append(execution_time)
    
    def get_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get profiling statistics.
        
        Returns:
            Dictionary with statistics for each function
        """
        stats = {}
        for func_name in self.call_counts:
            call_count = self.call_counts[func_name]
            total_time = self.total_times[func_name]
            times = self.call_times[func_name]
            
            stats[func_name] = {
                'call_count': call_count,
                'total_time': total_time,
                'average_time': total_time / call_count if call_count > 0 else 0,
                'min_time': min(times) if times else 0,
                'max_time': max(times) if times else 0,
            }
        
        return stats
    
    def print_stats(self) -> None:
        """Print profiling statistics."""
        stats = self.get_stats()
        if not stats:
            print("No profiling data available.")
            return
        
        print("\nFunction Profiling Statistics:")
        print("=" * 80)
        print(f"{'Function':<30} {'Calls':<8} {'Total (s)':<12} "
              f"{'Avg (s)':<12} {'Min (s)':<12} {'Max (s)':<12}")
        print("-" * 80)
        
        # Sort by total time descending
        sorted_stats = sorted(
            stats.items(),
            key=lambda x: x[1]['total_time'],
            reverse=True
        )
        
        for func_name, func_stats in sorted_stats:
            print(f"{func_name:<30} {func_stats['call_count']:<8} "
                  f"{func_stats['total_time']:<12.6f} "
                  f"{func_stats['average_time']:<12.6f} "
                  f"{func_stats['min_time']:<12.6f} "
                  f"{func_stats['max_time']:<12.6f}")
    
    def reset(self) -> None:
        """Reset profiling statistics."""
        self.call_counts.clear()
        self.total_times.clear()
        self.call_times.clear()


# Global profiler instance
_global_profiler = FunctionProfiler()


def profile_calls(profiler: Optional[FunctionProfiler] = None) -> Callable[[F], F]:
    """Decorator to profile function calls.
    
    Args:
        profiler: Custom profiler instance, uses global if None
    
    Returns:
        Decorated function
    """
    def decorator(func: F) -> F:
        profiler_instance = profiler or _global_profiler
        
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start_time = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                end_time = time.perf_counter()
                execution_time = end_time - start_time
                profiler_instance.record_call(
                    f"{func.__module__}.{func.__qualname__}",
                    execution_time
                )
        
        return wrapper  # type: ignore
    return decorator


def profile_time(name: Optional[str] = None, verbose: bool = True) -> Callable[[F], F]:
    """Decorator to time function execution.
    
    Args:
        name: Custom name for the operation
        verbose: Whether to print timing results
    
    Returns:
        Decorated function
    """
    def decorator(func: F) -> F:
        operation_name = name or f"{func.__module__}.{func.__qualname__}"
        
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with PerformanceTimer(operation_name, verbose):
                return func(*args, **kwargs)
        
        return wrapper  # type: ignore
    return decorator


def profile_memory(name: Optional[str] = None) -> Callable[[F], F]:
    """Decorator to profile memory usage during function execution.
    
    Args:
        name: Custom name for the operation
    
    Returns:
        Decorated function
    """
    def decorator(func: F) -> F:
        operation_name = name or f"{func.__module__}.{func.__qualname__}"
        memory_profiler = MemoryProfiler()
        
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with memory_profiler.measure(operation_name):
                return func(*args, **kwargs)
        
        return wrapper  # type: ignore
    return decorator


def profile_cprofile(
    output_file: Optional[Union[str, Path]] = None,
    sort_by: str = 'cumulative'
) -> Callable[[F], F]:
    """Decorator to profile function with cProfile.
    
    Args:
        output_file: Optional file to save profile results
        sort_by: Sort criteria for profile results
    
    Returns:
        Decorated function
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            profiler = cProfile.Profile()
            profiler.enable()
            
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                profiler.disable()
                
                # Create stats object
                stats_stream = io.StringIO()
                stats = pstats.Stats(profiler, stream=stats_stream)
                stats.sort_stats(sort_by)
                stats.print_stats()
                
                # Print to console
                print(f"\ncProfile results for {func.__qualname__}:")
                print(stats_stream.getvalue())
                
                # Save to file if specified
                if output_file:
                    output_path = Path(output_file)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    with open(output_path, 'w') as f:
                        f.write(f"cProfile results for {func.__qualname__}\n")
                        f.write(f"Generated at: {datetime.now()}\n\n")
                        f.write(stats_stream.getvalue())
        
        return wrapper  # type: ignore
    return decorator


def profile_line(
    output_file: Optional[Union[str, Path]] = None
) -> Callable[[F], F]:
    """Decorator to profile function line-by-line with line_profiler.
    
    Args:
        output_file: Optional file to save profile results
    
    Returns:
        Decorated function
    
    Raises:
        ProfilerError: If line_profiler is not available
    """
    if not HAS_LINE_PROFILER:
        raise ProfilerError(
            "line_profiler is not installed. Install with: pip install line_profiler"
        )
    
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            profiler = line_profiler.LineProfiler()
            profiler.add_function(func)
            profiler.enable_by_count()
            
            try:
                result = func(*args, **kwargs)
                return result
            finally:
                profiler.disable_by_count()
                
                # Capture output
                stats_stream = io.StringIO()
                profiler.print_stats(stream=stats_stream)
                
                # Print to console
                print(f"\nLine profiler results for {func.__qualname__}:")
                print(stats_stream.getvalue())
                
                # Save to file if specified
                if output_file:
                    output_path = Path(output_file)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    
                    with open(output_path, 'w') as f:
                        f.write(f"Line profiler results for {func.__qualname__}\n")
                        f.write(f"Generated at: {datetime.now()}\n\n")
                        f.write(stats_stream.getvalue())
        
        return wrapper  # type: ignore
    return decorator


def benchmark(
    iterations: int = 1000,
    warmup: int = 100,
    name: Optional[str] = None
) -> Callable[[F], F]:
    """Decorator to benchmark function performance.
    
    Args:
        iterations: Number of iterations to run
        warmup: Number of warmup iterations
        name: Custom name for the benchmark
    
    Returns:
        Decorated function
    """
    def decorator(func: F) -> F:
        benchmark_name = name or f"{func.__module__}.{func.__qualname__}"
        
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            print(f"\nBenchmarking {benchmark_name}...")
            print(f"Warmup: {warmup} iterations, Benchmark: {iterations} iterations")
            
            # Warmup runs
            for _ in range(warmup):
                func(*args, **kwargs)
            
            # Benchmark runs
            times = []
            for _ in range(iterations):
                start_time = time.perf_counter()
                result = func(*args, **kwargs)
                end_time = time.perf_counter()
                times.append(end_time - start_time)
            
            # Calculate statistics
            total_time = sum(times)
            avg_time = total_time / iterations
            min_time = min(times)
            max_time = max(times)
            
            # Sort times to calculate percentiles
            sorted_times = sorted(times)
            p50 = sorted_times[int(iterations * 0.5)]
            p95 = sorted_times[int(iterations * 0.95)]
            p99 = sorted_times[int(iterations * 0.99)]
            
            print(f"\nBenchmark Results for {benchmark_name}:")
            print(f"  Iterations: {iterations}")
            print(f"  Total time: {total_time:.6f}s")
            print(f"  Average:    {avg_time:.6f}s")
            print(f"  Min:        {min_time:.6f}s")
            print(f"  Max:        {max_time:.6f}s")
            print(f"  P50:        {p50:.6f}s")
            print(f"  P95:        {p95:.6f}s")
            print(f"  P99:        {p99:.6f}s")
            print(f"  Throughput: {iterations/total_time:.2f} ops/sec")
            
            return result
        
        return wrapper  # type: ignore
    return decorator


def get_global_profiler() -> FunctionProfiler:
    """Get the global profiler instance.
    
    Returns:
        Global FunctionProfiler instance
    """
    return _global_profiler


def print_global_stats() -> None:
    """Print statistics from the global profiler."""
    _global_profiler.print_stats()


def reset_global_profiler() -> None:
    """Reset the global profiler statistics."""
    _global_profiler.reset()


# Convenience context managers
@contextmanager
def timer(name: str = "Operation", verbose: bool = True):
    """Context manager for timing code execution.
    
    Args:
        name: Name of the operation
        verbose: Whether to print timing results
    """
    with PerformanceTimer(name, verbose) as t:
        yield t


@contextmanager
def memory_tracker(name: str = "Operation"):
    """Context manager for tracking memory usage.
    
    Args:
        name: Name of the operation
    """
    profiler = MemoryProfiler()
    with profiler.measure(name):
        yield profiler