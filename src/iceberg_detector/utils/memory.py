"""Memory optimization utilities for the iceberg detector.

This module provides memory-efficient data structures, streaming processing
utilities, and memory management tools to handle large-scale order book
and trade data efficiently.
"""

import gc
import mmap
import threading
import weakref
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Dict, Generator, Iterator, List, Optional, TypeVar, Union

import numpy as np
import psutil

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


T = TypeVar('T')


class MemoryError(Exception):
    """Base exception for memory-related errors."""
    pass


class CircularBuffer:
    """Memory-efficient circular buffer for streaming data.
    
    Maintains a fixed-size buffer that overwrites old data when full,
    providing O(1) append operations and memory usage.
    """
    
    def __init__(self, maxsize: int, dtype: type = float):
        """Initialize circular buffer.
        
        Args:
            maxsize: Maximum number of items to store
            dtype: Data type for the buffer
        """
        if maxsize <= 0:
            raise ValueError("Buffer size must be positive")
        
        self.maxsize = maxsize
        self.dtype = dtype
        self._buffer = np.empty(maxsize, dtype=dtype)
        self._head = 0
        self._size = 0
        self._lock = Lock()
    
    def append(self, item: Any) -> None:
        """Add item to buffer.
        
        Args:
            item: Item to add
        """
        with self._lock:
            self._buffer[self._head] = item
            self._head = (self._head + 1) % self.maxsize
            if self._size < self.maxsize:
                self._size += 1
    
    def extend(self, items: List[Any]) -> None:
        """Add multiple items to buffer.
        
        Args:
            items: Items to add
        """
        for item in items:
            self.append(item)
    
    def get_array(self) -> np.ndarray:
        """Get buffer contents as numpy array.
        
        Returns:
            Array with current buffer contents in chronological order
        """
        with self._lock:
            if self._size == 0:
                return np.array([], dtype=self.dtype)
            elif self._size < self.maxsize:
                return self._buffer[:self._size].copy()
            else:
                # Buffer is full, need to reorder
                return np.concatenate([
                    self._buffer[self._head:],
                    self._buffer[:self._head]
                ])
    
    def get_recent(self, n: int) -> np.ndarray:
        """Get the n most recent items.
        
        Args:
            n: Number of recent items to get
        
        Returns:
            Array with n most recent items
        """
        with self._lock:
            if n <= 0 or self._size == 0:
                return np.array([], dtype=self.dtype)
            
            n = min(n, self._size)
            if self._size < self.maxsize:
                return self._buffer[max(0, self._size - n):self._size].copy()
            else:
                start_idx = (self._head - n) % self.maxsize
                if start_idx + n <= self.maxsize:
                    return self._buffer[start_idx:start_idx + n].copy()
                else:
                    return np.concatenate([
                        self._buffer[start_idx:],
                        self._buffer[:self._head]
                    ])
    
    def clear(self) -> None:
        """Clear buffer contents."""
        with self._lock:
            self._head = 0
            self._size = 0
    
    def __len__(self) -> int:
        """Get current buffer size."""
        return self._size
    
    @property
    def is_full(self) -> bool:
        """Check if buffer is full."""
        return self._size == self.maxsize
    
    @property
    def capacity(self) -> int:
        """Get buffer capacity."""
        return self.maxsize


class RollingWindow:
    """Memory-efficient rolling window for streaming calculations.
    
    Maintains statistics over a rolling window of data points
    without storing all historical data.
    """
    
    def __init__(self, window_size: int):
        """Initialize rolling window.
        
        Args:
            window_size: Size of the rolling window
        """
        self.window_size = window_size
        self.buffer = CircularBuffer(window_size, dtype=float)
        self._sum = 0.0
        self._sum_sq = 0.0
        self._count = 0
        self._lock = Lock()
    
    def update(self, value: float) -> None:
        """Add new value to rolling window.
        
        Args:
            value: New value to add
        """
        with self._lock:
            if self.buffer.is_full:
                # Remove old value from statistics
                old_value = self.buffer._buffer[self.buffer._head]
                self._sum -= old_value
                self._sum_sq -= old_value * old_value
            else:
                self._count += 1
            
            # Add new value
            self.buffer.append(value)
            self._sum += value
            self._sum_sq += value * value
    
    @property
    def mean(self) -> float:
        """Get rolling mean."""
        with self._lock:
            return self._sum / self._count if self._count > 0 else 0.0
    
    @property
    def variance(self) -> float:
        """Get rolling variance."""
        with self._lock:
            if self._count <= 1:
                return 0.0
            
            mean_val = self._sum / self._count
            return (self._sum_sq / self._count) - (mean_val * mean_val)
    
    @property
    def std(self) -> float:
        """Get rolling standard deviation."""
        return np.sqrt(max(0, self.variance))
    
    @property
    def count(self) -> int:
        """Get number of values in window."""
        return self._count
    
    def reset(self) -> None:
        """Reset rolling window."""
        with self._lock:
            self.buffer.clear()
            self._sum = 0.0
            self._sum_sq = 0.0
            self._count = 0


class MemoryPool:
    """Memory pool for reusing numpy arrays to reduce allocation overhead."""
    
    def __init__(self, max_arrays: int = 1000):
        """Initialize memory pool.
        
        Args:
            max_arrays: Maximum number of arrays to keep in pool
        """
        self.max_arrays = max_arrays
        self._pools: Dict[tuple, List[np.ndarray]] = {}
        self._lock = Lock()
    
    def get_array(self, shape: tuple, dtype: np.dtype = np.float64) -> np.ndarray:
        """Get array from pool or create new one.
        
        Args:
            shape: Array shape
            dtype: Array data type
        
        Returns:
            Numpy array
        """
        key = (shape, dtype)
        
        with self._lock:
            if key in self._pools and self._pools[key]:
                array = self._pools[key].pop()
                array.fill(0)  # Clear contents
                return array
        
        return np.zeros(shape, dtype=dtype)
    
    def return_array(self, array: np.ndarray) -> None:
        """Return array to pool for reuse.
        
        Args:
            array: Array to return to pool
        """
        key = (array.shape, array.dtype)
        
        with self._lock:
            if key not in self._pools:
                self._pools[key] = []
            
            if len(self._pools[key]) < self.max_arrays:
                self._pools[key].append(array)
    
    def clear(self) -> None:
        """Clear all pools."""
        with self._lock:
            self._pools.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get memory pool statistics.
        
        Returns:
            Dictionary with pool statistics
        """
        with self._lock:
            stats = {
                'pool_count': len(self._pools),
                'total_arrays': sum(len(pool) for pool in self._pools.values()),
                'pools': {}
            }
            
            for key, pool in self._pools.items():
                shape, dtype = key
                array_size = np.prod(shape) * np.dtype(dtype).itemsize
                stats['pools'][str(key)] = {
                    'array_count': len(pool),
                    'array_size_bytes': array_size,
                    'total_size_bytes': array_size * len(pool)
                }
            
            return stats


# Global memory pool instance
_memory_pool = MemoryPool()


def get_memory_pool() -> MemoryPool:
    """Get global memory pool instance.
    
    Returns:
        Global MemoryPool instance
    """
    return _memory_pool


@contextmanager
def pooled_array(shape: tuple, dtype: np.dtype = np.float64):
    """Context manager for using pooled arrays.
    
    Args:
        shape: Array shape
        dtype: Array data type
    
    Yields:
        Numpy array from pool
    """
    array = _memory_pool.get_array(shape, dtype)
    try:
        yield array
    finally:
        _memory_pool.return_array(array)


class StreamProcessor:
    """Base class for streaming data processors with memory management."""
    
    def __init__(self, chunk_size: int = 10000):
        """Initialize stream processor.
        
        Args:
            chunk_size: Size of data chunks to process
        """
        self.chunk_size = chunk_size
        self.processed_count = 0
        self._buffer = []
    
    def process_item(self, item: Any) -> Optional[Any]:
        """Process a single item.
        
        Args:
            item: Item to process
        
        Returns:
            Processed item or None
        """
        raise NotImplementedError
    
    def process_chunk(self, chunk: List[Any]) -> List[Any]:
        """Process a chunk of items.
        
        Args:
            chunk: Chunk of items to process
        
        Returns:
            List of processed items
        """
        return [self.process_item(item) for item in chunk]
    
    def add_item(self, item: Any) -> Optional[List[Any]]:
        """Add item to processor.
        
        Args:
            item: Item to add
        
        Returns:
            Processed chunk if buffer is full, None otherwise
        """
        self._buffer.append(item)
        
        if len(self._buffer) >= self.chunk_size:
            chunk = self._buffer.copy()
            self._buffer.clear()
            result = self.process_chunk(chunk)
            self.processed_count += len(chunk)
            return result
        
        return None
    
    def flush(self) -> Optional[List[Any]]:
        """Process remaining items in buffer.
        
        Returns:
            Processed items or None if buffer is empty
        """
        if self._buffer:
            chunk = self._buffer.copy()
            self._buffer.clear()
            result = self.process_chunk(chunk)
            self.processed_count += len(chunk)
            return result
        return None


class DataFrameChunker:
    """Memory-efficient chunked processing for large DataFrames."""
    
    def __init__(self, chunk_size: int = 10000):
        """Initialize DataFrame chunker.
        
        Args:
            chunk_size: Number of rows per chunk
        """
        self.chunk_size = chunk_size
    
    def chunk_dataframe(self, df: Union['pd.DataFrame', 'pl.DataFrame']) -> Iterator[Union['pd.DataFrame', 'pl.DataFrame']]:
        """Chunk DataFrame into smaller pieces.
        
        Args:
            df: DataFrame to chunk
        
        Yields:
            DataFrame chunks
        """
        if HAS_PANDAS and isinstance(df, pd.DataFrame):
            for start in range(0, len(df), self.chunk_size):
                end = min(start + self.chunk_size, len(df))
                yield df.iloc[start:end]
        
        elif HAS_POLARS and isinstance(df, pl.DataFrame):
            for start in range(0, len(df), self.chunk_size):
                end = min(start + self.chunk_size, len(df))
                yield df.slice(start, end - start)
        
        else:
            raise ValueError("Unsupported DataFrame type")
    
    def process_chunked(
        self,
        df: Union['pd.DataFrame', 'pl.DataFrame'],
        func: Callable,
        combine_func: Optional[Callable] = None
    ) -> Union['pd.DataFrame', 'pl.DataFrame', List[Any]]:
        """Process DataFrame in chunks.
        
        Args:
            df: DataFrame to process
            func: Function to apply to each chunk
            combine_func: Function to combine chunk results
        
        Returns:
            Combined result
        """
        results = []
        
        for chunk in self.chunk_dataframe(df):
            result = func(chunk)
            results.append(result)
            
            # Force garbage collection after each chunk
            gc.collect()
        
        if combine_func:
            return combine_func(results)
        
        return results


class MemoryMappedArray:
    """Memory-mapped array for handling large datasets that don't fit in RAM."""
    
    def __init__(
        self,
        filename: Union[str, Path],
        shape: tuple,
        dtype: np.dtype = np.float64,
        mode: str = 'w+'
    ):
        """Initialize memory-mapped array.
        
        Args:
            filename: File path for memory mapping
            shape: Array shape
            dtype: Array data type
            mode: File mode ('r', 'r+', 'w+', 'c')
        """
        self.filename = Path(filename)
        self.shape = shape
        self.dtype = dtype
        self.mode = mode
        
        # Create directory if it doesn't exist
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        
        # Create memory-mapped array
        self._array = np.memmap(
            str(self.filename),
            dtype=dtype,
            mode=mode,
            shape=shape
        )
    
    @property
    def array(self) -> np.ndarray:
        """Get the memory-mapped array."""
        return self._array
    
    def __getitem__(self, key):
        """Get item from array."""
        return self._array[key]
    
    def __setitem__(self, key, value):
        """Set item in array."""
        self._array[key] = value
    
    def flush(self) -> None:
        """Flush changes to disk."""
        if hasattr(self._array, 'flush'):
            self._array.flush()
    
    def close(self) -> None:
        """Close memory-mapped array."""
        del self._array
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


class LRUCache:
    """Memory-efficient LRU cache with size limits."""
    
    def __init__(self, maxsize: int = 128):
        """Initialize LRU cache.
        
        Args:
            maxsize: Maximum number of items to cache
        """
        self.maxsize = maxsize
        self._cache: Dict[Any, Any] = {}
        self._access_order = deque()
        self._lock = Lock()
    
    def get(self, key: Any, default: Any = None) -> Any:
        """Get item from cache.
        
        Args:
            key: Cache key
            default: Default value if key not found
        
        Returns:
            Cached value or default
        """
        with self._lock:
            if key in self._cache:
                # Move to end (most recently used)
                self._access_order.remove(key)
                self._access_order.append(key)
                return self._cache[key]
            return default
    
    def put(self, key: Any, value: Any) -> None:
        """Put item in cache.
        
        Args:
            key: Cache key
            value: Value to cache
        """
        with self._lock:
            if key in self._cache:
                # Update existing item
                self._cache[key] = value
                self._access_order.remove(key)
                self._access_order.append(key)
            else:
                # Add new item
                if len(self._cache) >= self.maxsize:
                    # Remove least recently used item
                    lru_key = self._access_order.popleft()
                    del self._cache[lru_key]
                
                self._cache[key] = value
                self._access_order.append(key)
    
    def clear(self) -> None:
        """Clear cache."""
        with self._lock:
            self._cache.clear()
            self._access_order.clear()
    
    def __len__(self) -> int:
        """Get cache size."""
        return len(self._cache)


class MemoryMonitor:
    """Monitor system and process memory usage."""
    
    def __init__(self):
        """Initialize memory monitor."""
        self.process = psutil.Process()
        self._callbacks: List[Callable[[Dict[str, float]], None]] = []
    
    def get_memory_info(self) -> Dict[str, float]:
        """Get current memory information.
        
        Returns:
            Dictionary with memory statistics in MB
        """
        # Process memory
        process_memory = self.process.memory_info()
        process_percent = self.process.memory_percent()
        
        # System memory
        system_memory = psutil.virtual_memory()
        
        return {
            'process_rss_mb': process_memory.rss / 1024 / 1024,
            'process_vms_mb': process_memory.vms / 1024 / 1024,
            'process_percent': process_percent,
            'system_total_mb': system_memory.total / 1024 / 1024,
            'system_available_mb': system_memory.available / 1024 / 1024,
            'system_used_mb': system_memory.used / 1024 / 1024,
            'system_percent': system_memory.percent,
        }
    
    def add_callback(self, callback: Callable[[Dict[str, float]], None]) -> None:
        """Add callback for memory threshold events.
        
        Args:
            callback: Function to call when thresholds are exceeded
        """
        self._callbacks.append(callback)
    
    def check_thresholds(
        self,
        process_mb_threshold: Optional[float] = None,
        system_percent_threshold: Optional[float] = None
    ) -> None:
        """Check memory usage against thresholds.
        
        Args:
            process_mb_threshold: Process memory threshold in MB
            system_percent_threshold: System memory usage threshold (0-100)
        """
        memory_info = self.get_memory_info()
        
        trigger_callbacks = False
        
        if (process_mb_threshold and 
            memory_info['process_rss_mb'] > process_mb_threshold):
            trigger_callbacks = True
        
        if (system_percent_threshold and 
            memory_info['system_percent'] > system_percent_threshold):
            trigger_callbacks = True
        
        if trigger_callbacks:
            for callback in self._callbacks:
                callback(memory_info)


def optimize_dataframe_memory(df: 'pd.DataFrame') -> 'pd.DataFrame':
    """Optimize DataFrame memory usage by downcasting numeric types.
    
    Args:
        df: DataFrame to optimize
    
    Returns:
        Memory-optimized DataFrame
    
    Raises:
        ImportError: If pandas is not available
    """
    if not HAS_PANDAS:
        raise ImportError("pandas is required for optimize_dataframe_memory")
    
    optimized_df = df.copy()
    
    # Optimize numeric columns
    for col in optimized_df.columns:
        col_type = optimized_df[col].dtype
        
        if col_type != 'object':
            # Check if it's integer
            if pd.api.types.is_integer_dtype(col_type):
                c_min = optimized_df[col].min()
                c_max = optimized_df[col].max()
                
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    optimized_df[col] = optimized_df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    optimized_df[col] = optimized_df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    optimized_df[col] = optimized_df[col].astype(np.int32)
            
            # Check if it's float
            elif pd.api.types.is_float_dtype(col_type):
                c_min = optimized_df[col].min()
                c_max = optimized_df[col].max()
                
                if (c_min > np.finfo(np.float32).min and 
                    c_max < np.finfo(np.float32).max):
                    optimized_df[col] = optimized_df[col].astype(np.float32)
    
    return optimized_df


@contextmanager
def memory_limit_context(limit_mb: float):
    """Context manager to monitor memory usage within a limit.
    
    Args:
        limit_mb: Memory limit in MB
    
    Raises:
        MemoryError: If memory usage exceeds limit
    """
    monitor = MemoryMonitor()
    initial_memory = monitor.get_memory_info()['process_rss_mb']
    
    def check_memory():
        current_memory = monitor.get_memory_info()['process_rss_mb']
        if current_memory - initial_memory > limit_mb:
            raise MemoryError(
                f"Memory usage exceeded limit: "
                f"{current_memory - initial_memory:.2f}MB > {limit_mb}MB"
            )
    
    # Add callback for automatic checking
    monitor.add_callback(lambda info: check_memory())
    
    try:
        yield monitor
    finally:
        # Force garbage collection
        gc.collect()


def clear_memory_caches() -> None:
    """Clear various memory caches to free up memory."""
    # Clear global memory pool
    _memory_pool.clear()
    
    # Force garbage collection
    gc.collect()
    
    # Clear weak reference cache
    weakref.WeakKeyDictionary().clear()


def get_memory_usage_report() -> Dict[str, Any]:
    """Get comprehensive memory usage report.
    
    Returns:
        Dictionary with memory usage information
    """
    monitor = MemoryMonitor()
    memory_info = monitor.get_memory_info()
    
    # Memory pool stats
    pool_stats = _memory_pool.get_stats()
    
    # Python object counts
    import sys
    object_counts = {}
    for obj_type in [list, dict, tuple, set, str, int, float]:
        count = len([obj for obj in gc.get_objects() if type(obj) is obj_type])
        object_counts[obj_type.__name__] = count
    
    return {
        'memory_info': memory_info,
        'memory_pool': pool_stats,
        'object_counts': object_counts,
        'gc_stats': {
            'collections': gc.get_count(),
            'thresholds': gc.get_threshold(),
        }
    }


def print_memory_report() -> None:
    """Print comprehensive memory usage report."""
    report = get_memory_usage_report()
    
    print("Memory Usage Report")
    print("=" * 50)
    
    print("\nProcess Memory:")
    memory_info = report['memory_info']
    print(f"  RSS: {memory_info['process_rss_mb']:.2f} MB")
    print(f"  VMS: {memory_info['process_vms_mb']:.2f} MB")
    print(f"  Percent: {memory_info['process_percent']:.2f}%")
    
    print("\nSystem Memory:")
    print(f"  Total: {memory_info['system_total_mb']:.2f} MB")
    print(f"  Available: {memory_info['system_available_mb']:.2f} MB")
    print(f"  Used: {memory_info['system_used_mb']:.2f} MB")
    print(f"  Percent: {memory_info['system_percent']:.2f}%")
    
    print("\nMemory Pool:")
    pool_stats = report['memory_pool']
    print(f"  Pool count: {pool_stats['pool_count']}")
    print(f"  Total arrays: {pool_stats['total_arrays']}")
    
    print("\nObject Counts:")
    for obj_type, count in report['object_counts'].items():
        print(f"  {obj_type}: {count}")
    
    print("\nGarbage Collector:")
    gc_stats = report['gc_stats']
    print(f"  Collections: {gc_stats['collections']}")
    print(f"  Thresholds: {gc_stats['thresholds']}")