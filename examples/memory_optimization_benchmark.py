#!/usr/bin/env python3
"""Memory optimization benchmark for iceberg detector utilities.

This script demonstrates memory usage optimizations including circular buffers,
memory pools, streaming processing, and memory-mapped arrays.

Usage:
    python examples/memory_optimization_benchmark.py
"""

import gc
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from iceberg_detector.utils import (
    CircularBuffer,
    DataFrameChunker,
    LRUCache,
    MemoryMappedArray,
    MemoryMonitor,
    MemoryPool,
    RollingWindow,
    StreamProcessor,
    clear_memory_caches,
    get_memory_pool,
    get_memory_usage_report,
    memory_limit_context,
    pooled_array,
    print_memory_report,
    timer,
)

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    print("Warning: pandas not available, some benchmarks will be skipped")

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False
    print("Warning: polars not available, some benchmarks will be skipped")


class TestStreamProcessor(StreamProcessor):
    """Test stream processor for benchmarking."""
    
    def process_item(self, item):
        # Simple processing: square the value
        return item ** 2


def benchmark_circular_buffer():
    """Benchmark circular buffer vs regular list memory usage."""
    print("\n" + "="*60)
    print("CIRCULAR BUFFER MEMORY BENCHMARK")
    print("="*60)
    
    monitor = MemoryMonitor()
    initial_memory = monitor.get_memory_info()['process_rss_mb']
    
    print(f"Initial memory: {initial_memory:.2f} MB")
    
    # Test parameters
    n_items = 1000000
    buffer_size = 10000
    
    # Regular list approach
    print(f"\nRegular List (storing {n_items} items):")
    print("-" * 40)
    
    regular_list = []
    with timer("Regular List Creation"):
        for i in range(n_items):
            regular_list.append(float(i))
            if i % 100000 == 0:
                current_memory = monitor.get_memory_info()['process_rss_mb']
                print(f"  Items: {i:,}, Memory: {current_memory:.2f} MB")
    
    list_memory = monitor.get_memory_info()['process_rss_mb']
    list_usage = list_memory - initial_memory
    
    print(f"Regular list final memory: {list_memory:.2f} MB ({list_usage:.2f} MB used)")
    
    # Clear regular list
    del regular_list
    gc.collect()
    
    # Circular buffer approach
    print(f"\nCircular Buffer (fixed size {buffer_size}):")
    print("-" * 40)
    
    circular_buffer = CircularBuffer(buffer_size, dtype=float)
    with timer("Circular Buffer Creation"):
        for i in range(n_items):
            circular_buffer.append(float(i))
            if i % 100000 == 0:
                current_memory = monitor.get_memory_info()['process_rss_mb']
                print(f"  Items: {i:,}, Memory: {current_memory:.2f} MB")
    
    buffer_memory = monitor.get_memory_info()['process_rss_mb']
    buffer_usage = buffer_memory - initial_memory
    
    print(f"Circular buffer final memory: {buffer_memory:.2f} MB ({buffer_usage:.2f} MB used)")
    print(f"Memory savings: {list_usage - buffer_usage:.2f} MB ({(list_usage - buffer_usage) / list_usage * 100:.1f}%)")
    
    # Test access patterns
    print(f"\nAccess Pattern Benchmark:")
    print("-" * 30)
    
    # Get recent items
    n_recent = 1000
    with timer("Get Recent Items"):
        for _ in range(10000):
            recent = circular_buffer.get_recent(n_recent)
    
    # Get full array
    with timer("Get Full Array"):
        for _ in range(1000):
            full_array = circular_buffer.get_array()


def benchmark_memory_pool():
    """Benchmark memory pool for array reuse."""
    print("\n" + "="*60)
    print("MEMORY POOL BENCHMARK")
    print("="*60)
    
    monitor = MemoryMonitor()
    initial_memory = monitor.get_memory_info()['process_rss_mb']
    
    # Test parameters
    n_iterations = 10000
    array_shape = (1000, 100)
    
    print(f"Creating {n_iterations} arrays of shape {array_shape}")
    print("-" * 50)
    
    # Without memory pool
    print("Without memory pool:")
    with timer("Array Creation/Destruction"):
        for i in range(n_iterations):
            arr = np.zeros(array_shape, dtype=np.float64)
            # Simulate some work
            arr += i
            del arr
            
            if i % 1000 == 0:
                current_memory = monitor.get_memory_info()['process_rss_mb']
                print(f"  Iteration: {i:,}, Memory: {current_memory:.2f} MB")
    
    no_pool_memory = monitor.get_memory_info()['process_rss_mb']
    
    # Force garbage collection
    gc.collect()
    
    # With memory pool
    print("\nWith memory pool:")
    pool = get_memory_pool()
    pool.clear()  # Start fresh
    
    with timer("Array Pool Creation/Return"):
        for i in range(n_iterations):
            arr = pool.get_array(array_shape, dtype=np.float64)
            # Simulate some work
            arr += i
            pool.return_array(arr)
            
            if i % 1000 == 0:
                current_memory = monitor.get_memory_info()['process_rss_mb']
                print(f"  Iteration: {i:,}, Memory: {current_memory:.2f} MB")
    
    pool_memory = monitor.get_memory_info()['process_rss_mb']
    
    # Print pool statistics
    pool_stats = pool.get_stats()
    print(f"\nMemory Pool Statistics:")
    print(f"  Pool count: {pool_stats['pool_count']}")
    print(f"  Total arrays: {pool_stats['total_arrays']}")
    
    # Test pooled array context manager
    print(f"\nPooled Array Context Manager:")
    with timer("Pooled Array Context"):
        for i in range(n_iterations):
            with pooled_array(array_shape, dtype=np.float64) as arr:
                arr += i


def benchmark_rolling_window():
    """Benchmark rolling window statistics."""
    print("\n" + "="*60)
    print("ROLLING WINDOW BENCHMARK")
    print("="*60)
    
    # Test parameters
    n_values = 100000
    window_size = 1000
    
    print(f"Processing {n_values} values with window size {window_size}")
    print("-" * 55)
    
    # Generate test data
    np.random.seed(42)
    values = np.random.randn(n_values)
    
    # Naive approach (storing all data)
    print("Naive approach (store all data):")
    naive_data = []
    naive_means = []
    naive_stds = []
    
    with timer("Naive Rolling Statistics"):
        for i, value in enumerate(values):
            naive_data.append(value)
            if len(naive_data) > window_size:
                naive_data.pop(0)
            
            if len(naive_data) > 0:
                naive_means.append(np.mean(naive_data))
                naive_stds.append(np.std(naive_data))
    
    # Rolling window approach
    print("\nRolling window approach:")
    rolling_window = RollingWindow(window_size)
    rolling_means = []
    rolling_stds = []
    
    with timer("Rolling Window Statistics"):
        for value in values:
            rolling_window.update(value)
            rolling_means.append(rolling_window.mean)
            rolling_stds.append(rolling_window.std)
    
    # Compare results
    mean_diff = np.mean(np.abs(np.array(naive_means) - np.array(rolling_means)))
    std_diff = np.mean(np.abs(np.array(naive_stds) - np.array(rolling_stds)))
    
    print(f"Average difference in means: {mean_diff:.10f}")
    print(f"Average difference in stds: {std_diff:.10f}")


def benchmark_lru_cache():
    """Benchmark LRU cache performance."""
    print("\n" + "="*60)
    print("LRU CACHE BENCHMARK")
    print("="*60)
    
    # Test parameters
    cache_size = 1000
    n_operations = 100000
    
    print(f"Cache size: {cache_size}, Operations: {n_operations}")
    print("-" * 45)
    
    # Create cache
    cache = LRUCache(maxsize=cache_size)
    
    # Generate test keys (with some repetition)
    np.random.seed(42)
    keys = np.random.randint(0, cache_size * 2, n_operations)
    
    # Fill cache and measure performance
    hits = 0
    misses = 0
    
    with timer("LRU Cache Operations"):
        for i, key in enumerate(keys):
            # Try to get value
            value = cache.get(key)
            
            if value is None:
                # Cache miss - compute and store value
                computed_value = key ** 2  # Simulate computation
                cache.put(key, computed_value)
                misses += 1
            else:
                # Cache hit
                hits += 1
    
    hit_rate = hits / (hits + misses) * 100
    print(f"Cache hits: {hits:,}")
    print(f"Cache misses: {misses:,}")
    print(f"Hit rate: {hit_rate:.1f}%")
    print(f"Final cache size: {len(cache)}")


def benchmark_stream_processor():
    """Benchmark stream processor with chunking."""
    print("\n" + "="*60)
    print("STREAM PROCESSOR BENCHMARK")
    print("="*60)
    
    # Test parameters
    n_items = 100000
    chunk_size = 1000
    
    print(f"Processing {n_items} items with chunk size {chunk_size}")
    print("-" * 52)
    
    # Generate test data
    np.random.seed(42)
    data = np.random.randn(n_items).tolist()
    
    # Direct processing
    print("Direct processing:")
    with timer("Direct Processing"):
        direct_results = [x ** 2 for x in data]
    
    # Stream processor
    print("\nStream processor:")
    processor = TestStreamProcessor(chunk_size=chunk_size)
    stream_results = []
    
    with timer("Stream Processing"):
        for item in data:
            result = processor.add_item(item)
            if result:
                stream_results.extend(result)
        
        # Process remaining items
        final_result = processor.flush()
        if final_result:
            stream_results.extend(final_result)
    
    print(f"Direct results: {len(direct_results)}")
    print(f"Stream results: {len(stream_results)}")
    print(f"Processed chunks: {processor.processed_count // chunk_size}")


if HAS_PANDAS:
    def benchmark_dataframe_chunking():
        """Benchmark DataFrame chunking for memory efficiency."""
        print("\n" + "="*60)
        print("DATAFRAME CHUNKING BENCHMARK")  
        print("="*60)
        
        # Create large DataFrame
        n_rows = 1000000
        n_cols = 10
        
        print(f"Creating DataFrame with {n_rows:,} rows and {n_cols} columns")
        
        np.random.seed(42)
        df = pd.DataFrame(
            np.random.randn(n_rows, n_cols),
            columns=[f'col_{i}' for i in range(n_cols)]
        )
        
        monitor = MemoryMonitor()
        initial_memory = monitor.get_memory_info()['process_rss_mb']
        
        print(f"Initial memory: {initial_memory:.2f} MB")
        
        # Process entire DataFrame at once
        print("\nProcessing entire DataFrame:")
        with timer("Entire DataFrame Processing"):
            result_full = df.apply(lambda x: x ** 2)
        
        full_memory = monitor.get_memory_info()['process_rss_mb']
        full_usage = full_memory - initial_memory
        
        print(f"Full processing memory: {full_memory:.2f} MB ({full_usage:.2f} MB used)")
        
        del result_full
        gc.collect()
        
        # Process with chunking
        print(f"\nProcessing with chunking (chunk size: 10,000):")
        chunker = DataFrameChunker(chunk_size=10000)
        
        def square_chunk(chunk):
            return chunk ** 2
        
        def combine_chunks(chunks):
            return pd.concat(chunks, ignore_index=True)
        
        with timer("Chunked DataFrame Processing"):
            result_chunked = chunker.process_chunked(
                df, 
                square_chunk, 
                combine_chunks
            )
        
        chunked_memory = monitor.get_memory_info()['process_rss_mb']
        chunked_usage = chunked_memory - initial_memory
        
        print(f"Chunked processing memory: {chunked_memory:.2f} MB ({chunked_usage:.2f} MB used)")
        print(f"Memory savings: {full_usage - chunked_usage:.2f} MB")


def benchmark_memory_mapped_array():
    """Benchmark memory-mapped arrays for large datasets."""
    print("\n" + "="*60)
    print("MEMORY-MAPPED ARRAY BENCHMARK")
    print("="*60)
    
    # Test parameters
    array_shape = (100000, 50)  # 50M elements
    
    print(f"Creating array with shape {array_shape}")
    print(f"Array size: {np.prod(array_shape) * 8 / 1024 / 1024:.2f} MB")
    
    monitor = MemoryMonitor()
    initial_memory = monitor.get_memory_info()['process_rss_mb']
    
    # Regular numpy array
    print("\nRegular NumPy array:")
    with timer("NumPy Array Creation"):
        regular_array = np.random.randn(*array_shape)
    
    regular_memory = monitor.get_memory_info()['process_rss_mb']
    regular_usage = regular_memory - initial_memory
    
    print(f"Regular array memory: {regular_memory:.2f} MB ({regular_usage:.2f} MB used)")
    
    # Memory-mapped array
    print(f"\nMemory-mapped array:")
    with tempfile.NamedTemporaryFile() as tmp_file:
        with timer("Memory-Mapped Array Creation"):
            with MemoryMappedArray(
                tmp_file.name, 
                array_shape, 
                dtype=np.float64
            ) as mmap_array:
                # Fill with random data
                mmap_array.array[:] = np.random.randn(*array_shape)
                mmap_array.flush()
        
        mmap_memory = monitor.get_memory_info()['process_rss_mb']
        mmap_usage = mmap_memory - regular_memory
        
        print(f"Memory-mapped array memory: {mmap_memory:.2f} MB ({mmap_usage:.2f} MB additional)")
        
        # Access patterns
        print(f"\nAccess pattern benchmark:")
        with MemoryMappedArray(
            tmp_file.name, 
            array_shape, 
            mode='r'
        ) as mmap_array:
            
            with timer("Sequential Access"):
                total = 0
                for i in range(0, array_shape[0], 1000):
                    total += np.sum(mmap_array.array[i:i+100])
            
            with timer("Random Access"):
                indices = np.random.randint(0, array_shape[0], 1000)
                total = 0
                for idx in indices:
                    total += np.sum(mmap_array.array[idx])


def benchmark_memory_monitoring():
    """Benchmark memory monitoring and limits."""
    print("\n" + "="*60)
    print("MEMORY MONITORING BENCHMARK")
    print("="*60)
    
    print("Initial memory report:")
    print_memory_report()
    
    # Test memory limit context
    print(f"\nTesting memory limit context (50 MB limit):")
    
    try:
        with memory_limit_context(50.0) as monitor:
            # Gradually allocate memory
            arrays = []
            for i in range(10):
                # Allocate 5MB array
                arr = np.zeros((640000,), dtype=np.float64)  # ~5MB
                arrays.append(arr)
                
                current_memory = monitor.get_memory_info()['process_rss_mb']
                print(f"  Allocated array {i+1}, Memory: {current_memory:.2f} MB")
                
                time.sleep(0.1)  # Small delay
    
    except Exception as e:
        print(f"Memory limit exceeded: {e}")
    
    print(f"\nFinal memory report:")
    print_memory_report()


def run_comprehensive_memory_benchmark():
    """Run comprehensive memory optimization benchmarks."""
    print("="*80)
    print("COMPREHENSIVE MEMORY OPTIMIZATION BENCHMARK")
    print("="*80)
    
    # Clear any existing caches
    clear_memory_caches()
    
    try:
        benchmark_circular_buffer()
    except Exception as e:
        print(f"Circular buffer benchmark failed: {e}")
    
    try:
        benchmark_memory_pool()
    except Exception as e:
        print(f"Memory pool benchmark failed: {e}")
    
    try:
        benchmark_rolling_window()
    except Exception as e:
        print(f"Rolling window benchmark failed: {e}")
    
    try:
        benchmark_lru_cache()
    except Exception as e:
        print(f"LRU cache benchmark failed: {e}")
    
    try:
        benchmark_stream_processor()
    except Exception as e:
        print(f"Stream processor benchmark failed: {e}")
    
    if HAS_PANDAS:
        try:
            benchmark_dataframe_chunking()
        except Exception as e:
            print(f"DataFrame chunking benchmark failed: {e}")
    
    try:
        benchmark_memory_mapped_array()
    except Exception as e:
        print(f"Memory-mapped array benchmark failed: {e}")
    
    try:
        benchmark_memory_monitoring()
    except Exception as e:
        print(f"Memory monitoring benchmark failed: {e}")
    
    print("\n" + "="*80)
    print("MEMORY BENCHMARK COMPLETE")
    print("="*80)


if __name__ == "__main__":
    run_comprehensive_memory_benchmark()