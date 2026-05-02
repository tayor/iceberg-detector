"""Parallel processing utilities for the iceberg detector.

This module provides multiprocessing and threading utilities for parallelizing
computationally intensive tasks in the iceberg detection system, including
feature engineering, data processing, and model inference.
"""

import concurrent.futures
import functools
import multiprocessing as mp
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, TypeVar, Union

import numpy as np

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False


T = TypeVar('T')
R = TypeVar('R')


class ParallelError(Exception):
    """Base exception for parallel processing errors."""
    pass


@dataclass
class TaskResult:
    """Result of a parallel task execution."""
    task_id: Optional[str] = None
    result: Any = None
    error: Optional[Exception] = None
    execution_time: float = 0.0
    worker_id: Optional[str] = None


@dataclass
class ParallelConfig:
    """Configuration for parallel processing."""
    n_workers: Optional[int] = None
    use_processes: bool = True
    chunk_size: int = 1000
    timeout: Optional[float] = None
    backend: str = 'loky'  # For joblib
    prefer: str = 'processes'  # For joblib
    batch_size: int = 1
    max_tasks_per_worker: Optional[int] = None
    
    def __post_init__(self):
        """Set default number of workers."""
        if self.n_workers is None:
            self.n_workers = mp.cpu_count()


class WorkerPool:
    """Generic worker pool for parallel task execution."""
    
    def __init__(self, config: ParallelConfig):
        """Initialize worker pool.
        
        Args:
            config: Parallel processing configuration
        """
        self.config = config
        self._executor: Optional[Union[ProcessPoolExecutor, ThreadPoolExecutor]] = None
        self._tasks: Dict[str, concurrent.futures.Future] = {}
        self._task_counter = 0
        self._lock = threading.Lock()
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.shutdown()
    
    def start(self) -> None:
        """Start worker pool."""
        if self._executor is not None:
            return
        
        executor_kwargs = {
            'max_workers': self.config.n_workers
        }
        
        if self.config.use_processes:
            self._executor = ProcessPoolExecutor(**executor_kwargs)
        else:
            self._executor = ThreadPoolExecutor(**executor_kwargs)
    
    def submit(
        self,
        func: Callable,
        *args,
        task_id: Optional[str] = None,
        **kwargs
    ) -> str:
        """Submit task for execution.
        
        Args:
            func: Function to execute
            *args: Positional arguments
            task_id: Optional task identifier
            **kwargs: Keyword arguments
        
        Returns:
            Task ID
        """
        if self._executor is None:
            raise ParallelError("Worker pool not started")
        
        with self._lock:
            if task_id is None:
                task_id = f"task_{self._task_counter}"
                self._task_counter += 1
        
        future = self._executor.submit(func, *args, **kwargs)
        self._tasks[task_id] = future
        
        return task_id
    
    def get_result(self, task_id: str, timeout: Optional[float] = None) -> TaskResult:
        """Get result of a submitted task.
        
        Args:
            task_id: Task identifier
            timeout: Timeout in seconds
        
        Returns:
            Task result
        """
        if task_id not in self._tasks:
            raise ParallelError(f"Task {task_id} not found")
        
        future = self._tasks[task_id]
        start_time = time.time()
        
        try:
            result = future.result(timeout=timeout)
            execution_time = time.time() - start_time
            
            return TaskResult(
                task_id=task_id,
                result=result,
                execution_time=execution_time
            )
        
        except Exception as e:
            execution_time = time.time() - start_time
            return TaskResult(
                task_id=task_id,
                error=e,
                execution_time=execution_time
            )
        
        finally:
            # Clean up completed task
            with self._lock:
                if task_id in self._tasks:
                    del self._tasks[task_id]
    
    def wait_for_all(self, timeout: Optional[float] = None) -> List[TaskResult]:
        """Wait for all submitted tasks to complete.
        
        Args:
            timeout: Timeout in seconds
        
        Returns:
            List of task results
        """
        results = []
        
        for task_id in list(self._tasks.keys()):
            result = self.get_result(task_id, timeout)
            results.append(result)
        
        return results
    
    def map(
        self,
        func: Callable[[T], R],
        iterable: List[T],
        chunk_size: Optional[int] = None
    ) -> List[R]:
        """Map function over iterable in parallel.
        
        Args:
            func: Function to apply
            iterable: Iterable to process
            chunk_size: Size of chunks to process
        
        Returns:
            List of results
        """
        if self._executor is None:
            raise ParallelError("Worker pool not started")
        
        chunk_size = chunk_size or self.config.chunk_size
        
        # Submit all chunks
        futures = []
        for i in range(0, len(iterable), chunk_size):
            chunk = iterable[i:i + chunk_size]
            future = self._executor.submit(self._map_chunk, func, chunk)
            futures.append(future)
        
        # Collect results
        results = []
        for future in as_completed(futures):
            chunk_results = future.result()
            results.extend(chunk_results)
        
        return results
    
    @staticmethod
    def _map_chunk(func: Callable[[T], R], chunk: List[T]) -> List[R]:
        """Apply function to a chunk of data.
        
        Args:
            func: Function to apply
            chunk: Chunk of data
        
        Returns:
            List of results
        """
        return [func(item) for item in chunk]
    
    def shutdown(self, wait: bool = True) -> None:
        """Shutdown worker pool.
        
        Args:
            wait: Whether to wait for running tasks to complete
        """
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
            self._executor = None
        
        with self._lock:
            self._tasks.clear()


class ParallelFeatureEngineer:
    """Parallel feature engineering for large datasets."""
    
    def __init__(self, config: ParallelConfig):
        """Initialize parallel feature engineer.
        
        Args:
            config: Parallel processing configuration
        """
        self.config = config
    
    def compute_features_parallel(
        self,
        data: np.ndarray,
        feature_functions: List[Callable[[np.ndarray], np.ndarray]],
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, np.ndarray]:
        """Compute multiple features in parallel.
        
        Args:
            data: Input data array
            feature_functions: List of feature computation functions
            feature_names: Optional names for features
        
        Returns:
            Dictionary mapping feature names to computed features
        """
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(feature_functions))]
        
        with WorkerPool(self.config) as pool:
            # Submit feature computation tasks
            task_ids = []
            for i, func in enumerate(feature_functions):
                task_id = pool.submit(func, data, task_id=f"feature_{i}")
                task_ids.append(task_id)
            
            # Collect results
            features = {}
            for i, task_id in enumerate(task_ids):
                result = pool.get_result(task_id)
                if result.error:
                    raise result.error
                features[feature_names[i]] = result.result
        
        return features
    
    def rolling_features_parallel(
        self,
        data: np.ndarray,
        window_sizes: List[int],
        feature_func: Callable[[np.ndarray, int], np.ndarray]
    ) -> Dict[str, np.ndarray]:
        """Compute rolling features for multiple window sizes in parallel.
        
        Args:
            data: Input data array
            window_sizes: List of window sizes
            feature_func: Function that computes rolling feature
        
        Returns:
            Dictionary mapping window sizes to computed features
        """
        with WorkerPool(self.config) as pool:
            # Submit rolling feature tasks
            task_ids = []
            for window_size in window_sizes:
                task_id = pool.submit(
                    feature_func,
                    data,
                    window_size,
                    task_id=f"rolling_{window_size}"
                )
                task_ids.append(task_id)
            
            # Collect results
            features = {}
            for i, task_id in enumerate(task_ids):
                result = pool.get_result(task_id)
                if result.error:
                    raise result.error
                window_size = window_sizes[i]
                features[f"rolling_{window_size}"] = result.result
        
        return features


class ParallelDataProcessor:
    """Parallel processor for large datasets."""
    
    def __init__(self, config: ParallelConfig):
        """Initialize parallel data processor.
        
        Args:
            config: Parallel processing configuration
        """
        self.config = config
    
    def process_chunks(
        self,
        data: Union[np.ndarray, List[Any]],
        process_func: Callable[[Any], Any],
        combine_func: Optional[Callable[[List[Any]], Any]] = None
    ) -> Any:
        """Process data in parallel chunks.
        
        Args:
            data: Input data
            process_func: Function to apply to each chunk
            combine_func: Function to combine chunk results
        
        Returns:
            Processed result
        """
        # Split data into chunks
        chunks = self._create_chunks(data)
        
        with WorkerPool(self.config) as pool:
            # Submit chunk processing tasks
            task_ids = []
            for i, chunk in enumerate(chunks):
                task_id = pool.submit(
                    process_func,
                    chunk,
                    task_id=f"chunk_{i}"
                )
                task_ids.append(task_id)
            
            # Collect results
            chunk_results = []
            for task_id in task_ids:
                result = pool.get_result(task_id)
                if result.error:
                    raise result.error
                chunk_results.append(result.result)
        
        # Combine results
        if combine_func:
            return combine_func(chunk_results)
        
        return chunk_results
    
    def _create_chunks(self, data: Union[np.ndarray, List[Any]]) -> List[Any]:
        """Split data into chunks for parallel processing.
        
        Args:
            data: Input data
        
        Returns:
            List of data chunks
        """
        chunk_size = self.config.chunk_size
        
        if isinstance(data, np.ndarray):
            return [
                data[i:i + chunk_size]
                for i in range(0, len(data), chunk_size)
            ]
        elif isinstance(data, list):
            return [
                data[i:i + chunk_size]
                for i in range(0, len(data), chunk_size)
            ]
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")


class AsyncTaskQueue:
    """Asynchronous task queue with parallel workers."""
    
    def __init__(self, config: ParallelConfig, max_queue_size: int = 10000):
        """Initialize async task queue.
        
        Args:
            config: Parallel processing configuration
            max_queue_size: Maximum queue size
        """
        self.config = config
        self.max_queue_size = max_queue_size
        self._task_queue: queue.Queue = queue.Queue(maxsize=max_queue_size)
        self._result_queue: queue.Queue = queue.Queue()
        self._workers: List[threading.Thread] = []
        self._stop_event = threading.Event()
        self._running = False
    
    def start(self) -> None:
        """Start worker threads."""
        if self._running:
            return
        
        self._running = True
        self._stop_event.clear()
        
        # Start worker threads
        for i in range(self.config.n_workers):
            worker = threading.Thread(
                target=self._worker_loop,
                name=f"AsyncWorker-{i}",
                daemon=True
            )
            worker.start()
            self._workers.append(worker)
    
    def stop(self) -> None:
        """Stop worker threads."""
        if not self._running:
            return
        
        self._running = False
        self._stop_event.set()
        
        # Wait for workers to finish
        for worker in self._workers:
            worker.join(timeout=1.0)
        
        self._workers.clear()
    
    def submit_task(
        self,
        func: Callable,
        *args,
        task_id: Optional[str] = None,
        **kwargs
    ) -> bool:
        """Submit task to queue.
        
        Args:
            func: Function to execute
            *args: Positional arguments
            task_id: Optional task identifier
            **kwargs: Keyword arguments
        
        Returns:
            True if task was queued, False if queue is full
        """
        task = {
            'func': func,
            'args': args,
            'kwargs': kwargs,
            'task_id': task_id or f"task_{time.time()}",
            'submit_time': time.time()
        }
        
        try:
            self._task_queue.put_nowait(task)
            return True
        except queue.Full:
            return False
    
    def get_result(self, timeout: Optional[float] = None) -> Optional[TaskResult]:
        """Get next available result.
        
        Args:
            timeout: Timeout in seconds
        
        Returns:
            Task result or None if no result available
        """
        try:
            return self._result_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_all_results(self) -> List[TaskResult]:
        """Get all available results.
        
        Returns:
            List of task results
        """
        results = []
        while True:
            try:
                result = self._result_queue.get_nowait()
                results.append(result)
            except queue.Empty:
                break
        
        return results
    
    def _worker_loop(self) -> None:
        """Main worker loop."""
        while not self._stop_event.is_set():
            try:
                # Get task from queue
                task = self._task_queue.get(timeout=1.0)
                if task is None:
                    continue
                
                # Execute task
                start_time = time.time()
                try:
                    result = task['func'](*task['args'], **task['kwargs'])
                    execution_time = time.time() - start_time
                    
                    task_result = TaskResult(
                        task_id=task['task_id'],
                        result=result,
                        execution_time=execution_time,
                        worker_id=threading.current_thread().name
                    )
                
                except Exception as e:
                    execution_time = time.time() - start_time
                    task_result = TaskResult(
                        task_id=task['task_id'],
                        error=e,
                        execution_time=execution_time,
                        worker_id=threading.current_thread().name
                    )
                
                # Put result in result queue
                self._result_queue.put(task_result)
                self._task_queue.task_done()
            
            except queue.Empty:
                continue
            except Exception as e:
                # Log error but keep worker running
                print(f"Worker error: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


# Decorator for parallel execution
def parallel_map(
    n_workers: Optional[int] = None,
    use_processes: bool = True,
    chunk_size: int = 1000
):
    """Decorator to parallelize function mapping over iterables.
    
    Args:
        n_workers: Number of workers
        use_processes: Whether to use processes (vs threads)
        chunk_size: Size of chunks for processing
    
    Returns:
        Decorated function
    """
    def decorator(func: Callable[[T], R]) -> Callable[[List[T]], List[R]]:
        @functools.wraps(func)
        def wrapper(iterable: List[T]) -> List[R]:
            config = ParallelConfig(
                n_workers=n_workers,
                use_processes=use_processes,
                chunk_size=chunk_size
            )
            
            with WorkerPool(config) as pool:
                return pool.map(func, iterable)
        
        return wrapper
    
    return decorator


# Joblib integration (if available)
if HAS_JOBLIB:
    def joblib_parallel(
        func: Callable,
        iterable: List[Any],
        n_jobs: Optional[int] = None,
        backend: str = 'loky',
        prefer: str = 'processes',
        batch_size: int = 1,
        **kwargs
    ) -> List[Any]:
        """Execute function in parallel using joblib.
        
        Args:
            func: Function to execute
            iterable: Iterable to process
            n_jobs: Number of parallel jobs
            backend: Joblib backend
            prefer: Preference for threads vs processes
            batch_size: Batch size for processing
            **kwargs: Additional joblib arguments
        
        Returns:
            List of results
        """
        from joblib import Parallel, delayed
        
        parallel = Parallel(
            n_jobs=n_jobs or -1,
            backend=backend,
            prefer=prefer,
            batch_size=batch_size,
            **kwargs
        )
        
        return parallel(delayed(func)(item) for item in iterable)
else:
    def joblib_parallel(*args, **kwargs):
        """Placeholder function when joblib is not available."""
        raise ImportError("joblib is not installed. Install with: pip install joblib")


@contextmanager
def parallel_context(config: ParallelConfig):
    """Context manager for parallel processing.
    
    Args:
        config: Parallel processing configuration
    
    Yields:
        Worker pool for parallel execution
    """
    with WorkerPool(config) as pool:
        yield pool


def get_optimal_workers() -> int:
    """Get optimal number of workers for current system.
    
    Returns:
        Recommended number of workers
    """
    cpu_count = mp.cpu_count()
    
    # Leave one CPU for the main process
    if cpu_count > 1:
        return cpu_count - 1
    
    return 1


def benchmark_parallel_performance(
    func: Callable,
    data: List[Any],
    worker_counts: Optional[List[int]] = None,
    use_processes: bool = True,
    iterations: int = 3
) -> Dict[int, float]:
    """Benchmark parallel performance with different worker counts.
    
    Args:
        func: Function to benchmark
        data: Test data
        worker_counts: List of worker counts to test
        use_processes: Whether to use processes
        iterations: Number of iterations per test
    
    Returns:
        Dictionary mapping worker count to average execution time
    """
    if worker_counts is None:
        max_workers = mp.cpu_count()
        worker_counts = list(range(1, max_workers + 1))
    
    results = {}
    
    for n_workers in worker_counts:
        times = []
        
        for _ in range(iterations):
            config = ParallelConfig(
                n_workers=n_workers,
                use_processes=use_processes
            )
            
            start_time = time.time()
            with WorkerPool(config) as pool:
                pool.map(func, data)
            end_time = time.time()
            
            times.append(end_time - start_time)
        
        results[n_workers] = sum(times) / len(times)
    
    return results


def print_parallel_benchmark(benchmark_results: Dict[int, float]) -> None:
    """Print parallel benchmark results.
    
    Args:
        benchmark_results: Results from benchmark_parallel_performance
    """
    print("Parallel Processing Benchmark Results")
    print("=" * 40)
    print(f"{'Workers':<10} {'Time (s)':<12} {'Speedup':<10}")
    print("-" * 40)
    
    # Calculate baseline (single worker)
    baseline_time = benchmark_results.get(1, 0)
    
    for workers, avg_time in sorted(benchmark_results.items()):
        speedup = baseline_time / avg_time if avg_time > 0 else 0
        print(f"{workers:<10} {avg_time:<12.4f} {speedup:<10.2f}x")


# Example parallel functions for common tasks
def parallel_array_operation(
    arrays: List[np.ndarray],
    operation: Callable[[np.ndarray], np.ndarray],
    n_workers: Optional[int] = None
) -> List[np.ndarray]:
    """Apply operation to multiple arrays in parallel.
    
    Args:
        arrays: List of numpy arrays
        operation: Operation to apply to each array
        n_workers: Number of workers
    
    Returns:
        List of processed arrays
    """
    config = ParallelConfig(n_workers=n_workers)
    
    with WorkerPool(config) as pool:
        return pool.map(operation, arrays)


def parallel_feature_calculation(
    data: np.ndarray,
    feature_funcs: List[Callable[[np.ndarray], float]],
    n_workers: Optional[int] = None
) -> List[float]:
    """Calculate multiple features in parallel.
    
    Args:
        data: Input data array
        feature_funcs: List of feature calculation functions
        n_workers: Number of workers
    
    Returns:
        List of calculated features
    """
    config = ParallelConfig(n_workers=n_workers)
    
    with WorkerPool(config) as pool:
        results = []
        for func in feature_funcs:
            task_id = pool.submit(func, data)
            result = pool.get_result(task_id)
            if result.error:
                raise result.error
            results.append(result.result)
    
    return results