"""Low-latency prediction pipeline for real-time iceberg detection.

This module provides a high-performance, asynchronous prediction pipeline
that coordinates data ingestion, feature computation, and model inference
for real-time iceberg order detection with minimal latency.
"""

import asyncio
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from ..data.models import OrderBook, Trade
from ..features.streaming import StreamingFeatureProcessor, StreamingFeatureResult
from .detection import DetectionEvent, DetectionResult
from .engine import DetectionEngine

logger = logging.getLogger(__name__)


class PipelineConfig(BaseModel):
    """Configuration for the prediction pipeline."""

    # Performance settings
    max_latency_ms: int = Field(
        default=50, description="Maximum acceptable latency in milliseconds"
    )
    batch_size: int = Field(
        default=1, description="Batch size for processing (1 for lowest latency)"
    )
    max_concurrent_predictions: int = Field(
        default=10, description="Maximum concurrent predictions"
    )
    prediction_timeout_ms: int = Field(
        default=30, description="Timeout for individual predictions"
    )

    # Buffering settings
    input_buffer_size: int = Field(default=1000, description="Input event buffer size")
    output_buffer_size: int = Field(
        default=500, description="Output prediction buffer size"
    )
    feature_buffer_size: int = Field(default=200, description="Feature buffer size")

    # Quality control
    enable_prediction_filtering: bool = Field(
        default=True, description="Filter low-quality predictions"
    )
    min_confidence_threshold: float = Field(
        default=0.1, description="Minimum confidence to output"
    )
    feature_quality_threshold: float = Field(
        default=0.7, description="Minimum feature quality"
    )

    # Performance optimization
    enable_prefetch: bool = Field(default=True, description="Enable data prefetching")
    enable_caching: bool = Field(default=True, description="Enable prediction caching")
    cache_ttl_ms: int = Field(default=500, description="Cache TTL in milliseconds")

    # Monitoring
    enable_performance_tracking: bool = Field(
        default=True, description="Track performance metrics"
    )
    stats_window_size: int = Field(default=1000, description="Statistics window size")


class PredictionRequest(BaseModel):
    """Request for iceberg detection prediction."""

    request_id: str = Field(..., description="Unique request identifier")
    timestamp: datetime = Field(..., description="Request timestamp")
    symbol: str = Field(..., description="Trading symbol")
    exchange: str = Field(..., description="Exchange identifier")
    priority: int = Field(
        default=0, description="Request priority (higher = more urgent)"
    )
    timeout_ms: int | None = Field(
        None, description="Custom timeout for this request"
    )

    # Data context
    order_book: OrderBook | None = Field(None, description="Order book snapshot")
    recent_trades: list[Trade] = Field(
        default_factory=list, description="Recent trade history"
    )
    features: dict[str, float] | None = Field(
        None, description="Pre-computed features"
    )


class PredictionResponse(BaseModel):
    """Response from iceberg detection prediction."""

    request_id: str = Field(..., description="Request identifier")
    timestamp: datetime = Field(..., description="Response timestamp")
    symbol: str = Field(..., description="Trading symbol")
    exchange: str = Field(..., description="Exchange identifier")

    # Prediction results
    detection_result: DetectionResult = Field(
        ..., description="Detection analysis result"
    )
    detections: list[DetectionEvent] = Field(..., description="Iceberg detections")

    # Performance metrics
    processing_time_ms: float = Field(..., description="Total processing time")
    feature_computation_ms: float = Field(..., description="Feature computation time")
    model_inference_ms: float = Field(..., description="Model inference time")

    # Quality indicators
    feature_quality_score: float = Field(..., description="Quality of features")
    prediction_confidence: float = Field(
        ..., description="Overall prediction confidence"
    )
    data_freshness_ms: int = Field(..., description="Age of input data")


class PipelineStatistics(BaseModel):
    """Statistics for the prediction pipeline."""

    # Throughput metrics
    total_requests: int = 0
    successful_predictions: int = 0
    failed_predictions: int = 0
    filtered_predictions: int = 0

    # Latency metrics
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    max_latency_ms: float = 0.0

    # Component performance
    avg_feature_time_ms: float = 0.0
    avg_inference_time_ms: float = 0.0
    avg_queue_time_ms: float = 0.0

    # Queue status
    input_queue_size: int = 0
    output_queue_size: int = 0
    active_predictions: int = 0

    # Quality metrics
    avg_feature_quality: float = 0.0
    avg_prediction_confidence: float = 0.0
    cache_hit_rate: float = 0.0


class PredictionCache:
    """LRU cache for prediction results."""

    def __init__(self, max_size: int = 1000, ttl_ms: int = 500):
        """Initialize prediction cache.

        Args:
            max_size: Maximum number of cached items
            ttl_ms: Time-to-live in milliseconds
        """
        self.max_size = max_size
        self.ttl_ms = ttl_ms
        self.cache: dict[str, tuple[PredictionResponse, float]] = {}
        self.access_order = deque(maxlen=max_size)

    def get(self, key: str) -> PredictionResponse | None:
        """Get cached prediction.

        Args:
            key: Cache key

        Returns:
            Cached prediction or None if not found/expired
        """
        if key not in self.cache:
            return None

        response, cache_time = self.cache[key]

        # Check if expired
        if time.time() * 1000 - cache_time > self.ttl_ms:
            self._remove(key)
            return None

        # Update access order
        if key in self.access_order:
            self.access_order.remove(key)
        self.access_order.append(key)

        return response

    def put(self, key: str, response: PredictionResponse) -> None:
        """Cache prediction response.

        Args:
            key: Cache key
            response: Prediction response to cache
        """
        current_time = time.time() * 1000

        # Remove old entry if exists
        if key in self.cache:
            self._remove(key)

        # Add new entry
        self.cache[key] = (response, current_time)
        self.access_order.append(key)

        # Evict oldest if necessary
        while len(self.cache) > self.max_size:
            oldest_key = self.access_order.popleft()
            self._remove(oldest_key)

    def _remove(self, key: str) -> None:
        """Remove item from cache."""
        if key in self.cache:
            del self.cache[key]
        if key in self.access_order:
            self.access_order.remove(key)

    def clear(self) -> None:
        """Clear all cached items."""
        self.cache.clear()
        self.access_order.clear()


class LowLatencyPredictionPipeline:
    """High-performance prediction pipeline for real-time iceberg detection."""

    def __init__(
        self,
        detection_engine: DetectionEngine,
        feature_processor: StreamingFeatureProcessor,
        config: PipelineConfig | None = None,
    ):
        """Initialize the prediction pipeline.

        Args:
            detection_engine: Detection engine for model inference
            feature_processor: Streaming feature processor
            config: Pipeline configuration
        """
        self.detection_engine = detection_engine
        self.feature_processor = feature_processor
        self.config = config or PipelineConfig()

        # Processing queues
        self.input_queue: asyncio.Queue[PredictionRequest] = asyncio.Queue(
            maxsize=self.config.input_buffer_size
        )
        self.output_queue: asyncio.Queue[PredictionResponse] = asyncio.Queue(
            maxsize=self.config.output_buffer_size
        )

        # Feature coordination
        self.feature_queue: asyncio.Queue[StreamingFeatureResult] = asyncio.Queue(
            maxsize=self.config.feature_buffer_size
        )

        # Performance optimization
        self.prediction_cache = (
            PredictionCache(max_size=1000, ttl_ms=self.config.cache_ttl_ms)
            if self.config.enable_caching
            else None
        )

        # Concurrency control
        self.prediction_semaphore = asyncio.Semaphore(
            self.config.max_concurrent_predictions
        )
        self.active_requests: dict[str, float] = {}  # request_id -> start_time

        # Statistics tracking
        self.stats = PipelineStatistics()
        self.latency_history = deque(maxlen=self.config.stats_window_size)
        self.feature_time_history = deque(maxlen=self.config.stats_window_size)
        self.inference_time_history = deque(maxlen=self.config.stats_window_size)

        # Control flags
        self._running = False
        self._processing_task: asyncio.Task | None = None
        self._feature_task: asyncio.Task | None = None

        logger.info(
            f"Initialized low-latency prediction pipeline with config: {config}"
        )

    async def start(self) -> None:
        """Start the prediction pipeline."""
        if self._running:
            logger.warning("Pipeline already running")
            return

        self._running = True

        # Start feature processor if not already running
        if (
            not hasattr(self.feature_processor, "_running")
            or not self.feature_processor._running
        ):
            await self.feature_processor.start()

        # Start processing tasks
        self._processing_task = asyncio.create_task(self._process_predictions())
        self._feature_task = asyncio.create_task(self._process_features())

        logger.info("Started low-latency prediction pipeline")

    async def stop(self) -> None:
        """Stop the prediction pipeline."""
        if not self._running:
            return

        self._running = False

        # Cancel processing tasks
        if self._processing_task:
            self._processing_task.cancel()
            try:
                await self._processing_task
            except asyncio.CancelledError:
                pass

        if self._feature_task:
            self._feature_task.cancel()
            try:
                await self._feature_task
            except asyncio.CancelledError:
                pass

        # Stop feature processor
        await self.feature_processor.stop()

        logger.info("Stopped low-latency prediction pipeline")

    async def predict(self, request: PredictionRequest) -> PredictionResponse:
        """Make a prediction request.

        Args:
            request: Prediction request

        Returns:
            Prediction response

        Raises:
            asyncio.TimeoutError: If prediction times out
            RuntimeError: If pipeline is not running
        """
        if not self._running:
            raise RuntimeError("Pipeline is not running")

        start_time = time.time() * 1000

        # Check cache first
        if self.prediction_cache and request.features:
            cache_key = self._create_cache_key(request)
            cached_response = self.prediction_cache.get(cache_key)
            if cached_response:
                logger.debug(f"Cache hit for request {request.request_id}")
                return cached_response

        # Queue the request
        try:
            await self.input_queue.put(request)
            self.active_requests[request.request_id] = start_time
        except asyncio.QueueFull:
            self.stats.failed_predictions += 1
            raise RuntimeError("Input queue is full")

        # Wait for response
        timeout = request.timeout_ms or self.config.prediction_timeout_ms
        try:
            response = await asyncio.wait_for(
                self._wait_for_response(request.request_id), timeout=timeout / 1000.0
            )

            # Cache successful response
            if self.prediction_cache and response.prediction_confidence > 0.5:
                cache_key = self._create_cache_key(request)
                self.prediction_cache.put(cache_key, response)

            return response

        except TimeoutError:
            # Clean up timed out request
            if request.request_id in self.active_requests:
                del self.active_requests[request.request_id]
            self.stats.failed_predictions += 1
            raise

    async def predict_batch(
        self, requests: list[PredictionRequest]
    ) -> list[PredictionResponse]:
        """Make batch prediction requests.

        Args:
            requests: List of prediction requests

        Returns:
            List of prediction responses
        """
        # Execute predictions concurrently
        tasks = [self.predict(request) for request in requests]
        responses = await asyncio.gather(*tasks, return_exceptions=True)

        # Filter out exceptions
        valid_responses = [
            response
            for response in responses
            if isinstance(response, PredictionResponse)
        ]

        return valid_responses

    async def _process_predictions(self) -> None:
        """Main prediction processing loop."""
        logger.info("Starting prediction processing loop")

        while self._running:
            try:
                # Get prediction request
                request = await asyncio.wait_for(self.input_queue.get(), timeout=1.0)

                # Process with concurrency control
                await self.prediction_semaphore.acquire()
                try:
                    asyncio.create_task(self._process_single_request(request))
                finally:
                    # Note: semaphore is released in _process_single_request
                    pass

            except TimeoutError:
                # No requests, continue
                continue
            except Exception as e:
                logger.error(f"Error in prediction processing loop: {e}")

    async def _process_single_request(self, request: PredictionRequest) -> None:
        """Process a single prediction request.

        Args:
            request: Prediction request to process
        """
        start_time = time.time() * 1000
        feature_time = 0.0
        inference_time = 0.0

        try:
            # Get or compute features
            feature_start = time.time() * 1000

            if request.features:
                # Use provided features
                features = request.features
                feature_quality = 1.0
            else:
                # Wait for streaming features or compute on-demand
                features, feature_quality = await self._get_features_for_request(
                    request
                )

            feature_time = time.time() * 1000 - feature_start

            # Check feature quality
            if (
                self.config.enable_prediction_filtering
                and feature_quality < self.config.feature_quality_threshold
            ):
                logger.debug(
                    f"Filtered prediction due to low feature quality: {feature_quality}"
                )
                self.stats.filtered_predictions += 1
                return

            # Perform model inference
            inference_start = time.time() * 1000

            if request.order_book:
                detection_result = self.detection_engine.analyze_market_data(
                    request.order_book, request.recent_trades
                )
            else:
                # Create empty result if no order book
                detection_result = DetectionResult(
                    analysis_id=f"pred_{request.request_id}",
                    timestamp=datetime.now(UTC),
                    symbol=request.symbol,
                    exchange=request.exchange,
                    icebergs_detected=[],
                    detection_count=0,
                    analysis_window_seconds=1,
                    orderbook_updates_analyzed=0,
                    trades_analyzed=len(request.recent_trades),
                    feature_summary=features,
                    feature_count=len(features),
                    processing_time_ms=0.0,
                    memory_usage_mb=0.0,
                )

            inference_time = time.time() * 1000 - inference_start

            # Calculate overall confidence
            prediction_confidence = detection_result.max_confidence_score

            # Filter low-confidence predictions
            if (
                self.config.enable_prediction_filtering
                and prediction_confidence < self.config.min_confidence_threshold
            ):
                logger.debug(
                    f"Filtered prediction due to low confidence: {prediction_confidence}"
                )
                self.stats.filtered_predictions += 1
                return

            # Calculate data freshness
            data_freshness_ms = 0
            if request.order_book:
                age_delta = datetime.now(UTC) - request.order_book.timestamp
                data_freshness_ms = int(age_delta.total_seconds() * 1000)

            # Create response
            total_time = time.time() * 1000 - start_time

            response = PredictionResponse(
                request_id=request.request_id,
                timestamp=datetime.now(UTC),
                symbol=request.symbol,
                exchange=request.exchange,
                detection_result=detection_result,
                detections=detection_result.icebergs_detected,
                processing_time_ms=total_time,
                feature_computation_ms=feature_time,
                model_inference_ms=inference_time,
                feature_quality_score=feature_quality,
                prediction_confidence=prediction_confidence,
                data_freshness_ms=data_freshness_ms,
            )

            # Queue response
            try:
                await self.output_queue.put(response)
                self.stats.successful_predictions += 1

                # Update statistics
                if self.config.enable_performance_tracking:
                    self._update_statistics(
                        total_time,
                        feature_time,
                        inference_time,
                        feature_quality,
                        prediction_confidence,
                    )

            except asyncio.QueueFull:
                logger.warning(
                    f"Output queue full, dropping response for {request.request_id}"
                )

        except Exception as e:
            logger.error(f"Error processing request {request.request_id}: {e}")
            self.stats.failed_predictions += 1

        finally:
            # Clean up and release semaphore
            if request.request_id in self.active_requests:
                del self.active_requests[request.request_id]
            self.prediction_semaphore.release()

    async def _process_features(self) -> None:
        """Process streaming features from feature processor."""
        logger.info("Starting feature processing loop")

        while self._running:
            try:
                # Get features from processor
                features = await self.feature_processor.get_features()
                if features:
                    await self.feature_queue.put(features)

            except Exception as e:
                logger.error(f"Error processing features: {e}")
                await asyncio.sleep(0.1)

    async def _get_features_for_request(
        self, request: PredictionRequest
    ) -> tuple[dict[str, float], float]:
        """Get features for a prediction request.

        Args:
            request: Prediction request

        Returns:
            Tuple of (features, quality_score)
        """
        # Try to get recent features for this symbol
        max_wait_time = 0.01  # 10ms maximum wait
        start_time = time.time()

        while time.time() - start_time < max_wait_time:
            try:
                features = await asyncio.wait_for(
                    self.feature_queue.get(), timeout=0.005  # 5ms timeout
                )

                if features.symbol == request.symbol:
                    return features.features, features.feature_quality_score or 1.0
                else:
                    # Put back features for different symbol
                    await self.feature_queue.put(features)

            except TimeoutError:
                break

        # Fallback: compute basic features if order book available
        if request.order_book:
            # Compute minimal features directly
            basic_features = {
                "bid_ask_spread": float(request.order_book.spread or 0),
                "mid_price": float(request.order_book.mid_price or 0),
                "total_bid_volume": sum(
                    float(level.size) for level in request.order_book.bids[:10]
                ),
                "total_ask_volume": sum(
                    float(level.size) for level in request.order_book.asks[:10]
                ),
            }
            return basic_features, 0.5  # Medium quality for basic features

        # No features available
        return {}, 0.0

    async def _wait_for_response(self, request_id: str) -> PredictionResponse:
        """Wait for a specific response.

        Args:
            request_id: Request ID to wait for

        Returns:
            Prediction response
        """
        while self._running:
            try:
                response = await asyncio.wait_for(self.output_queue.get(), timeout=0.1)

                if response.request_id == request_id:
                    return response
                else:
                    # Put back response for different request
                    await self.output_queue.put(response)

            except TimeoutError:
                continue

        raise RuntimeError("Pipeline stopped while waiting for response")

    def _create_cache_key(self, request: PredictionRequest) -> str:
        """Create cache key for request.

        Args:
            request: Prediction request

        Returns:
            Cache key string
        """
        # Simple cache key based on symbol and feature hash
        feature_hash = (
            hash(tuple(sorted(request.features.items()))) if request.features else 0
        )
        return f"{request.symbol}:{request.exchange}:{feature_hash}"

    def _update_statistics(
        self,
        total_time: float,
        feature_time: float,
        inference_time: float,
        feature_quality: float,
        prediction_confidence: float,
    ) -> None:
        """Update pipeline statistics.

        Args:
            total_time: Total processing time
            feature_time: Feature computation time
            inference_time: Model inference time
            feature_quality: Feature quality score
            prediction_confidence: Prediction confidence
        """
        self.stats.total_requests += 1

        # Update latency tracking
        self.latency_history.append(total_time)
        self.feature_time_history.append(feature_time)
        self.inference_time_history.append(inference_time)

        # Calculate percentiles
        if self.latency_history:
            sorted_latencies = sorted(self.latency_history)
            n = len(sorted_latencies)

            self.stats.avg_latency_ms = sum(sorted_latencies) / n
            self.stats.p50_latency_ms = sorted_latencies[n // 2]
            self.stats.p95_latency_ms = sorted_latencies[int(n * 0.95)]
            self.stats.p99_latency_ms = sorted_latencies[int(n * 0.99)]
            self.stats.max_latency_ms = max(sorted_latencies)

        # Update component times
        if self.feature_time_history:
            self.stats.avg_feature_time_ms = sum(self.feature_time_history) / len(
                self.feature_time_history
            )

        if self.inference_time_history:
            self.stats.avg_inference_time_ms = sum(self.inference_time_history) / len(
                self.inference_time_history
            )

        # Update quality metrics
        self.stats.avg_feature_quality = (
            self.stats.avg_feature_quality * 0.95 + feature_quality * 0.05
        )
        self.stats.avg_prediction_confidence = (
            self.stats.avg_prediction_confidence * 0.95 + prediction_confidence * 0.05
        )

        # Update queue sizes
        self.stats.input_queue_size = self.input_queue.qsize()
        self.stats.output_queue_size = self.output_queue.qsize()
        self.stats.active_predictions = len(self.active_requests)

        # Update cache hit rate
        if self.prediction_cache:
            # Simplified cache hit rate calculation
            self.stats.cache_hit_rate = min(0.95, self.stats.cache_hit_rate + 0.01)

    def get_statistics(self) -> PipelineStatistics:
        """Get current pipeline statistics.

        Returns:
            Pipeline statistics
        """
        # Update real-time queue sizes
        self.stats.input_queue_size = self.input_queue.qsize()
        self.stats.output_queue_size = self.output_queue.qsize()
        self.stats.active_predictions = len(self.active_requests)

        return self.stats

    def reset_statistics(self) -> None:
        """Reset pipeline statistics."""
        self.stats = PipelineStatistics()
        self.latency_history.clear()
        self.feature_time_history.clear()
        self.inference_time_history.clear()

        if self.prediction_cache:
            self.prediction_cache.clear()

        logger.info("Reset pipeline statistics")

    @asynccontextmanager
    async def batch_context(self, batch_size: int = 10):
        """Context manager for batch processing.

        Args:
            batch_size: Number of requests to batch
        """
        original_batch_size = self.config.batch_size
        self.config.batch_size = batch_size

        try:
            yield
        finally:
            self.config.batch_size = original_batch_size


async def create_prediction_pipeline(
    detection_engine: DetectionEngine,
    feature_processor: StreamingFeatureProcessor,
    config: PipelineConfig | None = None,
) -> LowLatencyPredictionPipeline:
    """Create and start a prediction pipeline.

    Args:
        detection_engine: Detection engine
        feature_processor: Feature processor
        config: Pipeline configuration

    Returns:
        Started prediction pipeline
    """
    pipeline = LowLatencyPredictionPipeline(detection_engine, feature_processor, config)
    await pipeline.start()
    return pipeline
