"""Performance benchmark tests for iceberg detection system.

These tests measure system performance under various load conditions
and ensure that performance requirements are met.
"""

import time

import pytest

from iceberg_detector.backtesting import BacktestEngine, HistoricalDataReplay
from tests.mocks import (
    MockConfigManager,
    MockDataSource,
    MockDetector,
    MockFeaturePipeline,
    MockMarketDataGenerator,
)

pytestmark = [pytest.mark.slow, pytest.mark.performance]


class TestPerformanceBenchmarks:
    """Performance benchmark tests for system components."""

    @pytest.fixture
    def performance_data(self):
        """Generate performance test data."""
        market_gen = MockMarketDataGenerator()

        # Generate different sized datasets
        datasets = {}

        # Small dataset (1 hour)
        orderbooks_1h, trades_1h = market_gen.generate_market_session(
            session_hours=1, include_icebergs=2, market_volatility="normal"
        )
        datasets["1h"] = (orderbooks_1h, trades_1h)

        # Medium dataset (6 hours)
        orderbooks_6h, trades_6h = market_gen.generate_market_session(
            session_hours=6, include_icebergs=5, market_volatility="normal"
        )
        datasets["6h"] = (orderbooks_6h, trades_6h)

        # Large dataset (24 hours)
        orderbooks_24h, trades_24h = market_gen.generate_market_session(
            session_hours=24, include_icebergs=10, market_volatility="high"
        )
        datasets["24h"] = (orderbooks_24h, trades_24h)

        return datasets

    def test_feature_computation_performance(self, performance_data):
        """Test feature computation performance benchmarks."""
        orderbooks, trades = performance_data["1h"]
        pipeline = MockFeaturePipeline(computation_delay=0)  # No artificial delay

        # Warm up
        for i in range(10):
            pipeline.compute_features(orderbooks[i], trades[:50])

        # Benchmark feature computation
        start_time = time.time()
        computation_count = 0

        for orderbook in orderbooks[:100]:  # Test 100 computations
            relevant_trades = [
                t
                for t in trades
                if abs((t.timestamp - orderbook.timestamp).total_seconds()) <= 300
            ][
                :50
            ]  # Limit to 50 trades

            pipeline.compute_features(orderbook, relevant_trades)
            computation_count += 1

        end_time = time.time()

        total_time = end_time - start_time
        features_per_second = computation_count / total_time

        print("\nFeature Computation Performance:")
        print(f"  Total computations: {computation_count}")
        print(f"  Total time: {total_time:.3f} seconds")
        print(f"  Features per second: {features_per_second:.1f}")

        # Performance requirements
        assert (
            features_per_second >= 50.0
        )  # At least 50 feature computations per second
        assert total_time / computation_count <= 0.02  # Max 20ms per computation

    def test_detection_performance(self, performance_data):
        """Test detection algorithm performance benchmarks."""
        orderbooks, trades = performance_data["1h"]

        # Test different detectors
        detectors = [
            MockDetector("Fast", detection_rate=0.3),
            MockDetector("Slow", detection_rate=0.3),  # Same rate, different impl
        ]

        pipeline = MockFeaturePipeline(computation_delay=0)

        results = {}

        for detector in detectors:
            # Warm up
            for i in range(5):
                features = pipeline.compute_features(orderbooks[i], trades[:30])
                detector.detect(orderbooks[i], features, trades[:30])

            # Benchmark detection
            start_time = time.time()
            detection_count = 0
            total_detections = 0

            for orderbook in orderbooks[:50]:
                relevant_trades = [
                    t
                    for t in trades
                    if abs((t.timestamp - orderbook.timestamp).total_seconds()) <= 300
                ][:30]

                features = pipeline.compute_features(orderbook, relevant_trades)
                detections = detector.detect(orderbook, features, relevant_trades)

                detection_count += 1
                total_detections += len(detections)

            end_time = time.time()

            total_time = end_time - start_time
            detections_per_second = detection_count / total_time

            results[detector.name] = {
                "total_time": total_time,
                "detections_per_second": detections_per_second,
                "avg_time_per_detection": total_time / detection_count,
                "total_events": total_detections,
            }

            print(f"\n{detector.name} Detection Performance:")
            print(f"  Analyses: {detection_count}")
            print(f"  Total time: {total_time:.3f} seconds")
            print(f"  Analyses per second: {detections_per_second:.1f}")
            print(
                f"  Avg time per analysis: {total_time / detection_count * 1000:.1f}ms"
            )
            print(f"  Detection events: {total_detections}")

        # Performance requirements
        for detector_name, result in results.items():
            assert (
                result["detections_per_second"] >= 20.0
            )  # At least 20 analyses per second
            assert result["avg_time_per_detection"] <= 0.05  # Max 50ms per analysis

    def test_replay_engine_performance(self, performance_data):
        """Test historical data replay performance."""
        # Test different data sizes
        test_cases = [
            ("1h", performance_data["1h"]),
            ("6h", performance_data["6h"]),
        ]

        for dataset_name, (orderbooks, trades) in test_cases:
            data_source = MockDataSource(orderbooks, trades)
            replay_engine = HistoricalDataReplay(data_source)

            start_time = min(ob.timestamp for ob in orderbooks)
            end_time = max(ob.timestamp for ob in orderbooks)

            # Benchmark replay
            start_benchmark = time.time()
            processed_count = 0

            for orderbook, trade_batch in replay_engine.replay_data(
                "BTCUSDT",
                "binance",
                start_time,
                end_time,
                batch_size=100,
                trade_history_seconds=300,
            ):
                processed_count += 1

                # Simulate some processing work
                if processed_count % 100 == 0:
                    time.sleep(0.001)  # 1ms processing simulation

            end_benchmark = time.time()

            total_time = end_benchmark - start_benchmark
            replay_rate = processed_count / total_time

            print(f"\n{dataset_name} Replay Performance:")
            print(f"  Order books processed: {processed_count}")
            print(f"  Total time: {total_time:.3f} seconds")
            print(f"  Replay rate: {replay_rate:.1f} order books/second")
            print(f"  Data points: {len(orderbooks)} orderbooks, {len(trades)} trades")

            # Performance requirements vary by dataset size
            min_rate = (
                100.0 if dataset_name == "1h" else 50.0
            )  # Slower for larger datasets
            assert replay_rate >= min_rate

    def test_end_to_end_performance(self, performance_data):
        """Test complete end-to-end backtesting performance."""
        orderbooks, trades = performance_data["6h"]  # Medium dataset

        # Create components
        data_source = MockDataSource(orderbooks, trades)
        feature_pipeline = MockFeaturePipeline(computation_delay=0.001)  # 1ms delay
        detector = MockDetector("Benchmark", detection_rate=0.2)
        config = MockConfigManager()

        # Create engine
        engine = BacktestEngine(
            data_source=data_source,
            feature_pipeline=feature_pipeline,
            detectors=[detector],
            config=config,
        )

        # Benchmark complete backtest
        start_time = min(ob.timestamp for ob in orderbooks)
        end_time = max(ob.timestamp for ob in orderbooks)

        benchmark_start = time.time()

        results = engine.run_backtest(
            symbol="BTCUSDT",
            exchange="binance",
            start_time=start_time,
            end_time=end_time,
        )

        benchmark_end = time.time()

        total_time = benchmark_end - benchmark_start
        replay_stats = results.replay_statistics

        processing_rate = replay_stats["processed_orderbooks"] / total_time

        print("\nEnd-to-End Backtesting Performance:")
        print(f"  Total time: {total_time:.3f} seconds")
        print(f"  Order books processed: {replay_stats['processed_orderbooks']}")
        print(f"  Processing rate: {processing_rate:.1f} order books/second")
        print(f"  Detections found: {results.total_detections['Benchmark']}")
        print(
            f"  Time per order book: {total_time / replay_stats['processed_orderbooks'] * 1000:.1f}ms"
        )

        # Performance requirements
        assert processing_rate >= 10.0  # At least 10 order books per second end-to-end
        assert total_time <= 300.0  # Complete 6-hour backtest in under 5 minutes

    def test_memory_efficiency(self, performance_data):
        """Test memory usage efficiency."""
        import os

        import psutil

        process = psutil.Process(os.getpid())

        # Baseline memory
        baseline_memory = process.memory_info().rss / 1024 / 1024  # MB

        # Process large dataset
        orderbooks, trades = performance_data["24h"]

        data_source = MockDataSource(orderbooks, trades)
        feature_pipeline = MockFeaturePipeline()
        detector = MockDetector("MemoryTest", detection_rate=0.1)

        # Process data in chunks to test memory efficiency
        chunk_size = 100
        memory_readings = []

        for i in range(0, min(1000, len(orderbooks)), chunk_size):
            chunk_orderbooks = orderbooks[i : i + chunk_size]

            # Process chunk
            for orderbook in chunk_orderbooks:
                relevant_trades = [
                    t
                    for t in trades
                    if abs((t.timestamp - orderbook.timestamp).total_seconds()) <= 300
                ][:50]

                features = feature_pipeline.compute_features(orderbook, relevant_trades)
                detector.detect(orderbook, features, relevant_trades)

            # Check memory usage
            current_memory = process.memory_info().rss / 1024 / 1024  # MB
            memory_readings.append(current_memory - baseline_memory)

        max_memory = max(memory_readings)
        avg_memory = sum(memory_readings) / len(memory_readings)

        print("\nMemory Efficiency:")
        print(f"  Baseline memory: {baseline_memory:.1f} MB")
        print(f"  Average additional memory: {avg_memory:.1f} MB")
        print(f"  Peak additional memory: {max_memory:.1f} MB")
        print(f"  Order books processed: {min(1000, len(orderbooks))}")

        # Memory requirements
        assert max_memory <= 500.0  # Max 500MB additional memory
        assert avg_memory <= 200.0  # Average 200MB additional memory

    def test_concurrent_detection_performance(self, performance_data):
        """Test performance with multiple concurrent detectors."""
        orderbooks, trades = performance_data["1h"]

        # Create multiple detectors
        detectors = [
            MockDetector(f"Detector_{i}", detection_rate=0.2) for i in range(5)
        ]

        pipeline = MockFeaturePipeline(computation_delay=0.001)

        # Single detector baseline
        start_time = time.time()

        for orderbook in orderbooks[:100]:
            relevant_trades = trades[:30]  # Limit trades for consistency
            features = pipeline.compute_features(orderbook, relevant_trades)
            detectors[0].detect(orderbook, features, relevant_trades)

        single_detector_time = time.time() - start_time

        # Multiple detectors
        start_time = time.time()

        for orderbook in orderbooks[:100]:
            relevant_trades = trades[:30]
            features = pipeline.compute_features(orderbook, relevant_trades)

            for detector in detectors:
                detector.detect(orderbook, features, relevant_trades)

        multi_detector_time = time.time() - start_time

        # Calculate efficiency
        efficiency = (single_detector_time * len(detectors)) / multi_detector_time

        print("\nConcurrent Detection Performance:")
        print(f"  Single detector time: {single_detector_time:.3f} seconds")
        print(f"  Multi detector time: {multi_detector_time:.3f} seconds")
        print(f"  Expected time (5x): {single_detector_time * 5:.3f} seconds")
        print(f"  Efficiency: {efficiency:.2f}x")
        print(f"  Overhead: {(1 - efficiency) * 100:.1f}%")

        # Efficiency requirements
        assert efficiency >= 0.8  # At least 80% efficiency
        assert multi_detector_time <= single_detector_time * 6  # Max 20% overhead

    def test_large_detection_batch_performance(self, performance_data):
        """Test performance with large batches of detections."""
        orderbooks, trades = performance_data["24h"]

        # Use aggressive detector to generate many detections
        detector = MockDetector("Aggressive", detection_rate=0.8)
        pipeline = MockFeaturePipeline(computation_delay=0)

        # Collect large batch of detections
        all_detections = []

        start_time = time.time()

        for orderbook in orderbooks[:500]:  # Process 500 order books
            relevant_trades = [
                t
                for t in trades
                if abs((t.timestamp - orderbook.timestamp).total_seconds()) <= 180
            ][:40]

            features = pipeline.compute_features(orderbook, relevant_trades)
            detections = detector.detect(orderbook, features, relevant_trades)
            all_detections.extend(detections)

        detection_time = time.time() - start_time

        # Process detections for performance metrics
        from iceberg_detector.backtesting.metrics import PerformanceMetrics

        metrics = PerformanceMetrics()

        start_metrics_time = time.time()

        replay_stats = {
            "processed_orderbooks": 500,
            "time_range_hours": 24,
            "total_trades": len(trades),
            "processing_rate_per_second": 500 / detection_time,
        }

        performance_results = metrics.calculate_detector_metrics(
            all_detections, [], replay_stats
        )

        metrics_time = time.time() - start_metrics_time

        print("\nLarge Batch Performance:")
        print("  Order books processed: 500")
        print(f"  Detections generated: {len(all_detections)}")
        print(f"  Detection time: {detection_time:.3f} seconds")
        print(f"  Metrics calculation time: {metrics_time:.3f} seconds")
        print(f"  Total time: {detection_time + metrics_time:.3f} seconds")
        print(
            f"  Detections per second: {len(all_detections) / (detection_time + metrics_time):.1f}"
        )

        # Performance requirements
        assert len(all_detections) > 100  # Should generate many detections
        assert detection_time <= 60.0  # Should complete in under 1 minute
        assert metrics_time <= 10.0  # Metrics should be fast
        assert (
            len(all_detections) / (detection_time + metrics_time) >= 10.0
        )  # At least 10 detections/sec processed

    @pytest.mark.slow
    def test_24_hour_backtest_performance(self, performance_data):
        """Test performance of complete 24-hour backtest (marked as slow test)."""
        orderbooks, trades = performance_data["24h"]

        # Create realistic components
        data_source = MockDataSource(orderbooks, trades)
        feature_pipeline = MockFeaturePipeline(
            computation_delay=0.002
        )  # 2ms computation
        detectors = [
            MockDetector("Primary", detection_rate=0.15),
            MockDetector("Secondary", detection_rate=0.1),
        ]
        config = MockConfigManager()

        # Create engine
        engine = BacktestEngine(
            data_source=data_source,
            feature_pipeline=feature_pipeline,
            detectors=detectors,
            config=config,
        )

        # Run full 24-hour backtest
        start_time = min(ob.timestamp for ob in orderbooks)
        end_time = max(ob.timestamp for ob in orderbooks)

        benchmark_start = time.time()

        results = engine.run_backtest(
            symbol="BTCUSDT",
            exchange="binance",
            start_time=start_time,
            end_time=end_time,
        )

        benchmark_end = time.time()

        total_time = benchmark_end - benchmark_start
        replay_stats = results.replay_statistics

        print("\n24-Hour Backtest Performance:")
        print(f"  Total time: {total_time:.1f} seconds ({total_time/60:.1f} minutes)")
        print(f"  Order books processed: {replay_stats['processed_orderbooks']:,}")
        print(f"  Trades processed: {replay_stats['total_trades']:,}")
        print(
            f"  Processing rate: {replay_stats['processing_rate_per_second']:.1f} OB/sec"
        )
        print(f"  Total detections: {sum(results.total_detections.values())}")
        print(f"  Memory efficient: {replay_stats.get('processing_errors', 0) == 0}")

        # Performance requirements for 24-hour backtest
        assert total_time <= 1800.0  # Should complete in under 30 minutes
        assert (
            replay_stats["processed_orderbooks"] >= 1000
        )  # Should process substantial data
        assert (
            replay_stats["processing_rate_per_second"] >= 5.0
        )  # Reasonable processing rate
