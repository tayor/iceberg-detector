"""Tests for backtesting framework components."""

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import Mock, patch

import pytest

from iceberg_detector.backtesting import (
    BacktestEngine,
    BacktestResults,
    HistoricalDataReplay,
    PerformanceMetrics,
    ValidationFramework,
)
from iceberg_detector.backtesting.metrics import (
    BenchmarkComparator,
    StatisticalAnalyzer,
)
from iceberg_detector.backtesting.validation import GroundTruthLabeler
from iceberg_detector.data.models import (
    OrderBook,
    OrderBookSide,
    OrderSide,
    Trade,
    TradeType,
)
from iceberg_detector.models.detection import (
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    IcebergPattern,
)


@pytest.fixture
def sample_orderbook():
    """Create a sample order book for backtesting tests."""
    timestamp = datetime.now(UTC)

    # Create bid side
    bids = OrderBookSide(side=OrderSide.BUY)
    for i in range(5):
        bids.add_level(
            price=Decimal(f"{50000 - i * 10}"), size=Decimal("1000"), order_count=1
        )

    # Create ask side
    asks = OrderBookSide(side=OrderSide.SELL)
    for i in range(5):
        asks.add_level(
            price=Decimal(f"{50010 + i * 10}"), size=Decimal("1000"), order_count=1
        )

    return OrderBook(
        symbol="BTCUSDT", exchange="binance", timestamp=timestamp, bids=bids, asks=asks
    )


@pytest.fixture
def sample_trades():
    """Create sample trades for backtesting tests."""
    trades = []
    base_time = datetime.now(UTC) - timedelta(minutes=5)

    for i in range(10):
        trade = Trade(
            trade_id=f"trade_{i}",
            symbol="BTCUSDT",
            exchange="binance",
            price=Decimal("50000") + Decimal(str(i % 3)),
            size=Decimal("100"),
            side=TradeType.BUY if i % 2 == 0 else TradeType.SELL,
            timestamp=base_time + timedelta(seconds=i * 30),
            buyer_order_id=f"buyer_{i}",
            seller_order_id=f"seller_{i}",
        )
        trades.append(trade)

    return trades


@pytest.fixture
def sample_detection_events():
    """Create sample detection events for testing."""
    detections = []
    base_time = datetime.now(UTC) - timedelta(hours=1)

    for i in range(5):
        detection = DetectionEvent(
            detection_id=f"detection_{i}",
            timestamp=base_time + timedelta(minutes=i * 10),
            symbol="BTCUSDT",
            exchange="binance",
            method=DetectionMethod.RULE_BASED,
            confidence=DetectionConfidence.HIGH,
            confidence_score=0.8 + (i * 0.02),
            side=BookSide.BID if i % 2 == 0 else BookSide.ASK,
            estimated_size=Decimal("50000") + Decimal(i * 10000),
            visible_size=Decimal("5000") + Decimal(i * 1000),
            price_level=Decimal("50000") + Decimal(i),
            patterns=[IcebergPattern.REFILL_PATTERN, IcebergPattern.TIME_PERSISTENCE],
            pattern_scores={
                IcebergPattern.REFILL_PATTERN.value: 0.8,
                IcebergPattern.TIME_PERSISTENCE.value: 0.7,
            },
            market_context={"bid_price": "50000", "ask_price": "50010"},
            supporting_features={"volume_clustering_iceberg_probability": 0.8},
            model_outputs={"rule_score": 0.8, "threshold": 0.7},
        )
        detections.append(detection)

    return detections


@pytest.fixture
def sample_ground_truth():
    """Create sample ground truth events for testing."""
    base_time = datetime.now(UTC) - timedelta(hours=1)
    return [
        {
            "timestamp": base_time + timedelta(minutes=5),
            "symbol": "BTCUSDT",
            "exchange": "binance",
            "side": "bid",
            "price": 50000.0,
            "estimated_size": 45000.0,
            "visible_size": 4500.0,
            "confidence": 0.9,
            "patterns": ["refill_pattern"],
        },
        {
            "timestamp": base_time + timedelta(minutes=25),
            "symbol": "BTCUSDT",
            "exchange": "binance",
            "side": "ask",
            "price": 50010.0,
            "estimated_size": 65000.0,
            "visible_size": 6500.0,
            "confidence": 0.85,
            "patterns": ["time_persistence", "volume_clustering"],
        },
    ]


class TestPerformanceMetrics:
    """Test performance metrics calculation."""

    def test_basic_stats_calculation(self, sample_detection_events):
        """Test basic detection statistics calculation."""
        metrics = PerformanceMetrics()

        replay_stats = {
            "processed_orderbooks": 1000,
            "time_range_hours": 24,
            "processing_rate_per_second": 50.0,
        }

        result = metrics.calculate_detector_metrics(
            sample_detection_events, [], replay_stats
        )

        assert result["total_detections"] == 5
        assert result["detection_rate_per_hour"] == 5 / 24
        assert result["detection_rate_per_orderbook"] == 5 / 1000
        assert result["coverage_ratio"] == 5 / 1000

    def test_accuracy_metrics_with_ground_truth(
        self, sample_detection_events, sample_ground_truth
    ):
        """Test accuracy metrics calculation with ground truth."""
        metrics = PerformanceMetrics()

        replay_stats = {"processed_orderbooks": 1000, "time_range_hours": 24}
        result = metrics.calculate_detector_metrics(
            sample_detection_events, sample_ground_truth, replay_stats
        )

        # Should include accuracy metrics
        assert "precision" in result
        assert "recall" in result
        assert "f1_score" in result
        assert "true_positives" in result
        assert "false_positives" in result
        assert "false_negatives" in result

        # Values should be reasonable
        assert 0 <= result["precision"] <= 1
        assert 0 <= result["recall"] <= 1
        assert 0 <= result["f1_score"] <= 1

    def test_quality_metrics(self, sample_detection_events):
        """Test detection quality metrics."""
        metrics = PerformanceMetrics()

        replay_stats = {"processed_orderbooks": 1000, "time_range_hours": 24}
        result = metrics.calculate_detector_metrics(
            sample_detection_events, [], replay_stats
        )

        assert "detections_with_size_estimates" in result
        assert "size_estimate_completeness" in result
        assert "avg_estimated_size" in result
        assert "median_estimated_size" in result

    def test_temporal_metrics(self, sample_detection_events):
        """Test temporal distribution metrics."""
        metrics = PerformanceMetrics()

        replay_stats = {"processed_orderbooks": 1000, "time_range_hours": 24}
        result = metrics.calculate_detector_metrics(
            sample_detection_events, [], replay_stats
        )

        assert "detection_span_hours" in result
        assert "hourly_distribution" in result
        assert "avg_interval_minutes" in result
        assert result["detection_span_hours"] > 0

    def test_confidence_metrics(self, sample_detection_events):
        """Test confidence score analysis."""
        metrics = PerformanceMetrics()

        replay_stats = {"processed_orderbooks": 1000, "time_range_hours": 24}
        result = metrics.calculate_detector_metrics(
            sample_detection_events, [], replay_stats
        )

        assert "mean_confidence" in result
        assert "median_confidence" in result
        assert "confidence_std" in result
        assert "high_confidence_ratio" in result
        assert 0 <= result["mean_confidence"] <= 1

    def test_pattern_metrics(self, sample_detection_events):
        """Test pattern analysis metrics."""
        metrics = PerformanceMetrics()

        replay_stats = {"processed_orderbooks": 1000, "time_range_hours": 24}
        result = metrics.calculate_detector_metrics(
            sample_detection_events, [], replay_stats
        )

        assert "unique_patterns_detected" in result
        assert "pattern_frequency" in result
        assert "most_common_pattern" in result
        assert "avg_patterns_per_detection" in result

        # Should detect the patterns we included
        assert result["unique_patterns_detected"] == 2
        assert "refill_pattern" in result["pattern_frequency"]
        assert "time_persistence" in result["pattern_frequency"]


class TestHistoricalDataReplay:
    """Test historical data replay functionality."""

    @pytest.fixture
    def mock_data_source(self):
        """Create a mock data source for testing."""
        data_source = Mock()

        # Mock order book data
        sample_orderbooks = []
        base_time = datetime.now(UTC) - timedelta(hours=1)
        for i in range(100):
            ob = Mock()
            ob.timestamp = base_time + timedelta(minutes=i)
            ob.symbol = "BTCUSDT"
            ob.exchange = "binance"
            sample_orderbooks.append(ob)

        data_source.get_historical_orderbooks.return_value = sample_orderbooks[
            :50
        ]  # Return batches

        # Mock trade data
        sample_trades = []
        for i in range(200):
            trade = Mock()
            trade.timestamp = base_time + timedelta(seconds=i * 30)
            trade.trade_id = f"trade_{i}"
            sample_trades.append(trade)

        data_source.get_historical_trades.return_value = sample_trades[:100]

        return data_source

    def test_replay_initialization(self, mock_data_source):
        """Test replay engine initialization."""
        replay = HistoricalDataReplay(mock_data_source)

        assert replay.data_source == mock_data_source
        assert replay.current_position is None
        assert replay.replay_statistics["total_orderbooks"] == 0

    def test_data_replay_basic(self, mock_data_source):
        """Test basic data replay functionality."""
        replay = HistoricalDataReplay(mock_data_source)

        start_time = datetime.now(UTC) - timedelta(hours=2)
        end_time = datetime.now(UTC) - timedelta(hours=1)

        # Collect replay data
        replay_data = list(
            replay.replay_data(
                "BTCUSDT",
                "binance",
                start_time,
                end_time,
                batch_size=10,
                trade_history_seconds=300,
            )
        )

        assert len(replay_data) > 0

        # Each item should be (orderbook, trades) tuple
        for orderbook, trades in replay_data[:5]:  # Check first 5
            assert orderbook is not None
            assert isinstance(trades, list)

    def test_replay_statistics(self, mock_data_source):
        """Test replay statistics tracking."""
        replay = HistoricalDataReplay(mock_data_source)

        start_time = datetime.now(UTC) - timedelta(hours=1)
        end_time = datetime.now(UTC)

        # Run replay
        list(replay.replay_data("BTCUSDT", "binance", start_time, end_time))

        stats = replay.get_replay_statistics()

        assert "total_orderbooks" in stats
        assert "total_trades" in stats
        assert stats["total_orderbooks"] > 0

    def test_replay_statistics_reset(self, mock_data_source):
        """Test replay statistics reset."""
        replay = HistoricalDataReplay(mock_data_source)

        # Run some replay to generate stats
        start_time = datetime.now(UTC) - timedelta(hours=1)
        end_time = datetime.now(UTC)
        list(
            replay.replay_data("BTCUSDT", "binance", start_time, end_time, batch_size=5)
        )

        # Reset statistics
        replay.reset_statistics()

        assert replay.replay_statistics["total_orderbooks"] == 0
        assert replay.replay_statistics["total_trades"] == 0
        assert replay.current_position is None


class TestGroundTruthLabeler:
    """Test ground truth data handling."""

    def test_json_ground_truth_loading(self, tmp_path):
        """Test loading ground truth from JSON file."""
        labeler = GroundTruthLabeler()

        # Create test JSON file
        ground_truth_data = {
            "events": [
                {
                    "timestamp": "2024-01-01T12:00:00",
                    "symbol": "BTCUSDT",
                    "exchange": "binance",
                    "side": "bid",
                    "price": 50000.0,
                    "estimated_size": 100000.0,
                    "visible_size": 10000.0,
                    "confidence": 0.9,
                }
            ]
        }

        json_file = tmp_path / "test_ground_truth.json"
        with open(json_file, "w") as f:
            json.dump(ground_truth_data, f)

        events = labeler.load_ground_truth(json_file)

        assert len(events) == 1
        assert events[0]["symbol"] == "BTCUSDT"
        assert events[0]["exchange"] == "binance"
        assert events[0]["price"] == 50000.0

    def test_csv_ground_truth_loading(self, tmp_path):
        """Test loading ground truth from CSV file."""
        labeler = GroundTruthLabeler()

        # Create test CSV file
        csv_content = """timestamp,symbol,exchange,side,price,estimated_size,visible_size,confidence
2024-01-01T12:00:00,BTCUSDT,binance,bid,50000.0,100000.0,10000.0,0.9
2024-01-01T12:30:00,ETHUSDT,binance,ask,3000.0,50000.0,5000.0,0.8"""

        csv_file = tmp_path / "test_ground_truth.csv"
        with open(csv_file, "w") as f:
            f.write(csv_content)

        events = labeler.load_ground_truth(csv_file)

        assert len(events) == 2
        assert events[0]["symbol"] == "BTCUSDT"
        assert events[1]["symbol"] == "ETHUSDT"

    def test_synthetic_ground_truth_creation(self, sample_detection_events):
        """Test synthetic ground truth creation from high-confidence detections."""
        labeler = GroundTruthLabeler()

        synthetic_gt = labeler.create_synthetic_ground_truth(
            sample_detection_events, confidence_threshold=0.81
        )

        # Should include high-confidence detections (>0.81)
        assert len(synthetic_gt) == 4  # detections 1, 2, 3, 4 have confidence > 0.81

        for gt_event in synthetic_gt:
            assert gt_event["confidence"] > 0.81
            assert gt_event["metadata"]["source"] == "synthetic"

    def test_ground_truth_normalization(self):
        """Test ground truth event normalization."""
        labeler = GroundTruthLabeler()

        raw_event = {
            "Timestamp": "2024-01-01T12:00:00Z",
            "Symbol": "BTCUSDT",
            "Exchange": "binance",
            "side": "bid",
            "price": "50000.0",
            "estimated_size": "100000.0",
            "extra_field": "extra_value",
        }

        normalized = labeler._normalize_ground_truth_event(raw_event)

        assert normalized is not None
        assert normalized["symbol"] == "BTCUSDT"
        assert normalized["exchange"] == "binance"
        assert normalized["price"] == 50000.0
        assert "extra_field" in normalized["metadata"]


class TestValidationFramework:
    """Test validation framework functionality."""

    def test_detection_validation(
        self,
        sample_detection_events,
        sample_orderbook,
        sample_trades,
        sample_ground_truth,
    ):
        """Test comprehensive detection validation."""
        framework = ValidationFramework()

        all_detections = {"RuleBasedDetector": sample_detection_events}
        all_features = [{"feature1": 0.8, "feature2": 0.6}] * 100

        results = framework.validate_detections(
            all_detections,
            [sample_orderbook] * 100,
            sample_trades,
            all_features,
            sample_ground_truth,
        )

        assert "cross_validation" in results
        assert "consistency_analysis" in results
        assert "false_positive_analysis" in results
        assert "market_context_validation" in results
        assert "feature_correlation" in results

    def test_cross_validation_single_detector(self, sample_detection_events):
        """Test cross-validation with single detector."""
        framework = ValidationFramework()

        all_detections = {"RuleBasedDetector": sample_detection_events}

        cv_results = framework._perform_cross_validation(all_detections, [])

        assert "note" in cv_results
        assert "Need at least 2 detectors" in cv_results["note"]

    def test_detector_agreement_calculation(self, sample_detection_events):
        """Test detector agreement calculation."""
        framework = ValidationFramework()

        # Create two sets of detections with some overlap
        detections1 = sample_detection_events[:3]
        detections2 = sample_detection_events[1:4]  # Overlaps with 1 and 2

        agreement = framework._calculate_detector_agreement(detections1, detections2)

        assert "overlapping_detections" in agreement
        assert "detector1_count" in agreement
        assert "detector2_count" in agreement
        assert "agreement_ratio" in agreement
        assert "jaccard_similarity" in agreement

        assert agreement["detector1_count"] == 3
        assert agreement["detector2_count"] == 3
        assert agreement["overlapping_detections"] >= 0

    def test_false_positive_analysis(
        self, sample_detection_events, sample_orderbook, sample_trades
    ):
        """Test false positive analysis."""
        framework = ValidationFramework()

        all_detections = {"RuleBasedDetector": sample_detection_events}

        fp_analysis = framework._analyze_false_positives(
            all_detections, [sample_orderbook] * 10, sample_trades
        )

        assert "RuleBasedDetector" in fp_analysis
        detector_analysis = fp_analysis["RuleBasedDetector"]

        assert "total_detections" in detector_analysis
        assert "suspicious_detections" in detector_analysis
        assert "market_anomaly_detections" in detector_analysis
        assert "low_confidence_detections" in detector_analysis
        assert "suspicious_ratio" in detector_analysis

        assert detector_analysis["total_detections"] == len(sample_detection_events)


class TestBenchmarkComparator:
    """Test benchmark comparison functionality."""

    def test_benchmark_addition_and_comparison(self):
        """Test adding benchmarks and comparing metrics."""
        comparator = BenchmarkComparator()

        # Add benchmark
        benchmark_metrics = {
            "precision": 0.7,
            "recall": 0.6,
            "f1_score": 0.65,
            "detection_rate_per_hour": 2.5,
        }
        comparator.add_benchmark("baseline_model", benchmark_metrics)

        # Current detector metrics
        detector_metrics = {
            "precision": 0.8,
            "recall": 0.7,
            "f1_score": 0.75,
            "detection_rate_per_hour": 3.0,
        }

        comparison = comparator.compare_to_benchmarks(detector_metrics)

        assert "benchmark_comparisons" in comparison
        assert "baseline_model" in comparison["benchmark_comparisons"]

        baseline_comparison = comparison["benchmark_comparisons"]["baseline_model"]

        # Should show improvements
        assert "precision_improvement_percent" in baseline_comparison
        assert baseline_comparison["precision_improvement_percent"] > 0

    def test_no_benchmarks_comparison(self):
        """Test comparison when no benchmarks exist."""
        comparator = BenchmarkComparator()

        detector_metrics = {"precision": 0.8}
        comparison = comparator.compare_to_benchmarks(detector_metrics)

        assert "benchmark_note" in comparison
        assert "No benchmarks available" in comparison["benchmark_note"]


class TestStatisticalAnalyzer:
    """Test statistical analysis functionality."""

    def test_detection_distribution_analysis(self, sample_detection_events):
        """Test statistical distribution analysis of detections."""
        analyzer = StatisticalAnalyzer()

        analysis = analyzer.analyze_detection_distribution(sample_detection_events)

        assert "temporal_analysis" in analysis
        assert "confidence_analysis" in analysis
        assert "size_analysis" in analysis

        # Temporal analysis
        temporal = analysis["temporal_analysis"]
        assert "total_detections" in temporal
        assert "hourly_distribution" in temporal
        assert temporal["total_detections"] == len(sample_detection_events)

        # Confidence analysis
        confidence = analysis["confidence_analysis"]
        assert "mean" in confidence
        assert "median" in confidence
        assert "std" in confidence
        assert "skewness" in confidence

    def test_temporal_distribution_analysis(self, sample_detection_events):
        """Test temporal distribution analysis specifically."""
        analyzer = StatisticalAnalyzer()

        timestamps = [d.timestamp for d in sample_detection_events]
        temporal = analyzer._analyze_temporal_distribution(timestamps)

        assert "total_detections" in temporal
        assert "hourly_distribution" in temporal
        assert "chi_square_statistic" in temporal
        assert "uniformity_score" in temporal

        assert 0 <= temporal["uniformity_score"] <= 1

    def test_confidence_distribution_analysis(self, sample_detection_events):
        """Test confidence score distribution analysis."""
        analyzer = StatisticalAnalyzer()

        confidence_analysis = analyzer._analyze_confidence_distribution(
            sample_detection_events
        )

        assert "count" in confidence_analysis
        assert "mean" in confidence_analysis
        assert "median" in confidence_analysis
        assert "distribution_shape" in confidence_analysis

        assert confidence_analysis["count"] == len(sample_detection_events)
        assert 0 <= confidence_analysis["mean"] <= 1

    def test_size_distribution_analysis(self, sample_detection_events):
        """Test size distribution analysis."""
        analyzer = StatisticalAnalyzer()

        size_analysis = analyzer._analyze_size_distribution(sample_detection_events)

        assert "count" in size_analysis
        assert "mean_size" in size_analysis
        assert "median_size" in size_analysis
        assert "log_normal_params" in size_analysis

        assert size_analysis["count"] == len(sample_detection_events)
        assert size_analysis["mean_size"] > 0


class TestBacktestEngine:
    """Test complete backtesting engine integration."""

    @pytest.fixture
    def mock_components(self, sample_orderbook, sample_trades, sample_detection_events):
        """Create mock components for backtesting engine tests."""
        # Mock data source
        data_source = Mock()

        # Mock feature pipeline
        feature_pipeline = Mock()
        feature_pipeline.compute_features.return_value = {
            "volume_clustering_iceberg_probability": 0.8,
            "trade_size_60s_iceberg_probability": 0.7,
        }

        # Mock detector
        detector = Mock()
        detector.name = "TestDetector"
        detector.detect.return_value = sample_detection_events[
            :2
        ]  # Return some detections

        # Mock historical data replay
        def mock_replay_data(*args, **kwargs):
            # Generate some sample data points
            for i in range(10):
                yield sample_orderbook, sample_trades

        replay = Mock()
        replay.replay_data = Mock(side_effect=mock_replay_data)

        return {
            "data_source": data_source,
            "feature_pipeline": feature_pipeline,
            "detector": detector,
            "replay": replay,
        }

    def test_backtest_engine_initialization(self, mock_components):
        """Test backtesting engine initialization."""
        engine = BacktestEngine(
            data_source=mock_components["data_source"],
            feature_pipeline=mock_components["feature_pipeline"],
            detectors=[mock_components["detector"]],
        )

        assert engine.data_source == mock_components["data_source"]
        assert engine.feature_pipeline == mock_components["feature_pipeline"]
        assert len(engine.detectors) == 1
        assert engine.detectors[0] == mock_components["detector"]

    @patch("iceberg_detector.backtesting.engine.HistoricalDataReplay")
    def test_backtest_execution(self, mock_replay_class, mock_components, tmp_path):
        """Test complete backtest execution."""
        # Setup mock replay
        mock_replay_class.return_value = mock_components["replay"]

        engine = BacktestEngine(
            data_source=mock_components["data_source"],
            feature_pipeline=mock_components["feature_pipeline"],
            detectors=[mock_components["detector"]],
        )

        start_time = datetime.now(UTC) - timedelta(hours=2)
        end_time = datetime.now(UTC) - timedelta(hours=1)

        results = engine.run_backtest(
            symbol="BTCUSDT",
            exchange="binance",
            start_time=start_time,
            end_time=end_time,
            output_directory=tmp_path,
        )

        # Verify results structure
        assert isinstance(results, BacktestResults)
        assert results.symbol == "BTCUSDT"
        assert results.exchange == "binance"
        assert results.start_time == start_time
        assert results.end_time == end_time
        assert "TestDetector" in results.detector_names

        # Verify components were called
        mock_components["feature_pipeline"].compute_features.assert_called()
        mock_components["detector"].detect.assert_called()
        mock_components["replay"].replay_data.assert_called_once()

    def test_replay_statistics_calculation(self, mock_components):
        """Test replay statistics calculation."""
        engine = BacktestEngine(
            data_source=mock_components["data_source"],
            feature_pipeline=mock_components["feature_pipeline"],
            detectors=[mock_components["detector"]],
        )

        # Test replay stats calculation
        all_detections = {"TestDetector": []}
        all_orderbooks = [Mock() for _ in range(100)]
        all_trades = [Mock() for _ in range(500)]
        all_features = [{"feature1": 0.8}] * 100

        start_time = datetime.now(UTC) - timedelta(hours=2)
        end_time = datetime.now(UTC) - timedelta(hours=1)

        replay_stats = engine._execute_replay(
            "BTCUSDT",
            "binance",
            start_time,
            end_time,
            all_detections,
            all_orderbooks,
            all_trades,
            all_features,
        )

        assert "processed_orderbooks" in replay_stats
        assert "total_trades" in replay_stats
        assert "processing_errors" in replay_stats
        assert "total_time_seconds" in replay_stats

    def test_performance_calculation(
        self, mock_components, sample_detection_events, sample_ground_truth
    ):
        """Test performance metrics calculation."""
        engine = BacktestEngine(
            data_source=mock_components["data_source"],
            feature_pipeline=mock_components["feature_pipeline"],
            detectors=[mock_components["detector"]],
        )

        all_detections = {"TestDetector": sample_detection_events}
        replay_stats = {
            "processed_orderbooks": 1000,
            "time_range_hours": 24,
            "processing_rate_per_second": 50,
        }

        performance = engine._calculate_performance(
            all_detections, sample_ground_truth, replay_stats
        )

        assert "TestDetector" in performance
        assert "comparative_analysis" in performance

        detector_perf = performance["TestDetector"]
        assert "detection_frequency" in detector_perf
        assert "confidence_distribution" in detector_perf
        assert "temporal_distribution" in detector_perf
        assert "pattern_analysis" in detector_perf
