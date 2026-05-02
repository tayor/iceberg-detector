"""Integration tests for backtesting framework.

These tests verify that backtesting components work together correctly
and produce meaningful results when processing realistic data scenarios.
"""

from datetime import datetime

import pytest

from iceberg_detector.backtesting import BacktestEngine, HistoricalDataReplay
from iceberg_detector.backtesting.metrics import PerformanceMetrics
from iceberg_detector.backtesting.validation import (
    GroundTruthLabeler,
    ValidationFramework,
)
from tests.mocks import (
    MockConfigManager,
    MockDataSource,
    MockDetector,
    MockFeaturePipeline,
    MockIcebergGenerator,
)


class TestBacktestingIntegration:
    """Integration tests for complete backtesting workflow."""

    @pytest.fixture
    def integrated_components(self):
        """Create integrated testing components."""
        # Generate realistic test data
        iceberg_gen = MockIcebergGenerator()
        orderbooks, trades = iceberg_gen.generate_iceberg_scenario(
            scenario_duration_minutes=120, iceberg_size=150000, visible_ratio=0.15
        )

        # Create components
        data_source = MockDataSource(orderbooks, trades)
        feature_pipeline = MockFeaturePipeline()
        detector = MockDetector(detection_rate=0.3, confidence_range=(0.6, 0.95))
        config = MockConfigManager()

        return {
            "data_source": data_source,
            "feature_pipeline": feature_pipeline,
            "detector": detector,
            "config": config,
            "orderbooks": orderbooks,
            "trades": trades,
        }

    def test_complete_backtest_workflow(self, integrated_components, tmp_path):
        """Test complete backtesting workflow with integrated components."""
        components = integrated_components

        # Create backtesting engine
        engine = BacktestEngine(
            data_source=components["data_source"],
            feature_pipeline=components["feature_pipeline"],
            detectors=[components["detector"]],
            config=components["config"],
        )

        # Define test period
        start_time = min(ob.timestamp for ob in components["orderbooks"])
        end_time = max(ob.timestamp for ob in components["orderbooks"])

        # Run backtest
        results = engine.run_backtest(
            symbol="BTCUSDT",
            exchange="binance",
            start_time=start_time,
            end_time=end_time,
            output_directory=tmp_path,
        )

        # Verify results structure
        assert results.backtest_id is not None
        assert results.symbol == "BTCUSDT"
        assert results.exchange == "binance"
        assert results.start_time == start_time
        assert results.end_time == end_time

        # Verify processing occurred
        replay_stats = results.replay_statistics
        assert replay_stats["processed_orderbooks"] > 0
        assert replay_stats["total_trades"] > 0
        assert replay_stats["processing_rate_per_second"] > 0

        # Verify detections were generated
        assert "MockDetector" in results.total_detections
        assert results.total_detections["MockDetector"] >= 0

        # Verify performance metrics
        assert "MockDetector" in results.performance_metrics
        perf = results.performance_metrics["MockDetector"]
        assert "total_detections" in perf
        assert "detection_rate_per_hour" in perf
        assert "confidence_distribution" in perf

        # Verify validation results
        validation = results.validation_results
        assert "consistency_analysis" in validation
        assert "false_positive_analysis" in validation

        # Verify output files were created
        results_dir = tmp_path / results.backtest_id
        assert results_dir.exists()
        assert (results_dir / "backtest_results.json").exists()
        assert (results_dir / "detections.json").exists()

    def test_backtesting_with_ground_truth(self, integrated_components, tmp_path):
        """Test backtesting with ground truth validation."""
        components = integrated_components

        # Create synthetic ground truth
        labeler = GroundTruthLabeler()

        # Generate some high-confidence detections first
        detector = MockDetector(detection_rate=1.0, confidence_range=(0.9, 0.99))
        sample_detections = []

        for ob in components["orderbooks"][:10]:  # Use first 10 orderbooks
            features = components["feature_pipeline"].compute_features(
                ob, components["trades"][:50]
            )
            detections = detector.detect(ob, features, components["trades"][:50])
            sample_detections.extend(detections)

        ground_truth = labeler.create_synthetic_ground_truth(sample_detections, 0.85)

        # Save ground truth to file
        import json

        gt_file = tmp_path / "ground_truth.json"
        with open(gt_file, "w") as f:
            serializable_gt = []
            for event in ground_truth:
                serializable_event = event.copy()
                if isinstance(serializable_event["timestamp"], datetime):
                    serializable_event["timestamp"] = serializable_event[
                        "timestamp"
                    ].isoformat()
                serializable_gt.append(serializable_event)
            json.dump({"events": serializable_gt}, f)

        # Create engine with different detector
        test_detector = MockDetector(detection_rate=0.4, confidence_range=(0.5, 0.9))
        engine = BacktestEngine(
            data_source=components["data_source"],
            feature_pipeline=components["feature_pipeline"],
            detectors=[test_detector],
            config=components["config"],
        )

        # Run backtest with ground truth
        start_time = min(ob.timestamp for ob in components["orderbooks"])
        end_time = max(ob.timestamp for ob in components["orderbooks"])

        results = engine.run_backtest(
            symbol="BTCUSDT",
            exchange="binance",
            start_time=start_time,
            end_time=end_time,
            output_directory=tmp_path,
            ground_truth_file=gt_file,
        )

        # Verify ground truth was processed
        assert results.ground_truth_available is True

        # Verify accuracy metrics are present
        perf = results.performance_metrics["MockDetector"]
        assert "precision" in perf
        assert "recall" in perf
        assert "f1_score" in perf
        assert "true_positives" in perf
        assert "false_positives" in perf
        assert "false_negatives" in perf

    def test_historical_data_replay_integration(self, integrated_components):
        """Test historical data replay with real data flow."""
        components = integrated_components

        replay_engine = HistoricalDataReplay(components["data_source"])

        start_time = min(ob.timestamp for ob in components["orderbooks"])
        end_time = max(ob.timestamp for ob in components["orderbooks"])

        # Collect replay data
        replay_data = list(
            replay_engine.replay_data(
                "BTCUSDT",
                "binance",
                start_time,
                end_time,
                batch_size=50,
                trade_history_seconds=300,
            )
        )

        assert len(replay_data) > 0

        # Verify data quality
        for orderbook, trades in replay_data:
            assert orderbook is not None
            assert orderbook.symbol == "BTCUSDT"
            assert orderbook.exchange == "binance"
            assert isinstance(trades, list)

            # Verify trades are within time window
            if trades:
                for trade in trades:
                    time_diff = abs(
                        (trade.timestamp - orderbook.timestamp).total_seconds()
                    )
                    assert time_diff <= 300  # Within 5-minute window

        # Verify replay statistics
        stats = replay_engine.get_replay_statistics()
        assert stats["total_orderbooks"] > 0
        assert stats["total_trades"] > 0

    def test_performance_metrics_integration(self, integrated_components):
        """Test performance metrics with realistic detection data."""
        components = integrated_components

        # Generate detection data
        detector = components["detector"]
        all_detections = []

        for i, orderbook in enumerate(components["orderbooks"][:50]):
            features = components["feature_pipeline"].compute_features(
                orderbook, components["trades"][:100]
            )
            detections = detector.detect(
                orderbook, features, components["trades"][:100]
            )
            all_detections.extend(detections)

        # Calculate performance metrics
        metrics_calc = PerformanceMetrics()
        replay_stats = {
            "processed_orderbooks": 50,
            "time_range_hours": 2.0,
            "total_trades": 100,
            "processing_rate_per_second": 25.0,
        }

        results = metrics_calc.calculate_detector_metrics(
            all_detections, [], replay_stats
        )

        # Verify comprehensive metrics
        assert "total_detections" in results
        assert "detection_rate_per_hour" in results
        assert "coverage_ratio" in results
        assert "temporal_analysis" in results
        assert "confidence_analysis" in results
        assert "pattern_analysis" in results

        # Verify calculated values are reasonable
        assert results["total_detections"] == len(all_detections)
        assert results["detection_rate_per_hour"] >= 0
        assert 0 <= results["coverage_ratio"] <= 1

        if all_detections:
            conf_analysis = results["confidence_analysis"]
            assert "mean_confidence" in conf_analysis
            assert 0 <= conf_analysis["mean_confidence"] <= 1

    def test_validation_framework_integration(self, integrated_components):
        """Test validation framework with realistic data."""
        components = integrated_components

        # Generate detection data from multiple mock detectors
        detector1 = MockDetector("Detector1", detection_rate=0.3)
        detector2 = MockDetector("Detector2", detection_rate=0.25)

        all_detections = {"Detector1": [], "Detector2": []}

        for orderbook in components["orderbooks"][:30]:
            features = components["feature_pipeline"].compute_features(
                orderbook, components["trades"][:50]
            )

            det1_results = detector1.detect(
                orderbook, features, components["trades"][:50]
            )
            det2_results = detector2.detect(
                orderbook, features, components["trades"][:50]
            )

            all_detections["Detector1"].extend(det1_results)
            all_detections["Detector2"].extend(det2_results)

        # Run validation framework
        validator = ValidationFramework()

        validation_results = validator.validate_detections(
            all_detections,
            components["orderbooks"][:30],
            components["trades"][:100],
            [
                components["feature_pipeline"].compute_features(
                    ob, components["trades"][:50]
                )
                for ob in components["orderbooks"][:30]
            ],
            [],  # No ground truth for this test
        )

        # Verify validation results structure
        assert "cross_validation" in validation_results
        assert "consistency_analysis" in validation_results
        assert "false_positive_analysis" in validation_results
        assert "market_context_validation" in validation_results
        assert "feature_correlation" in validation_results

        # Verify cross-validation with multiple detectors
        cv = validation_results["cross_validation"]
        if len(all_detections) >= 2:
            assert "consensus_analysis" in cv
            assert "Detector1_vs_Detector2" in cv or len(cv) > 1

        # Verify false positive analysis
        fp_analysis = validation_results["false_positive_analysis"]
        assert "Detector1" in fp_analysis
        assert "Detector2" in fp_analysis

        for detector_name, analysis in fp_analysis.items():
            assert "total_detections" in analysis
            assert "suspicious_ratio" in analysis
            assert "market_anomaly_ratio" in analysis

    def test_stress_test_integration(self, tmp_path):
        """Test backtesting under stress conditions."""
        from tests.mocks import MockMarketDataGenerator

        # Generate stress test data
        market_gen = MockMarketDataGenerator()
        orderbooks, trades = market_gen.generate_stress_test_data(
            data_points=1000, error_rate=0.05
        )

        # Create components
        data_source = MockDataSource(orderbooks, trades)
        feature_pipeline = MockFeaturePipeline(
            computation_delay=0.001
        )  # Fast computation
        detector = MockDetector(detection_rate=0.2)
        config = MockConfigManager()

        # Create engine
        engine = BacktestEngine(
            data_source=data_source,
            feature_pipeline=feature_pipeline,
            detectors=[detector],
            config=config,
        )

        # Run backtest
        start_time = min(ob.timestamp for ob in orderbooks)
        end_time = max(ob.timestamp for ob in orderbooks)

        results = engine.run_backtest(
            symbol="BTCUSDT",
            exchange="binance",
            start_time=start_time,
            end_time=end_time,
            output_directory=tmp_path,
        )

        # Verify system handled stress conditions
        replay_stats = results.replay_statistics
        assert replay_stats["processed_orderbooks"] > 0
        assert replay_stats["processing_errors"] >= 0  # Some errors expected

        # Verify error rate is reasonable
        error_rate = replay_stats["processing_errors"] / max(
            replay_stats["processed_orderbooks"], 1
        )
        assert error_rate < 0.2  # Less than 20% error rate even under stress

        # Verify performance degradation is reasonable
        assert replay_stats["processing_rate_per_second"] > 1  # At least 1 per second

    def test_multi_detector_comparison(self, integrated_components, tmp_path):
        """Test backtesting with multiple detectors for comparison."""
        components = integrated_components

        # Create multiple detectors with different characteristics
        detectors = [
            MockDetector(
                "Conservative", detection_rate=0.1, confidence_range=(0.8, 0.95)
            ),
            MockDetector("Aggressive", detection_rate=0.4, confidence_range=(0.5, 0.8)),
            MockDetector("Balanced", detection_rate=0.25, confidence_range=(0.6, 0.9)),
        ]

        # Create engine
        engine = BacktestEngine(
            data_source=components["data_source"],
            feature_pipeline=components["feature_pipeline"],
            detectors=detectors,
            config=components["config"],
        )

        # Run backtest
        start_time = min(ob.timestamp for ob in components["orderbooks"])
        end_time = max(ob.timestamp for ob in components["orderbooks"])

        results = engine.run_backtest(
            symbol="BTCUSDT",
            exchange="binance",
            start_time=start_time,
            end_time=end_time,
            output_directory=tmp_path,
        )

        # Verify all detectors were run
        assert len(results.detector_names) == 3
        assert "Conservative" in results.detector_names
        assert "Aggressive" in results.detector_names
        assert "Balanced" in results.detector_names

        # Verify different detection counts (based on detection rates)
        conservative_count = results.total_detections["Conservative"]
        aggressive_count = results.total_detections["Aggressive"]
        balanced_count = results.total_detections["Balanced"]

        # Aggressive should generally detect more than conservative
        # (though randomness might occasionally violate this)
        total_processed = results.replay_statistics["processed_orderbooks"]
        if total_processed > 10:  # Only check if we have sufficient data
            conservative_rate = conservative_count / total_processed
            aggressive_rate = aggressive_count / total_processed
            assert aggressive_rate >= conservative_rate * 0.5  # At least half as much

        # Verify comparative analysis was performed
        perf_metrics = results.performance_metrics
        assert "comparative_analysis" in perf_metrics

        comparative = perf_metrics["comparative_analysis"]
        assert "detection_overlap" in comparative

    def test_feature_pipeline_integration(self, integrated_components):
        """Test feature pipeline integration with realistic data flow."""
        components = integrated_components
        pipeline = components["feature_pipeline"]

        # Process multiple order books and trades
        feature_sequence = []
        for i, orderbook in enumerate(components["orderbooks"][:20]):
            # Get relevant trades for this timepoint
            relevant_trades = [
                t
                for t in components["trades"]
                if abs((t.timestamp - orderbook.timestamp).total_seconds()) <= 300
            ]

            features = pipeline.compute_features(orderbook, relevant_trades)
            feature_sequence.append(features)

            # Verify feature structure
            assert isinstance(features, dict)
            assert len(features) > 0

            # Verify feature values are reasonable
            for name, value in features.items():
                assert isinstance(value, (int, float))
                if "probability" in name:
                    assert 0.0 <= value <= 1.0

        # Verify feature consistency across sequence
        assert len(feature_sequence) == 20
        feature_names = set(feature_sequence[0].keys())

        for features in feature_sequence[1:]:
            assert set(features.keys()) == feature_names  # Same feature names

        # Verify computation statistics
        assert pipeline.computation_count == 20
