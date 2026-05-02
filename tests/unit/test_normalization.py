"""Unit tests for data normalization pipeline."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock

import pytest

from iceberg_detector.data import (
    HeartbeatEvent,
    MarketDataEvent,
    OrderBook,
    Trade,
    TradeType,
)
from iceberg_detector.data.ingestion import DataNormalizer
from iceberg_detector.data.normalization import (
    BasicQualityController,
    DataQualityLevel,
    NormalizationConfig,
    NormalizationPipeline,
    NormalizationStats,
    NormalizedData,
    QualityAssessment,
    TimeFilter,
)


class MockNormalizer(DataNormalizer):
    """Mock normalizer for testing."""

    def normalize_order_book(self, raw_data: dict[str, Any]) -> OrderBook:
        order_book = OrderBook(
            symbol=raw_data.get("symbol", "BTCUSDT"),
            exchange=raw_data.get("exchange", "binance"),
            timestamp=datetime.now(UTC),
        )
        # Add some levels to make it valid
        order_book.bids.add_level(Decimal("50000"), Decimal("0.1"))
        order_book.asks.add_level(Decimal("50001"), Decimal("0.2"))
        return order_book

    def normalize_trade(self, raw_data: dict[str, Any]) -> Trade:
        return Trade(
            trade_id=raw_data.get("id", "123"),
            symbol=raw_data.get("symbol", "BTCUSDT"),
            price=Decimal(str(raw_data.get("price", 50000))),
            size=Decimal(str(raw_data.get("size", 0.1))),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
            exchange=raw_data.get("exchange", "binance"),
        )

    def normalize_event(self, raw_data: dict[str, Any]) -> MarketDataEvent:
        return HeartbeatEvent(
            symbol=raw_data.get("symbol", "BTCUSDT"),
            exchange=raw_data.get("exchange", "binance"),
            timestamp=datetime.now(UTC),
        )

    def validate_data(self, data) -> bool:
        return True


class TestNormalizationConfig:
    """Test normalization configuration."""

    def test_default_config(self):
        """Test default configuration values."""
        config = NormalizationConfig()

        assert config.strict_validation is True
        assert config.drop_invalid_data is True
        assert config.max_price_deviation == 0.1
        assert config.min_order_size == Decimal("0.00000001")
        assert config.max_order_size is None
        assert config.enable_deduplication is True
        assert config.enable_sequence_validation is True
        assert config.timestamp_tolerance_ms == 1000
        assert config.batch_size == 1000
        assert config.max_queue_size == 10000

    def test_custom_config(self):
        """Test custom configuration values."""
        config = NormalizationConfig(
            strict_validation=False,
            drop_invalid_data=False,
            max_price_deviation=0.05,
            min_order_size=Decimal("0.001"),
            max_order_size=Decimal("1000"),
            enable_deduplication=False,
            batch_size=500,
        )

        assert config.strict_validation is False
        assert config.drop_invalid_data is False
        assert config.max_price_deviation == 0.05
        assert config.min_order_size == Decimal("0.001")
        assert config.max_order_size == Decimal("1000")
        assert config.enable_deduplication is False
        assert config.batch_size == 500


class TestNormalizationStats:
    """Test normalization statistics."""

    def test_stats_initialization(self):
        """Test stats initialization."""
        stats = NormalizationStats()

        assert stats.total_processed == 0
        assert stats.successful_normalizations == 0
        assert stats.failed_normalizations == 0
        assert stats.duplicates_removed == 0
        assert stats.quality_issues == 0
        assert stats.sequence_errors == 0
        assert stats.success_rate == 0.0
        assert stats.failure_rate == 0.0

    def test_stats_calculations(self):
        """Test statistics calculations."""
        stats = NormalizationStats(
            total_processed=100,
            successful_normalizations=80,
            failed_normalizations=15,
            duplicates_removed=5,
        )

        assert stats.success_rate == 80.0
        assert stats.failure_rate == 15.0


class TestQualityAssessment:
    """Test quality assessment."""

    def test_quality_assessment_high(self):
        """Test high quality assessment."""
        assessment = QualityAssessment(
            level=DataQualityLevel.HIGH, issues=[], warnings=[]
        )

        assert assessment.is_valid is True
        assert assessment.has_issues is False

    def test_quality_assessment_invalid(self):
        """Test invalid quality assessment."""
        assessment = QualityAssessment(
            level=DataQualityLevel.INVALID,
            issues=["Missing required field"],
            warnings=["Unusual value"],
        )

        assert assessment.is_valid is False
        assert assessment.has_issues is True

    def test_quality_assessment_warnings_only(self):
        """Test quality assessment with only warnings."""
        assessment = QualityAssessment(
            level=DataQualityLevel.MEDIUM, issues=[], warnings=["Unusual spread"]
        )

        assert assessment.is_valid is True
        assert assessment.has_issues is True


class TestTimeFilter:
    """Test time filter."""

    def test_time_filter_no_limits(self):
        """Test time filter with no limits."""
        filter_obj = TimeFilter()

        raw_data = {"symbol": "BTCUSDT", "timestamp": "2023-01-01T12:00:00.000Z"}
        assert filter_obj.should_process(raw_data, "binance") is True

    def test_time_filter_within_range(self):
        """Test data within time range."""
        start_time = datetime(2023, 1, 1, tzinfo=UTC)
        end_time = datetime(2023, 1, 31, tzinfo=UTC)
        filter_obj = TimeFilter(start_time, end_time)

        raw_data = {"timestamp": "2023-01-15T12:00:00.000Z"}
        assert filter_obj.should_process(raw_data, "binance") is True

    def test_time_filter_before_range(self):
        """Test data before time range."""
        start_time = datetime(2023, 1, 1, tzinfo=UTC)
        filter_obj = TimeFilter(start_time=start_time)

        raw_data = {"timestamp": "2022-12-31T12:00:00.000Z"}
        assert filter_obj.should_process(raw_data, "binance") is False

    def test_time_filter_after_range(self):
        """Test data after time range."""
        end_time = datetime(2023, 1, 31, tzinfo=UTC)
        filter_obj = TimeFilter(end_time=end_time)

        raw_data = {"timestamp": "2023-02-01T12:00:00.000Z"}
        assert filter_obj.should_process(raw_data, "binance") is False

    def test_time_filter_unix_timestamp(self):
        """Test time filter with Unix timestamp."""
        start_time = datetime(2023, 1, 1, tzinfo=UTC)
        filter_obj = TimeFilter(start_time=start_time)

        # Unix timestamp for 2023-01-15 12:00:00 UTC
        raw_data = {"timestamp": 1673784000}
        assert filter_obj.should_process(raw_data, "binance") is True

    def test_time_filter_no_timestamp(self):
        """Test time filter with no timestamp in data."""
        filter_obj = TimeFilter()

        raw_data = {"symbol": "BTCUSDT"}
        assert filter_obj.should_process(raw_data, "binance") is True

    def test_time_filter_invalid_timestamp(self):
        """Test time filter with invalid timestamp."""
        filter_obj = TimeFilter()

        raw_data = {"timestamp": "invalid"}
        assert filter_obj.should_process(raw_data, "binance") is True


class TestBasicQualityController:
    """Test basic quality controller."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return NormalizationConfig()

    @pytest.fixture
    def quality_controller(self, config):
        """Create quality controller."""
        return BasicQualityController(config)

    def test_assess_order_book_high_quality(self, quality_controller):
        """Test high quality order book assessment."""
        order_book = OrderBook(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )
        order_book.bids.add_level(Decimal("50000"), Decimal("0.1"))
        order_book.asks.add_level(Decimal("50001"), Decimal("0.2"))

        assessment = quality_controller.assess_quality(order_book)

        assert assessment.level == DataQualityLevel.HIGH
        assert len(assessment.issues) == 0
        assert assessment.is_valid is True

    def test_assess_order_book_crossed(self, quality_controller):
        """Test crossed order book assessment."""
        order_book = OrderBook(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )
        order_book.bids.add_level(Decimal("50002"), Decimal("0.1"))  # Higher than ask
        order_book.asks.add_level(Decimal("50001"), Decimal("0.2"))

        assessment = quality_controller.assess_quality(order_book)

        assert assessment.level == DataQualityLevel.INVALID
        assert "Crossed order book" in " ".join(assessment.issues)

    def test_assess_order_book_empty(self, quality_controller):
        """Test empty order book assessment."""
        order_book = OrderBook(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )

        assessment = quality_controller.assess_quality(order_book)

        assert assessment.level == DataQualityLevel.INVALID
        assert "completely empty" in " ".join(assessment.issues)

    def test_assess_order_book_missing_fields(self, quality_controller):
        """Test order book with missing fields."""
        order_book = OrderBook(
            symbol="", exchange="binance", timestamp=datetime.now(UTC)  # Empty symbol
        )
        order_book.bids.add_level(Decimal("50000"), Decimal("0.1"))

        assessment = quality_controller.assess_quality(order_book)

        assert assessment.level == DataQualityLevel.INVALID
        assert "Missing symbol" in assessment.issues

    def test_assess_trade_high_quality(self, quality_controller):
        """Test high quality trade assessment."""
        trade = Trade(
            trade_id="123",
            symbol="BTCUSDT",
            price=Decimal("50000"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

        assessment = quality_controller.assess_quality(trade)

        assert assessment.level == DataQualityLevel.HIGH
        assert len(assessment.issues) == 0
        assert assessment.is_valid is True

    def test_assess_trade_missing_fields(self, quality_controller):
        """Test trade with missing fields."""
        trade = Trade(
            trade_id="",  # Empty trade ID
            symbol="BTCUSDT",
            price=Decimal("50000"),
            size=Decimal("0.1"),
            side=TradeType.BUY,
            timestamp=datetime.now(UTC),
            exchange="binance",
        )

        assessment = quality_controller.assess_quality(trade)

        assert assessment.level == DataQualityLevel.INVALID
        assert "Missing trade ID" in assessment.issues

    def test_assess_event_high_quality(self, quality_controller):
        """Test high quality event assessment."""
        event = HeartbeatEvent(
            symbol="BTCUSDT", exchange="binance", timestamp=datetime.now(UTC)
        )

        assessment = quality_controller.assess_quality(event)

        assert assessment.level == DataQualityLevel.HIGH
        assert len(assessment.issues) == 0


class TestNormalizationPipeline:
    """Test normalization pipeline."""

    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return NormalizationConfig()

    @pytest.fixture
    def pipeline(self, config):
        """Create normalization pipeline."""
        return NormalizationPipeline(config)

    @pytest.fixture
    def mock_normalizer(self):
        """Create mock normalizer."""
        return MockNormalizer()

    def test_pipeline_initialization(self, pipeline, config):
        """Test pipeline initialization."""
        assert pipeline.config == config
        assert len(pipeline.normalizers) == 0
        assert len(pipeline.filters) == 0
        assert isinstance(pipeline.quality_controller, BasicQualityController)
        assert isinstance(pipeline.stats, NormalizationStats)

    def test_register_normalizer(self, pipeline, mock_normalizer):
        """Test registering normalizer."""
        pipeline.register_normalizer("binance", mock_normalizer)

        assert "binance" in pipeline.normalizers
        assert pipeline.normalizers["binance"] == mock_normalizer
        assert "binance" in pipeline.list_normalizers()

    def test_add_filter(self, pipeline):
        """Test adding filter."""
        time_filter = TimeFilter()
        pipeline.add_filter(time_filter)

        assert len(pipeline.filters) == 1
        assert pipeline.filters[0] == time_filter
        assert "TimeFilter" in pipeline.list_filters()

    def test_normalize_order_book_success(self, pipeline, mock_normalizer):
        """Test successful order book normalization."""
        pipeline.register_normalizer("binance", mock_normalizer)

        raw_data = {"symbol": "BTCUSDT", "exchange": "binance"}
        result = pipeline.normalize_order_book(raw_data, "binance")

        assert result is not None
        assert isinstance(result, NormalizedData)
        assert isinstance(result.data, OrderBook)
        assert result.source == "binance"
        assert result.quality.is_valid
        assert pipeline.stats.total_processed == 1
        assert pipeline.stats.successful_normalizations == 1

    def test_normalize_order_book_no_normalizer(self, pipeline):
        """Test order book normalization without normalizer."""
        raw_data = {"symbol": "BTCUSDT"}
        result = pipeline.normalize_order_book(raw_data, "unknown")

        assert result is None
        assert pipeline.stats.total_processed == 1
        assert pipeline.stats.failed_normalizations == 1

    def test_normalize_trade_success(self, pipeline, mock_normalizer):
        """Test successful trade normalization."""
        pipeline.register_normalizer("binance", mock_normalizer)

        raw_data = {"id": "123", "symbol": "BTCUSDT", "price": 50000, "size": 0.1}
        result = pipeline.normalize_trade(raw_data, "binance")

        assert result is not None
        assert isinstance(result.data, Trade)
        assert result.data.trade_id == "123"
        assert result.quality.is_valid

    def test_normalize_event_success(self, pipeline, mock_normalizer):
        """Test successful event normalization."""
        pipeline.register_normalizer("binance", mock_normalizer)

        raw_data = {"type": "heartbeat", "symbol": "BTCUSDT"}
        result = pipeline.normalize_event(raw_data, "binance")

        assert result is not None
        assert isinstance(result.data, MarketDataEvent)
        assert result.quality.is_valid

    def test_deduplication(self, pipeline, mock_normalizer):
        """Test deduplication functionality."""
        pipeline.register_normalizer("binance", mock_normalizer)

        raw_data = {"symbol": "BTCUSDT", "exchange": "binance"}

        # First normalization should succeed
        result1 = pipeline.normalize_order_book(raw_data, "binance")
        assert result1 is not None

        # Second normalization of same data should be deduplicated
        result2 = pipeline.normalize_order_book(raw_data, "binance")
        assert result2 is None
        assert pipeline.stats.duplicates_removed == 1

    def test_deduplication_disabled(self, mock_normalizer):
        """Test pipeline with deduplication disabled."""
        config = NormalizationConfig(enable_deduplication=False)
        pipeline = NormalizationPipeline(config)
        pipeline.register_normalizer("binance", mock_normalizer)

        raw_data = {"symbol": "BTCUSDT", "exchange": "binance"}

        # Both normalizations should succeed
        result1 = pipeline.normalize_order_book(raw_data, "binance")
        result2 = pipeline.normalize_order_book(raw_data, "binance")

        assert result1 is not None
        assert result2 is not None
        assert pipeline.stats.duplicates_removed == 0

    def test_filter_application(self, pipeline, mock_normalizer):
        """Test filter application."""
        pipeline.register_normalizer("binance", mock_normalizer)

        # Add time filter that rejects all data
        start_time = datetime(2025, 1, 1, tzinfo=UTC)  # Future date
        time_filter = TimeFilter(start_time=start_time)
        pipeline.add_filter(time_filter)

        raw_data = {"symbol": "BTCUSDT", "timestamp": "2023-01-01T12:00:00.000Z"}
        result = pipeline.normalize_order_book(raw_data, "binance")

        assert result is None  # Should be filtered out

    def test_invalid_data_drop(self, pipeline):
        """Test dropping invalid data."""
        # Create a normalizer that produces invalid data
        bad_normalizer = MockNormalizer()
        original_normalize = bad_normalizer.normalize_order_book

        def bad_normalize(raw_data):
            order_book = original_normalize(raw_data)
            # Create invalid order book by clearing required fields
            order_book.symbol = ""
            return order_book

        bad_normalizer.normalize_order_book = bad_normalize
        pipeline.register_normalizer("binance", bad_normalizer)

        raw_data = {"symbol": "BTCUSDT"}
        result = pipeline.normalize_order_book(raw_data, "binance")

        assert result is None  # Should be dropped
        assert pipeline.stats.quality_issues == 1
        assert pipeline.stats.failed_normalizations == 1

    def test_invalid_data_keep(self, mock_normalizer):
        """Test keeping invalid data when configured."""
        config = NormalizationConfig(drop_invalid_data=False)
        pipeline = NormalizationPipeline(config)
        pipeline.register_normalizer("binance", mock_normalizer)

        # Modify normalizer to produce invalid data but still return it
        original_normalize = mock_normalizer.normalize_order_book

        def bad_normalize(raw_data):
            order_book = original_normalize(raw_data)
            order_book.symbol = ""  # Make it invalid
            return order_book

        mock_normalizer.normalize_order_book = bad_normalize

        raw_data = {"symbol": "BTCUSDT"}
        result = pipeline.normalize_order_book(raw_data, "binance")

        assert result is not None  # Should be kept despite being invalid
        assert not result.quality.is_valid
        assert pipeline.stats.quality_issues == 1

    def test_stats_reset(self, pipeline, mock_normalizer):
        """Test resetting statistics."""
        pipeline.register_normalizer("binance", mock_normalizer)

        raw_data = {"symbol": "BTCUSDT"}
        pipeline.normalize_order_book(raw_data, "binance")

        assert pipeline.stats.total_processed == 1

        pipeline.reset_stats()

        assert pipeline.stats.total_processed == 0
        assert pipeline.stats.successful_normalizations == 0

    def test_normalization_exception_handling(self, pipeline):
        """Test handling of normalization exceptions."""
        # Create a normalizer that throws exceptions
        bad_normalizer = MockNormalizer()
        bad_normalizer.normalize_order_book = MagicMock(
            side_effect=ValueError("Test error")
        )

        pipeline.register_normalizer("binance", bad_normalizer)

        raw_data = {"symbol": "BTCUSDT"}
        result = pipeline.normalize_order_book(raw_data, "binance")

        assert result is None
        assert pipeline.stats.failed_normalizations == 1
