"""
Tests for the detection export module.
"""

import json
import tempfile
from datetime import datetime, UTC
from pathlib import Path

import pytest

from iceberg_detector.data.export import (
    DetectionExporter,
    DetectionExportItem,
    ExportFormat,
    ExportMetadata,
    create_detection_from_result,
)


class TestDetectionExportItem:
    """Tests for DetectionExportItem model."""
    
    def test_create_item(self):
        """Test creating an export item."""
        item = DetectionExportItem(
            id="det_abc123",
            timestamp=datetime.now(UTC),
            symbol="BTC-USDT",
            exchange="binance",
            side="bid",
            price_level=50000.0,
            visible_quantity=0.5,
            estimated_hidden_quantity=4.2,
            confidence=0.92,
        )
        
        assert item.symbol == "BTC-USDT"
        assert item.confidence == 0.92
    
    def test_to_csv_row(self):
        """Test CSV row conversion."""
        item = DetectionExportItem(
            id="det_123",
            timestamp=datetime(2024, 1, 15, 10, 30, 0, tzinfo=UTC),
            symbol="ETH-USDT",
            exchange="coinbase",
            side="ask",
            price_level=3500.0,
            visible_quantity=1.0,
            estimated_hidden_quantity=10.0,
            confidence=0.85,
            fill_ratio=0.75,
        )
        
        row = item.to_csv_row()
        
        assert row["id"] == "det_123"
        assert row["symbol"] == "ETH-USDT"
        assert row["price_level"] == 3500.0
        assert row["fill_ratio"] == 0.75


class TestDetectionExporter:
    """Tests for DetectionExporter."""
    
    @pytest.fixture
    def sample_detections(self):
        """Create sample detections for testing."""
        return [
            DetectionExportItem(
                id="det_001",
                timestamp=datetime(2024, 1, 15, 8, 0, 0, tzinfo=UTC),
                symbol="BTC-USDT",
                exchange="binance",
                side="bid",
                price_level=50000.0,
                visible_quantity=0.5,
                estimated_hidden_quantity=4.0,
                confidence=0.90,
            ),
            DetectionExportItem(
                id="det_002",
                timestamp=datetime(2024, 1, 15, 9, 0, 0, tzinfo=UTC),
                symbol="ETH-USDT",
                exchange="coinbase",
                side="ask",
                price_level=3500.0,
                visible_quantity=1.0,
                estimated_hidden_quantity=8.0,
                confidence=0.85,
            ),
            DetectionExportItem(
                id="det_003",
                timestamp=datetime(2024, 1, 15, 10, 0, 0, tzinfo=UTC),
                symbol="BTC-USDT",
                exchange="binance",
                side="ask",
                price_level=50100.0,
                visible_quantity=0.3,
                estimated_hidden_quantity=2.5,
                confidence=0.75,
            ),
        ]
    
    def test_add_detection(self, sample_detections):
        """Test adding detections."""
        exporter = DetectionExporter()
        exporter.add_detections(sample_detections)
        
        assert exporter.count == 3
    
    def test_filter_by_symbol(self, sample_detections):
        """Test filtering by symbol."""
        exporter = DetectionExporter(symbol="BTC-USDT")
        exporter.add_detections(sample_detections)
        
        assert exporter.count == 2
    
    def test_filter_by_exchange(self, sample_detections):
        """Test filtering by exchange."""
        exporter = DetectionExporter(exchange="coinbase")
        exporter.add_detections(sample_detections)
        
        assert exporter.count == 1
        
        for d in exporter.iter_detections():
            assert d.exchange == "coinbase"
    
    def test_to_json(self, sample_detections):
        """Test JSON export."""
        exporter = DetectionExporter(symbol="BTC-USDT")
        exporter.add_detections(sample_detections)
        
        json_str = exporter.to_json()
        data = json.loads(json_str)
        
        assert "export_metadata" in data
        assert "detections" in data
        assert data["export_metadata"]["total_detections"] == 2
        assert len(data["detections"]) == 2
    
    def test_to_csv(self, sample_detections):
        """Test CSV export."""
        exporter = DetectionExporter()
        exporter.add_detections(sample_detections)
        
        csv_str = exporter.to_csv()
        
        lines = csv_str.strip().split("\n")
        assert len(lines) == 4  # 1 header + 3 data rows
        
        # Check header
        assert "id" in lines[0]
        assert "timestamp" in lines[0]
        assert "confidence" in lines[0]
    
    def test_save_json(self, sample_detections):
        """Test saving to JSON file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "detections.json"
            
            exporter = DetectionExporter()
            exporter.add_detections(sample_detections)
            exporter.save_json(path)
            
            assert path.exists()
            
            with open(path) as f:
                data = json.load(f)
            
            assert len(data["detections"]) == 3
    
    def test_save_csv(self, sample_detections):
        """Test saving to CSV file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "detections.csv"
            
            exporter = DetectionExporter()
            exporter.add_detections(sample_detections)
            exporter.save_csv(path)
            
            assert path.exists()
            
            with open(path) as f:
                content = f.read()
            
            assert "det_001" in content
            assert "det_002" in content
            assert "det_003" in content
    
    def test_clear(self, sample_detections):
        """Test clearing detections."""
        exporter = DetectionExporter()
        exporter.add_detections(sample_detections)
        
        assert exporter.count == 3
        
        exporter.clear()
        
        assert exporter.count == 0


class TestCreateDetectionFromResult:
    """Tests for the factory function."""
    
    def test_create_from_mock_result(self):
        """Test creating export item from mock result."""
        class MockResult:
            timestamp = datetime(2024, 1, 15, 12, 0, 0, tzinfo=UTC)
            symbol = "SOL-USDT"
            exchange = "binance"
            side = "bid"
            price_level = 100.0
            visible_quantity = 10.0
            estimated_hidden_quantity = 50.0
            confidence = 0.88
            detection_method = "ml_ensemble"
        
        item = create_detection_from_result(MockResult())
        
        assert item.symbol == "SOL-USDT"
        assert item.confidence == 0.88
        assert item.detection_method == "ml_ensemble"
        assert item.id.startswith("det_")
    
    def test_create_with_custom_id(self):
        """Test creating with custom ID."""
        class MockResult:
            timestamp = datetime.now(UTC)
            symbol = "TEST"
            exchange = "test"
            side = "bid"
            price_level = 1.0
            visible_quantity = 1.0
            estimated_hidden_quantity = 1.0
            confidence = 0.5
        
        item = create_detection_from_result(MockResult(), detection_id="custom_123")
        
        assert item.id == "custom_123"
