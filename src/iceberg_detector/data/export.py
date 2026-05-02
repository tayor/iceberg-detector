"""
Detection export module for iceberg detector.

Provides functionality to export detection results to JSON and CSV formats
for external analysis, research, and reporting.
"""

from __future__ import annotations

import csv
import json
import io
from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Iterator

from pydantic import BaseModel, Field


class ExportFormat(str, Enum):
    """Supported export formats."""
    JSON = "json"
    CSV = "csv"


@dataclass
class ExportMetadata:
    """Metadata about the export."""
    
    generated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    symbol: Optional[str] = None
    exchange: Optional[str] = None
    time_range_start: Optional[datetime] = None
    time_range_end: Optional[datetime] = None
    total_detections: int = 0
    export_format: ExportFormat = ExportFormat.JSON
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "generated_at": self.generated_at.isoformat(),
            "symbol": self.symbol,
            "exchange": self.exchange,
            "time_range": {
                "start": self.time_range_start.isoformat() if self.time_range_start else None,
                "end": self.time_range_end.isoformat() if self.time_range_end else None,
            },
            "total_detections": self.total_detections,
            "format": self.export_format.value,
        }


class DetectionExportItem(BaseModel):
    """A single detection for export."""
    
    id: str = Field(description="Unique detection ID")
    timestamp: datetime = Field(description="Detection timestamp")
    symbol: str = Field(description="Trading symbol")
    exchange: str = Field(description="Exchange name")
    side: str = Field(description="Order side (bid/ask)")
    price_level: float = Field(description="Price level of iceberg")
    visible_quantity: float = Field(description="Visible order quantity")
    estimated_hidden_quantity: float = Field(description="Estimated hidden quantity")
    confidence: float = Field(ge=0, le=1, description="Detection confidence (0-1)")
    detection_method: str = Field(default="ensemble", description="Detection method used")
    
    # Optional detailed features
    fill_ratio: Optional[float] = Field(default=None)
    replenishment_time_ms: Optional[int] = Field(default=None)
    volume_consistency_score: Optional[float] = Field(default=None)
    order_book_imbalance: Optional[float] = Field(default=None)
    
    def to_csv_row(self) -> dict[str, Any]:
        """Convert to flat CSV row."""
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "symbol": self.symbol,
            "exchange": self.exchange,
            "side": self.side,
            "price_level": self.price_level,
            "visible_quantity": self.visible_quantity,
            "estimated_hidden_quantity": self.estimated_hidden_quantity,
            "confidence": self.confidence,
            "detection_method": self.detection_method,
            "fill_ratio": self.fill_ratio,
            "replenishment_time_ms": self.replenishment_time_ms,
            "volume_consistency_score": self.volume_consistency_score,
            "order_book_imbalance": self.order_book_imbalance,
        }


class DetectionExporter:
    """
    Exports detection results to various formats.
    
    Supports:
    - JSON export with metadata
    - CSV export for spreadsheet analysis
    - Streaming export for large datasets
    """
    
    CSV_COLUMNS = [
        "id",
        "timestamp",
        "symbol",
        "exchange",
        "side",
        "price_level",
        "visible_quantity",
        "estimated_hidden_quantity",
        "confidence",
        "detection_method",
        "fill_ratio",
        "replenishment_time_ms",
        "volume_consistency_score",
        "order_book_imbalance",
    ]
    
    def __init__(
        self,
        symbol: Optional[str] = None,
        exchange: Optional[str] = None,
        time_start: Optional[datetime] = None,
        time_end: Optional[datetime] = None,
    ) -> None:
        """
        Initialize exporter with optional filters.
        
        Args:
            symbol: Filter by symbol
            exchange: Filter by exchange
            time_start: Filter by start time
            time_end: Filter by end time
        """
        self._symbol = symbol
        self._exchange = exchange
        self._time_start = time_start
        self._time_end = time_end
        self._detections: list[DetectionExportItem] = []
    
    def add_detection(self, detection: DetectionExportItem) -> None:
        """Add a detection to the export."""
        # Apply filters
        if self._symbol and detection.symbol.upper() != self._symbol.upper():
            return
        if self._exchange and detection.exchange.lower() != self._exchange.lower():
            return
        if self._time_start and detection.timestamp < self._time_start:
            return
        if self._time_end and detection.timestamp > self._time_end:
            return
            
        self._detections.append(detection)
    
    def add_detections(self, detections: list[DetectionExportItem]) -> None:
        """Add multiple detections."""
        for d in detections:
            self.add_detection(d)
    
    def _create_metadata(self, fmt: ExportFormat) -> ExportMetadata:
        """Create export metadata."""
        return ExportMetadata(
            symbol=self._symbol,
            exchange=self._exchange,
            time_range_start=self._time_start,
            time_range_end=self._time_end,
            total_detections=len(self._detections),
            export_format=fmt,
        )
    
    def to_json(self, pretty: bool = True) -> str:
        """
        Export detections to JSON string.
        
        Args:
            pretty: Use indentation for readability
        
        Returns:
            JSON string
        """
        metadata = self._create_metadata(ExportFormat.JSON)
        
        data = {
            "export_metadata": metadata.to_dict(),
            "detections": [d.model_dump() for d in self._detections],
        }
        
        # Custom serializer for datetime
        def json_serializer(obj: Any) -> str:
            if isinstance(obj, datetime):
                return obj.isoformat()
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
        
        return json.dumps(
            data,
            indent=2 if pretty else None,
            default=json_serializer,
        )
    
    def to_csv(self) -> str:
        """
        Export detections to CSV string.
        
        Returns:
            CSV string with header row
        """
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=self.CSV_COLUMNS)
        writer.writeheader()
        
        for detection in self._detections:
            writer.writerow(detection.to_csv_row())
        
        return output.getvalue()
    
    def save_json(self, path: Path, pretty: bool = True) -> None:
        """Save detections to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write(self.to_json(pretty=pretty))
    
    def save_csv(self, path: Path) -> None:
        """Save detections to CSV file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            f.write(self.to_csv())
    
    def export(
        self,
        path: Path,
        format: ExportFormat = ExportFormat.JSON,
    ) -> None:
        """
        Export to file with automatic format detection.
        
        Args:
            path: Output file path
            format: Export format (or detect from extension)
        """
        if format == ExportFormat.CSV:
            self.save_csv(path)
        else:
            self.save_json(path)
    
    def clear(self) -> None:
        """Clear all stored detections."""
        self._detections.clear()
    
    @property
    def count(self) -> int:
        """Get number of detections stored."""
        return len(self._detections)
    
    def iter_detections(self) -> Iterator[DetectionExportItem]:
        """Iterate over stored detections."""
        return iter(self._detections)


def create_detection_from_result(
    result: Any,
    detection_id: Optional[str] = None,
) -> DetectionExportItem:
    """
    Create an export item from a DetectionResult.
    
    Args:
        result: Detection result object
        detection_id: Optional custom ID (auto-generated if not provided)
    
    Returns:
        DetectionExportItem ready for export
    """
    import hashlib
    
    # Generate ID from content if not provided
    if not detection_id:
        content = f"{getattr(result, 'timestamp', datetime.now(UTC))}-{getattr(result, 'symbol', '')}"
        detection_id = f"det_{hashlib.md5(content.encode()).hexdigest()[:12]}"
    
    return DetectionExportItem(
        id=detection_id,
        timestamp=getattr(result, "timestamp", datetime.now(UTC)),
        symbol=getattr(result, "symbol", "UNKNOWN"),
        exchange=getattr(result, "exchange", "unknown"),
        side=getattr(result, "side", "bid"),
        price_level=getattr(result, "price_level", 0.0),
        visible_quantity=getattr(result, "visible_quantity", 0.0),
        estimated_hidden_quantity=getattr(result, "estimated_hidden_quantity", 0.0),
        confidence=getattr(result, "confidence", 0.0),
        detection_method=getattr(result, "detection_method", "ensemble"),
        fill_ratio=getattr(result, "fill_ratio", None),
        replenishment_time_ms=getattr(result, "replenishment_time_ms", None),
        volume_consistency_score=getattr(result, "volume_consistency_score", None),
        order_book_imbalance=getattr(result, "order_book_imbalance", None),
    )
