"""Tests for ensemble detector behavior in the detection engine."""

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from iceberg_detector.models.detection import (
    BaseDetector,
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    IcebergPattern,
)
from iceberg_detector.models.engine import EnsembleVoteDetector


class _FakeDetector(BaseDetector):
    def __init__(self, name: str, detections: list[DetectionEvent]):
        super().__init__(name)
        self._detections = detections

    def detect(
        self,
        orderbook: Any,
        features: dict[str, float],
        trade_history: list[Any],
    ) -> list[DetectionEvent]:
        _ = (orderbook, features, trade_history)
        return list(self._detections)

    def get_detection_statistics(self) -> dict[str, Any]:
        return {"detector_name": self.name, "detections": len(self._detections)}


def _detection(
    detection_id: str,
    method: DetectionMethod,
    confidence_score: float,
    pattern: IcebergPattern,
    price: str = "50000",
) -> DetectionEvent:
    return DetectionEvent(
        detection_id=detection_id,
        timestamp=datetime.now(UTC),
        symbol="BTCUSDT",
        exchange="binance",
        method=method,
        confidence=DetectionConfidence.HIGH,
        confidence_score=confidence_score,
        side=BookSide.BID,
        estimated_size=Decimal("12000"),
        visible_size=Decimal("2500"),
        price_level=Decimal(price),
        patterns=[pattern],
        pattern_scores={pattern.value: confidence_score},
        market_context={"spread_bps": 2.3},
        supporting_features={"volume_clustering_iceberg_probability": confidence_score},
        model_outputs={"score": confidence_score},
    )


def test_ensemble_consensus_filters_single_votes() -> None:
    rf_event = _detection(
        detection_id="rf-1",
        method=DetectionMethod.RANDOM_FOREST,
        confidence_score=0.82,
        pattern=IcebergPattern.VOLUME_CLUSTERING,
    )

    ensemble = EnsembleVoteDetector(
        detectors={
            DetectionMethod.RANDOM_FOREST: _FakeDetector("rf", [rf_event]),
            DetectionMethod.LSTM: _FakeDetector("lstm", []),
        },
        min_consensus=2,
    )

    detections = ensemble.detect(orderbook=object(), features={}, trade_history=[])
    assert detections == []


def test_ensemble_merges_events_from_multiple_models() -> None:
    rf_event = _detection(
        detection_id="rf-1",
        method=DetectionMethod.RANDOM_FOREST,
        confidence_score=0.85,
        pattern=IcebergPattern.VOLUME_CLUSTERING,
    )
    lstm_event = _detection(
        detection_id="lstm-1",
        method=DetectionMethod.LSTM,
        confidence_score=0.75,
        pattern=IcebergPattern.TIME_PERSISTENCE,
    )

    ensemble = EnsembleVoteDetector(
        detectors={
            DetectionMethod.RANDOM_FOREST: _FakeDetector("rf", [rf_event]),
            DetectionMethod.LSTM: _FakeDetector("lstm", [lstm_event]),
        },
        min_consensus=2,
    )

    detections = ensemble.detect(orderbook=object(), features={}, trade_history=[])

    assert len(detections) == 1
    merged = detections[0]
    assert merged.method == DetectionMethod.ENSEMBLE
    assert merged.confidence_score == (0.85 + 0.75) / 2
    assert IcebergPattern.VOLUME_CLUSTERING in merged.patterns
    assert IcebergPattern.TIME_PERSISTENCE in merged.patterns
    assert merged.model_outputs["ensemble_votes"] == 2
    assert sorted(merged.model_outputs["ensemble_source_methods"]) == [
        "lstm",
        "random_forest",
    ]
