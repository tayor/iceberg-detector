"""Compatibility tests for the legacy feature extractor import path."""

from decimal import Decimal

from iceberg_detector.features.extractors import FeatureExtractor


def test_feature_extractor_legacy_api() -> None:
    """Legacy extractor should expose expected keys for downstream consumers."""
    extractor = FeatureExtractor()
    features = extractor.extract_features(
        [
            {
                "bid_price": Decimal("50000"),
                "ask_price": Decimal("50010"),
                "bid_volume": Decimal("12"),
                "ask_volume": Decimal("8"),
            }
        ],
        [{"volume": Decimal("1.2")}, {"volume": Decimal("2.5")}],
    )

    assert features["spread"] == Decimal("10")
    assert float(features["volume_imbalance"]) > 0
    assert "hidden_order_probability" in features


def test_feature_extractor_empty_payload() -> None:
    """Extractor should gracefully handle empty inputs."""
    extractor = FeatureExtractor()
    assert extractor.extract_features([]) == {}
