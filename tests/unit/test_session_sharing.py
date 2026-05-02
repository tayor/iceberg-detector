"""Tests for session sharing utilities."""

from datetime import datetime, UTC

import pytest

from iceberg_detector.utils.session_sharing import (
    SessionURLEncoder,
    ViewState,
    create_share_url,
    parse_share_url,
)


def test_encode_decode_roundtrip():
    """Encoded URLs should decode back to the same state."""
    state = ViewState(
        symbol="BTC-USD",
        exchange="binance",
        panels=["depth", "heatmap"],
        zoom_level=1.2,
        confidence_threshold=0.7,
        shared_by="analyst",
    )

    url = SessionURLEncoder.encode(state)
    decoded = SessionURLEncoder.decode(url)

    assert decoded.symbol == "BTC-USD"
    assert decoded.exchange == "binance"
    assert decoded.panels == ["depth", "heatmap"]
    assert decoded.zoom_level == 1.2


def test_compressed_url_validation():
    """Compressed URLs should validate and decode correctly."""
    state = ViewState(
        symbol="ETH-USD",
        exchange="coinbase",
        panels=["depth", "orderbook", "trades", "heatmap"],
    )

    url = SessionURLEncoder.encode(state, compress=True)
    decoded = SessionURLEncoder.decode(url)

    assert decoded.symbol == "ETH-USD"
    assert decoded.exchange == "coinbase"

    valid, error = SessionURLEncoder.validate_url(url)
    assert valid is True
    assert error is None


def test_invalid_url_validation():
    """Invalid URLs should be rejected with error message."""
    valid, error = SessionURLEncoder.validate_url("https://example.com")

    assert valid is False
    assert "URL must start" in error

    with pytest.raises(ValueError):
        SessionURLEncoder.decode("https://iceberg-detector.app/view")


def test_create_share_url_helpers():
    """Helper functions should build and parse URLs."""
    start = datetime(2024, 1, 1, tzinfo=UTC)
    end = datetime(2024, 1, 1, 1, 0, tzinfo=UTC)

    url = create_share_url(
        symbol="SOL-USD",
        exchange="kraken",
        detection_id="det-1",
        time_from=start,
        time_to=end,
        zoom_level=1.1,
    )

    state = parse_share_url(url)

    assert state.symbol == "SOL-USD"
    assert state.detection_id == "det-1"
