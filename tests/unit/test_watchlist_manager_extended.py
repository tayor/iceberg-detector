"""Extended tests for watchlist manager behavior."""

from dataclasses import dataclass

from iceberg_detector.watchlist import AlertType, WatchlistManager


@dataclass
class DummyDetection:
    exchange: str
    symbol: str
    confidence: float
    price_level: float


def test_update_symbol_alerts():
    """Updating alert settings should persist on the watchlist symbol."""
    manager = WatchlistManager()
    manager.add_symbol("BTC-USDT", "binance")

    success, _ = manager.update_symbol_alerts(
        "binance",
        "BTC-USDT",
        enabled=False,
        min_confidence=0.9,
        alert_types=[AlertType.DESKTOP, AlertType.SOUND],
    )

    assert success
    symbol = manager.watchlist.get_symbol("binance:BTC-USDT")
    assert symbol is not None
    assert symbol.alerts_enabled is False
    assert symbol.min_confidence_threshold == 0.9
    assert AlertType.DESKTOP in symbol.alert_types


def test_process_detection_tracks_counts():
    """Detection processing should update counts even when alerts disabled."""
    manager = WatchlistManager()
    manager.add_symbol("ETH-USDT", "coinbase")
    manager.update_symbol_alerts("coinbase", "ETH-USDT", enabled=False)

    detection = DummyDetection(
        exchange="coinbase",
        symbol="ETH-USDT",
        confidence=0.95,
        price_level=1800.0,
    )

    result = manager.process_detection(detection)

    assert result is None
    symbol = manager.watchlist.get_symbol("coinbase:ETH-USDT")
    assert symbol.detection_count_session == 1
    assert symbol.detection_count_24h == 1


def test_reset_counts():
    """Reset helpers should clear stored detection counts."""
    manager = WatchlistManager()
    manager.add_symbol("SOL-USDT", "binance")

    detection = DummyDetection(
        exchange="binance",
        symbol="SOL-USDT",
        confidence=0.8,
        price_level=25.0,
    )
    manager.process_detection(detection)

    manager.reset_session_counts()
    manager.reset_24h_counts()

    symbol = manager.watchlist.get_symbol("binance:SOL-USDT")
    assert symbol.detection_count_session == 0
    assert symbol.detection_count_24h == 0
