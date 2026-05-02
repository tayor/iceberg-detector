"""Test that Cryptofeed connector can be imported correctly.

This test validates that the module structure is correct and that
basic configuration works without requiring the cryptofeed package.
"""

import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def mocked_cryptofeed(monkeypatch):
    """Provide scoped Cryptofeed mocks without leaking module state."""

    cryptofeed = ModuleType("cryptofeed")
    callback = ModuleType("cryptofeed.callback")
    defines = ModuleType("cryptofeed.defines")
    exchanges = ModuleType("cryptofeed.exchanges")

    cryptofeed.FeedHandler = MagicMock()

    callback.BookCallback = MagicMock()
    callback.TradeCallback = MagicMock()

    defines.L2_BOOK = "l2_book"
    defines.TRADES = "trades"
    defines.BID = "bid"
    defines.ASK = "ask"

    for exchange_name in ["Binance", "Bitfinex", "Bybit", "Coinbase", "Kraken", "OKX"]:
        setattr(exchanges, exchange_name, type(exchange_name, (), {}))

    cryptofeed.callback = callback
    cryptofeed.defines = defines
    cryptofeed.exchanges = exchanges

    monkeypatch.setitem(sys.modules, "cryptofeed", cryptofeed)
    monkeypatch.setitem(sys.modules, "cryptofeed.callback", callback)
    monkeypatch.setitem(sys.modules, "cryptofeed.defines", defines)
    monkeypatch.setitem(sys.modules, "cryptofeed.exchanges", exchanges)
    monkeypatch.delitem(sys.modules, "iceberg_detector.data", raising=False)
    monkeypatch.delitem(
        sys.modules,
        "iceberg_detector.data.cryptofeed_connector",
        raising=False,
    )

    yield

    sys.modules.pop("iceberg_detector.data.cryptofeed_connector", None)
    sys.modules.pop("iceberg_detector.data", None)


def test_cryptofeed_connector_import(mocked_cryptofeed):
    """Test that the connector can be imported with mocked dependencies."""
    _ = mocked_cryptofeed

    from iceberg_detector.data.cryptofeed_connector import (
        CryptofeedConfig,
        CryptofeedDataSource,
        CryptofeedNormalizer,
    )

    config = CryptofeedConfig(name="test", exchange="binance", symbols=["BTC-USDT"])

    assert config.name == "test"
    assert config.exchange == "binance"
    assert config.symbols == ["BTC-USDT"]
    assert config.enabled is True
    assert config.buffer_size == 10000
    assert "BINANCE" in config.exchange_mapping.values()

    normalizer = CryptofeedNormalizer("binance")
    assert normalizer.exchange == "binance"

    data_source = CryptofeedDataSource(config)
    assert data_source.name == "test"
    assert data_source.exchange == "binance"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
