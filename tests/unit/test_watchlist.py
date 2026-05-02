"""
Tests for the watchlist module.
"""

import json
import tempfile
from datetime import datetime, UTC
from pathlib import Path

import pytest

from iceberg_detector.watchlist import (
    AlertType,
    Watchlist,
    WatchlistSymbol,
    WatchlistManager,
)


class TestWatchlistSymbol:
    """Tests for WatchlistSymbol model."""
    
    def test_create_symbol(self):
        """Test creating a watchlist symbol."""
        ws = WatchlistSymbol(
            symbol="BTC-USDT",
            exchange="binance",
        )
        
        assert ws.symbol == "BTC-USDT"
        assert ws.exchange == "binance"
        assert ws.alerts_enabled is True
        assert ws.min_confidence_threshold == 0.7
        assert ws.detection_count_24h == 0
    
    def test_unique_key(self):
        """Test unique key generation."""
        ws = WatchlistSymbol(
            symbol="BTC-USDT",
            exchange="Binance",
        )
        
        assert ws.unique_key() == "binance:BTC-USDT"
    
    def test_increment_detection(self):
        """Test detection counting."""
        ws = WatchlistSymbol(symbol="ETH-USDT", exchange="coinbase")
        
        ws.increment_detection(confidence=0.85, price=3500.0)
        
        assert ws.detection_count_24h == 1
        assert ws.detection_count_session == 1
        assert ws.last_detection_confidence == 0.85
        assert ws.last_detection_price == 3500.0
        assert ws.last_detection is not None


class TestWatchlist:
    """Tests for Watchlist model."""
    
    def test_add_symbol(self):
        """Test adding symbols to watchlist."""
        wl = Watchlist()
        
        ws = WatchlistSymbol(symbol="BTC-USDT", exchange="binance")
        result = wl.add_symbol(ws)
        
        assert result is True
        assert len(wl.symbols) == 1
        assert wl.symbols[0].order_index == 0
    
    def test_add_duplicate_symbol(self):
        """Test that duplicates are rejected."""
        wl = Watchlist()
        
        ws1 = WatchlistSymbol(symbol="BTC-USDT", exchange="binance")
        ws2 = WatchlistSymbol(symbol="BTC-USDT", exchange="binance")
        
        wl.add_symbol(ws1)
        result = wl.add_symbol(ws2)
        
        assert result is False
        assert len(wl.symbols) == 1
    
    def test_max_symbols_enforced(self):
        """Test that max symbols limit is enforced."""
        wl = Watchlist(max_symbols=3)
        
        for i in range(5):
            ws = WatchlistSymbol(symbol=f"SYM{i}", exchange="test")
            wl.add_symbol(ws)
        
        assert len(wl.symbols) == 3
    
    def test_remove_symbol(self):
        """Test removing a symbol."""
        wl = Watchlist()
        wl.add_symbol(WatchlistSymbol(symbol="BTC-USDT", exchange="binance"))
        wl.add_symbol(WatchlistSymbol(symbol="ETH-USDT", exchange="binance"))
        
        result = wl.remove_symbol("binance:BTC-USDT")
        
        assert result is True
        assert len(wl.symbols) == 1
        assert wl.symbols[0].symbol == "ETH-USDT"
        assert wl.symbols[0].order_index == 0  # Reindexed
    
    def test_reorder(self):
        """Test reordering symbols."""
        wl = Watchlist()
        wl.add_symbol(WatchlistSymbol(symbol="A", exchange="test"))
        wl.add_symbol(WatchlistSymbol(symbol="B", exchange="test"))
        wl.add_symbol(WatchlistSymbol(symbol="C", exchange="test"))
        
        result = wl.reorder("test:C", 0)
        
        assert result is True
        assert wl.symbols[0].symbol == "C"
        assert wl.symbols[1].symbol == "A"
        assert wl.symbols[2].symbol == "B"
    
    def test_export_import(self):
        """Test export and import functionality."""
        wl = Watchlist(name="Test Watchlist")
        wl.add_symbol(WatchlistSymbol(
            symbol="BTC-USDT",
            exchange="binance",
            min_confidence_threshold=0.8,
        ))
        
        exported = wl.to_export_dict()
        imported = Watchlist.from_export_dict(exported)
        
        assert imported.name == "Test Watchlist"
        assert len(imported.symbols) == 1
        assert imported.symbols[0].symbol == "BTC-USDT"
        assert imported.symbols[0].min_confidence_threshold == 0.8


class TestWatchlistManager:
    """Tests for WatchlistManager."""
    
    def test_add_remove_symbol(self):
        """Test adding and removing via manager."""
        manager = WatchlistManager()
        
        success, msg = manager.add_symbol("BTC-USDT", "binance")
        assert success is True
        
        success, msg = manager.remove_symbol("binance", "BTC-USDT")
        assert success is True
        assert len(manager.watchlist.symbols) == 0
    
    def test_persistence(self):
        """Test watchlist persistence to file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            storage_path = Path(tmpdir) / "watchlist.json"
            
            # Create and save
            manager1 = WatchlistManager(storage_path=storage_path)
            manager1.add_symbol("BTC-USDT", "binance")
            manager1.save()
            
            # Load in new manager
            manager2 = WatchlistManager(storage_path=storage_path)
            
            assert len(manager2.watchlist.symbols) == 1
            assert manager2.watchlist.symbols[0].symbol == "BTC-USDT"
    
    def test_export_import_json(self):
        """Test JSON export/import."""
        manager = WatchlistManager()
        manager.add_symbol("ETH-USDT", "coinbase")
        
        json_str = manager.export_json()
        
        manager2 = WatchlistManager()
        success, msg = manager2.import_json(json_str)
        
        assert success is True
        assert len(manager2.watchlist.symbols) == 1
    
    def test_notification_grouping(self):
        """Test that notifications are grouped."""
        manager = WatchlistManager()
        manager.add_symbol("BTC-USDT", "binance")
        
        # Track notifications
        notifications = []
        manager.on_detection(
            lambda ws, result: notifications.append(ws.symbol)
        )
        
        # Create a mock detection result
        class MockResult:
            exchange = "binance"
            symbol = "BTC-USDT"
            confidence = 0.9
            price_level = 50000.0
        
        # First detection should notify
        result1 = manager.process_detection(MockResult())
        assert result1 is not None
        assert len(notifications) == 1
        
        # Second immediate detection should be grouped
        result2 = manager.process_detection(MockResult())
        assert result2 is None
        assert len(notifications) == 1  # Still 1
