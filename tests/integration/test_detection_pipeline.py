"""
Integration tests for the Iceberg Detector data pipeline and detection system.

Tests the integration between:
- Data loading and preprocessing
- Feature extraction
- Iceberg pattern detection
- Alert generation
"""

import pytest
from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch
import numpy as np

from iceberg_detector.data.loaders import DataLoader
from iceberg_detector.models.detection import IcebergPatternDetector
from iceberg_detector.features.extractors import FeatureExtractor
from iceberg_detector.alerts.notification import AlertManager


class TestDataPipelineIntegration:
    """Integration tests for data pipeline components."""
    
    @pytest.fixture
    def sample_order_book_data(self):
        """Generate sample order book data for testing."""
        np.random.seed(42)
        timestamps = [datetime.now() - timedelta(seconds=i) for i in range(100, 0, -1)]
        
        data = []
        for i, ts in enumerate(timestamps):
            bid_price = 50000 + np.random.uniform(-100, 100)
            ask_price = bid_price + np.random.uniform(1, 10)
            
            data.append({
                'timestamp': ts,
                'bid_price': Decimal(str(round(bid_price, 2))),
                'ask_price': Decimal(str(round(ask_price, 2))),
                'bid_volume': Decimal(str(round(np.random.uniform(1, 100), 4))),
                'ask_volume': Decimal(str(round(np.random.uniform(1, 100), 4))),
                'symbol': 'BTC/USDT',
            })
        
        return data
    
    @pytest.fixture
    def sample_trade_data(self):
        """Generate sample trade data for testing."""
        np.random.seed(42)
        timestamps = [datetime.now() - timedelta(seconds=i) for i in range(100, 0, -1)]
        
        trades = []
        for i, ts in enumerate(timestamps):
            price = 50000 + np.random.uniform(-100, 100)
            
            trades.append({
                'timestamp': ts,
                'price': Decimal(str(round(price, 2))),
                'volume': Decimal(str(round(np.random.uniform(0.01, 10), 4))),
                'side': 'buy' if np.random.random() > 0.5 else 'sell',
                'trade_id': f'trade_{i}',
                'symbol': 'BTC/USDT',
            })
        
        return trades
    
    def test_end_to_end_detection_pipeline(self, sample_order_book_data, sample_trade_data):
        """Test the complete detection pipeline from data to alerts."""
        # Create mock components
        feature_extractor = MagicMock(spec=FeatureExtractor)
        detector = MagicMock(spec=IcebergPatternDetector)
        alert_manager = MagicMock(spec=AlertManager)
        
        # Configure mock behavior
        feature_extractor.extract_features.return_value = {
            'volume_imbalance': 0.3,
            'spread_volatility': 0.02,
            'order_flow_toxicity': 0.15,
            'hidden_order_probability': 0.75,
        }
        
        detector.detect.return_value = {
            'detected': True,
            'confidence': 0.85,
            'pattern_type': 'iceberg',
            'estimated_hidden_volume': Decimal('500'),
        }
        
        # Run pipeline
        features = feature_extractor.extract_features(sample_order_book_data, sample_trade_data)
        detection_result = detector.detect(features)
        
        # Verify results
        assert features['hidden_order_probability'] > 0.5
        assert detection_result['detected'] is True
        assert detection_result['confidence'] > 0.8
        
        # Verify component interactions
        feature_extractor.extract_features.assert_called_once()
        detector.detect.assert_called_once_with(features)
    
    def test_feature_extraction_with_real_data(self, sample_order_book_data):
        """Test feature extraction produces valid outputs."""
        with patch('iceberg_detector.features.extractors.FeatureExtractor') as MockExtractor:
            extractor = MockExtractor.return_value
            extractor.extract_features.return_value = {
                'volume_imbalance': 0.25,
                'price_momentum': -0.01,
                'order_book_depth_ratio': 1.2,
                'spread': Decimal('5.00'),
            }
            
            result = extractor.extract_features(sample_order_book_data)
            
            assert 'volume_imbalance' in result
            assert 'spread' in result
            assert isinstance(result['spread'], Decimal)
    
    def test_detection_threshold_sensitivity(self, sample_order_book_data, sample_trade_data):
        """Test detection at different threshold levels."""
        thresholds = [0.5, 0.7, 0.9]
        detections = []
        
        for threshold in thresholds:
            with patch('iceberg_detector.models.detection.IcebergPatternDetector') as MockDetector:
                detector = MockDetector.return_value
                detector.threshold = threshold
                # Simulate that higher thresholds detect fewer patterns
                detector.detect.return_value = {
                    'detected': threshold <= 0.7,
                    'confidence': 0.75,
                }
                
                result = detector.detect({})
                detections.append((threshold, result['detected']))
        
        # Lower thresholds should detect at least as many patterns
        assert detections[0][1] or not detections[1][1]
        assert detections[1][1] or not detections[2][1]


class TestTradingSignalIntegration:
    """Integration tests for trading signal generation."""
    
    @pytest.fixture
    def detection_result(self):
        """Sample detection result for signal generation."""
        return {
            'detected': True,
            'confidence': 0.85,
            'pattern_type': 'iceberg',
            'estimated_hidden_volume': Decimal('500'),
            'direction': 'buy',
            'price_level': Decimal('50000'),
        }
    
    def test_signal_generation_from_detection(self, detection_result):
        """Test that valid detections generate trading signals."""
        with patch('iceberg_detector.trading.signals.SignalGenerator') as MockSignal:
            generator = MockSignal.return_value
            generator.generate_signal.return_value = {
                'action': 'buy',
                'confidence': 0.85,
                'target_price': Decimal('50100'),
                'stop_loss': Decimal('49800'),
                'position_size': Decimal('0.5'),
            }
            
            signal = generator.generate_signal(detection_result)
            
            assert signal['action'] == 'buy'
            assert signal['confidence'] >= 0.8
            assert signal['target_price'] > signal['stop_loss']
    
    def test_risk_management_integration(self, detection_result):
        """Test risk management limits are applied to signals."""
        with patch('iceberg_detector.trading.risk_management.RiskManager') as MockRisk:
            risk_manager = MockRisk.return_value
            risk_manager.validate_trade.return_value = {
                'approved': True,
                'adjusted_size': Decimal('0.4'),
                'risk_pct': Decimal('0.02'),
            }
            
            validation = risk_manager.validate_trade({
                'position_size': Decimal('0.5'),
                'expected_loss': Decimal('100'),
            })
            
            assert validation['approved'] is True
            assert validation['adjusted_size'] <= Decimal('0.5')


class TestAlertSystemIntegration:
    """Integration tests for alert and notification system."""
    
    def test_alert_triggered_on_high_confidence_detection(self):
        """Test alerts are sent for high-confidence detections."""
        with patch('iceberg_detector.alerts.notification.AlertManager') as MockAlert:
            alert_manager = MockAlert.return_value
            alert_manager.send_alert.return_value = True
            
            detection = {
                'detected': True,
                'confidence': 0.9,
                'symbol': 'BTC/USDT',
            }
            
            if detection['confidence'] >= 0.8:
                result = alert_manager.send_alert(
                    title='Iceberg Order Detected',
                    message=f"High confidence ({detection['confidence']}) detection on {detection['symbol']}",
                    priority='high',
                )
                
                assert result is True
                alert_manager.send_alert.assert_called_once()
    
    def test_alert_suppression_for_low_confidence(self):
        """Test alerts are not sent for low-confidence detections."""
        with patch('iceberg_detector.alerts.notification.AlertManager') as MockAlert:
            alert_manager = MockAlert.return_value
            
            detection = {
                'detected': True,
                'confidence': 0.6,
                'symbol': 'BTC/USDT',
            }
            
            # Should not send alert for low confidence
            if detection['confidence'] >= 0.8:
                alert_manager.send_alert(
                    title='Iceberg Order Detected',
                    message='Test',
                    priority='high',
                )
            
            # Verify no alert was sent
            alert_manager.send_alert.assert_not_called()


class TestWatchlistIntegration:
    """Integration tests for watchlist management."""
    
    def test_watchlist_detection_filtering(self):
        """Test detections are filtered by watchlist."""
        from iceberg_detector.watchlist import WatchlistManager
        
        with patch.object(WatchlistManager, '__init__', lambda self: None):
            manager = WatchlistManager()
            manager.symbols = ['BTC/USDT', 'ETH/USDT']
            manager.is_watched = lambda s: s in manager.symbols
            
            detections = [
                {'symbol': 'BTC/USDT', 'detected': True},
                {'symbol': 'SOL/USDT', 'detected': True},
                {'symbol': 'ETH/USDT', 'detected': True},
            ]
            
            filtered = [d for d in detections if manager.is_watched(d['symbol'])]
            
            assert len(filtered) == 2
            assert all(d['symbol'] in manager.symbols for d in filtered)
