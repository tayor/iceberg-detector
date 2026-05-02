"""Tests for configuration management system."""

import os
import tempfile
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from iceberg_detector.config.models import (
    DataConfig,
    DetectionConfig,
    ExchangeConfig,
    ExchangeType,
    FeatureConfig,
    IcebergConfig,
    LogLevel,
    ModelConfig,
    ModelType,
    TradingConfig,
    _apply_env_overrides,
    get_config,
    load_config,
)


class TestExchangeConfig:
    """Test ExchangeConfig model."""

    def test_basic_exchange_config(self):
        """Test basic exchange configuration."""
        config = ExchangeConfig(
            name=ExchangeType.BINANCE,
            symbols=["btcusdt", "ethusdt"],
        )

        assert config.name == ExchangeType.BINANCE
        assert config.enabled is True
        assert set(config.symbols) == {"BTCUSDT", "ETHUSDT"}  # Should be uppercase
        assert config.depth_levels == 20
        assert config.update_frequency == 0.1

    def test_symbol_normalization(self):
        """Test symbol normalization to uppercase."""
        config = ExchangeConfig(
            name=ExchangeType.COINBASE,
            symbols=["btc-usd", "eth-usd", "BTC-USD"],  # Mixed case and duplicate
        )

        assert set(config.symbols) == {"BTC-USD", "ETH-USD"}
        assert len(config.symbols) == 2  # Duplicates removed

    def test_invalid_spread_threshold(self):
        """Test validation of spread threshold."""
        with pytest.raises(ValueError):
            ExchangeConfig(
                name=ExchangeType.BINANCE,
                symbols=["BTCUSDT"],
                max_spread_pct=Decimal("-1.0"),  # Negative spread invalid
            )

    def test_private_credentials(self):
        """Test exchange config with private credentials."""
        config = ExchangeConfig(
            name=ExchangeType.KRAKEN,
            symbols=["XBTUSDT"],
            api_key="test_key",
            api_secret="test_secret",
            sandbox_mode=True,
        )

        assert config.api_key == "test_key"
        assert config.api_secret == "test_secret"
        assert config.sandbox_mode is True


class TestDataConfig:
    """Test DataConfig model."""

    def test_default_data_config(self):
        """Test default data configuration."""
        config = DataConfig()

        assert config.cryptofeed_enabled is True
        assert config.batch_size == 10000
        assert config.use_polars is True
        assert config.validate_timestamps is True

    def test_cache_directory_creation(self):
        """Test cache directory creation."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            cache_path = Path(tmp_dir) / "test_cache"
            config = DataConfig(cache_dir=cache_path)

            assert config.cache_dir == cache_path
            assert cache_path.exists()

    def test_data_retention_settings(self):
        """Test data retention configuration."""
        config = DataConfig(raw_data_retention_days=60, feature_cache_retention_days=14)

        assert config.raw_data_retention_days == 60
        assert config.feature_cache_retention_days == 14

    def test_memory_limit_validation(self):
        """Test memory limit validation."""
        config = DataConfig(max_memory_gb=16)
        assert config.max_memory_gb == 16


class TestFeatureConfig:
    """Test FeatureConfig model."""

    def test_default_feature_config(self):
        """Test default feature configuration."""
        config = FeatureConfig()

        assert config.short_window == 30
        assert config.medium_window == 300
        assert config.long_window == 1800
        assert config.enable_flow_imbalance is True

    def test_time_window_settings(self):
        """Test time window configuration."""
        config = FeatureConfig(short_window=60, medium_window=600, long_window=3600)

        assert config.short_window == 60
        assert config.medium_window == 600
        assert config.long_window == 3600

    def test_volume_percentiles_validation(self):
        """Test volume percentiles validation."""
        # Valid percentiles
        config = FeatureConfig(volume_percentiles=[0.5, 0.75, 0.9])
        assert config.volume_percentiles == [0.5, 0.75, 0.9]

        # Invalid percentiles (out of range)
        with pytest.raises(ValueError):
            FeatureConfig(volume_percentiles=[0.0, 0.5, 1.0])

        # Invalid percentiles (negative)
        with pytest.raises(ValueError):
            FeatureConfig(volume_percentiles=[-0.1, 0.5])

    def test_feature_flags(self):
        """Test feature enable/disable flags."""
        config = FeatureConfig(
            enable_flow_imbalance=False,
            enable_volume_clustering=True,
            enable_price_persistence=False,
            enable_trade_size_analysis=True,
        )

        assert config.enable_flow_imbalance is False
        assert config.enable_volume_clustering is True
        assert config.enable_price_persistence is False
        assert config.enable_trade_size_analysis is True


class TestDetectionConfig:
    """Test DetectionConfig model."""

    def test_default_detection_config(self):
        """Test default detection configuration."""
        config = DetectionConfig()

        assert config.enable_rule_based is True
        assert config.min_iceberg_size == Decimal("10000")
        assert config.size_consistency_threshold == 0.8
        assert config.time_persistence_minutes == 15

    def test_threshold_settings(self):
        """Test detection threshold configuration."""
        config = DetectionConfig(
            volume_spike_threshold=3.0,
            order_arrival_rate_threshold=2.0,
            size_distribution_threshold=0.01,
        )

        assert config.volume_spike_threshold == 3.0
        assert config.order_arrival_rate_threshold == 2.0
        assert config.size_distribution_threshold == 0.01

    def test_pattern_matching_config(self):
        """Test pattern matching configuration."""
        config = DetectionConfig(
            enable_pattern_matching=True,
            pattern_window_minutes=45,
            pattern_confidence_threshold=0.8,
        )

        assert config.enable_pattern_matching is True
        assert config.pattern_window_minutes == 45
        assert config.pattern_confidence_threshold == 0.8


class TestModelConfig:
    """Test ModelConfig model."""

    def test_default_model_config(self):
        """Test default model configuration."""
        config = ModelConfig()

        assert config.primary_model == ModelType.ENSEMBLE
        assert ModelType.RANDOM_FOREST in config.ensemble_models
        assert ModelType.LSTM in config.ensemble_models
        assert config.train_test_split == 0.8

    def test_random_forest_config(self):
        """Test Random Forest specific configuration."""
        config = ModelConfig(
            rf_n_estimators=200, rf_max_depth=25, rf_min_samples_split=15
        )

        assert config.rf_n_estimators == 200
        assert config.rf_max_depth == 25
        assert config.rf_min_samples_split == 15

    def test_lstm_config(self):
        """Test LSTM specific configuration."""
        config = ModelConfig(
            lstm_hidden_size=128,
            lstm_num_layers=3,
            lstm_dropout=0.3,
            lstm_sequence_length=120,
        )

        assert config.lstm_hidden_size == 128
        assert config.lstm_num_layers == 3
        assert config.lstm_dropout == 0.3
        assert config.lstm_sequence_length == 120

    def test_model_directory_creation(self):
        """Test model directory creation."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "test_models"
            config = ModelConfig(model_save_dir=model_path)

            assert config.model_save_dir == model_path
            assert model_path.exists()

    def test_ensemble_validation(self):
        """Test ensemble model validation."""
        # Valid ensemble
        config = ModelConfig(
            primary_model=ModelType.ENSEMBLE,
            ensemble_models=[ModelType.RANDOM_FOREST, ModelType.LSTM],
        )
        assert len(config.ensemble_models) >= 2


class TestTradingConfig:
    """Test TradingConfig model."""

    def test_default_trading_config(self):
        """Test default trading configuration."""
        config = TradingConfig()

        assert config.paper_trading is True
        assert config.max_position_size == Decimal("1000")
        assert config.max_daily_trades == 100
        assert config.confidence_threshold == 0.7

    def test_risk_management_settings(self):
        """Test risk management configuration."""
        config = TradingConfig(
            max_drawdown_pct=3.0,
            position_size_pct=0.5,
            stop_loss_pct=2.0,
            take_profit_pct=4.0,
        )

        assert config.max_drawdown_pct == 3.0
        assert config.position_size_pct == 0.5
        assert config.stop_loss_pct == 2.0
        assert config.take_profit_pct == 4.0

    def test_percentage_validation(self):
        """Test percentage field validation."""
        # Valid percentages
        config = TradingConfig(max_drawdown_pct=5.0, position_size_pct=2.0)
        assert config.max_drawdown_pct == 5.0

        # Invalid percentages (negative)
        with pytest.raises(ValueError):
            TradingConfig(max_drawdown_pct=-1.0)

        # Invalid percentages (> 100)
        with pytest.raises(ValueError):
            TradingConfig(position_size_pct=150.0)


class TestIcebergConfig:
    """Test main IcebergConfig model."""

    def test_default_iceberg_config(self):
        """Test default iceberg configuration."""
        config = IcebergConfig()

        assert config.log_level == LogLevel.INFO
        assert config.debug_mode is False
        assert config.performance_monitoring is True
        assert isinstance(config.data, DataConfig)
        assert isinstance(config.features, FeatureConfig)
        assert isinstance(config.detection, DetectionConfig)
        assert isinstance(config.models, ModelConfig)
        assert isinstance(config.trading, TradingConfig)

    def test_exchange_configuration(self):
        """Test exchange configuration."""
        exchange_config = ExchangeConfig(name=ExchangeType.BINANCE, symbols=["BTCUSDT"])

        config = IcebergConfig(exchanges={"binance": exchange_config})

        assert "binance" in config.exchanges
        assert config.exchanges["binance"].name == ExchangeType.BINANCE

    def test_temp_directory_creation(self):
        """Test temporary directory creation."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_path = Path(tmp_dir) / "test_tmp"
            config = IcebergConfig(temp_dir=temp_path)

            assert config.temp_dir == temp_path
            assert temp_path.exists()

    def test_ensemble_model_validation(self):
        """Test ensemble model validation."""
        model_config = ModelConfig(
            primary_model=ModelType.ENSEMBLE,
            ensemble_models=[ModelType.RANDOM_FOREST],  # Only one model
        )

        with pytest.raises(ValueError, match="Ensemble requires at least 2 models"):
            IcebergConfig(models=model_config)


class TestConfigLoading:
    """Test configuration loading functionality."""

    def test_load_config_from_yaml(self):
        """Test loading configuration from YAML file."""
        config_data = {
            "log_level": "DEBUG",
            "debug_mode": True,
            "exchanges": {
                "binance": {
                    "name": "binance",
                    "symbols": ["BTCUSDT", "ETHUSDT"],
                    "enabled": True,
                }
            },
            "data": {"batch_size": 5000, "use_polars": False},
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            config = load_config(config_path)

            assert config.log_level == LogLevel.DEBUG
            assert config.debug_mode is True
            assert "binance" in config.exchanges
            assert config.data.batch_size == 5000
            assert config.data.use_polars is False
        finally:
            os.unlink(config_path)

    def test_environment_variable_overrides(self):
        """Test environment variable overrides."""
        config_data = {"log_level": "INFO", "debug_mode": False}

        env_overrides = {
            "ICEBERG_LOG_LEVEL": "DEBUG",
            "ICEBERG_DEBUG_MODE": "true",
            "ICEBERG_DATA_BATCH_SIZE": "8000",
        }

        result = _apply_env_overrides(config_data, "ICEBERG_")

        # Mock environment for testing
        with patch.dict(os.environ, env_overrides):
            result = _apply_env_overrides(config_data, "ICEBERG_")

            assert result["log_level"] == "DEBUG"
            assert result["debug_mode"] is True
            assert result["data"]["batch_size"] == 8000

    def test_config_file_not_found(self):
        """Test handling of missing config file."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")

    def test_get_config_without_load(self):
        """Test getting config without loading first."""
        # Reset global config
        import iceberg_detector.config.models

        iceberg_detector.config.models._config = None

        with pytest.raises(RuntimeError, match="Configuration not loaded"):
            get_config()

    def test_default_config_creation(self):
        """Test default configuration file creation."""
        import os
        
        # Create a temporary directory and change to it
        with tempfile.TemporaryDirectory() as tmp_dir:
            original_cwd = os.getcwd()
            try:
                os.chdir(tmp_dir)
                config_path = Path(tmp_dir) / "configs" / "config.yaml"
                
                # Load config without specifying a path triggers default creation
                config = load_config()

                assert config_path.exists()
                assert isinstance(config, IcebergConfig)
                assert "binance" in config.exchanges
            finally:
                os.chdir(original_cwd)

    def test_config_validation_failure(self):
        """Test configuration validation failure."""
        config_data = {
            "models": {
                "primary_model": "ensemble",
                "ensemble_models": ["random_forest"],  # Only one model - invalid
            }
        }

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(config_data, f)
            config_path = f.name

        try:
            with pytest.raises(ValueError):
                load_config(config_path)
        finally:
            os.unlink(config_path)


class TestEnvironmentOverrides:
    """Test environment variable override functionality."""

    def test_simple_overrides(self):
        """Test simple environment variable overrides."""
        config_data = {"log_level": "INFO"}

        with patch.dict(os.environ, {"ICEBERG_LOG_LEVEL": "ERROR"}):
            result = _apply_env_overrides(config_data, "ICEBERG_")
            assert result["log_level"] == "ERROR"

    def test_nested_overrides(self):
        """Test nested configuration overrides."""
        config_data = {"data": {"batch_size": 1000}}

        with patch.dict(os.environ, {"ICEBERG_DATA_BATCH_SIZE": "5000"}):
            result = _apply_env_overrides(config_data, "ICEBERG_")
            assert result["data"]["batch_size"] == 5000

    def test_boolean_conversion(self):
        """Test boolean value conversion."""
        config_data = {"debug_mode": False}

        with patch.dict(os.environ, {"ICEBERG_DEBUG_MODE": "true"}):
            result = _apply_env_overrides(config_data, "ICEBERG_")
            assert result["debug_mode"] is True

        with patch.dict(os.environ, {"ICEBERG_DEBUG_MODE": "false"}):
            result = _apply_env_overrides(config_data, "ICEBERG_")
            assert result["debug_mode"] is False

    def test_numeric_conversion(self):
        """Test numeric value conversion."""
        config_data = {"max_workers": 1}

        with patch.dict(os.environ, {"ICEBERG_MAX_WORKERS": "8"}):
            result = _apply_env_overrides(config_data, "ICEBERG_")
            assert result["max_workers"] == 8
            assert isinstance(result["max_workers"], int)

        with patch.dict(os.environ, {"ICEBERG_THRESHOLD": "0.75"}):
            result = _apply_env_overrides(config_data, "ICEBERG_")
            assert result["threshold"] == 0.75
            assert isinstance(result["threshold"], float)

    def test_ignore_non_matching_prefix(self):
        """Test ignoring environment variables without prefix."""
        config_data = {"log_level": "INFO"}

        with patch.dict(os.environ, {"OTHER_LOG_LEVEL": "DEBUG"}):
            result = _apply_env_overrides(config_data, "ICEBERG_")
            assert result["log_level"] == "INFO"  # Should remain unchanged


@pytest.fixture
def sample_config():
    """Create a sample configuration for testing."""
    return IcebergConfig(
        log_level=LogLevel.DEBUG,
        exchanges={
            "binance": ExchangeConfig(
                name=ExchangeType.BINANCE, symbols=["BTCUSDT", "ETHUSDT"]
            )
        },
        data=DataConfig(batch_size=5000),
        features=FeatureConfig(short_window=60),
        detection=DetectionConfig(min_iceberg_size=Decimal("5000")),
        models=ModelConfig(rf_n_estimators=50),
        trading=TradingConfig(max_position_size=Decimal("500")),
    )


class TestConfigIntegration:
    """Integration tests for the complete configuration system."""

    def test_full_config_cycle(self, sample_config):
        """Test complete configuration loading and usage cycle."""
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            # Use mode='json' to properly serialize Decimal, Enum, Path etc.
            config_dict = sample_config.model_dump(mode='json')
            yaml.dump(config_dict, f)
            config_path = f.name

        try:
            # Load configuration
            loaded_config = load_config(config_path)

            # Verify configuration matches original
            assert loaded_config.log_level == LogLevel.DEBUG
            assert "binance" in loaded_config.exchanges
            assert loaded_config.data.batch_size == 5000
            assert loaded_config.features.short_window == 60

            # Test get_config()
            retrieved_config = get_config()
            assert retrieved_config is loaded_config

        finally:
            os.unlink(config_path)

    def test_config_serialization(self, sample_config):
        """Test configuration serialization and deserialization."""
        # Serialize to dict
        config_dict = sample_config.model_dump()

        # Recreate from dict
        recreated_config = IcebergConfig(**config_dict)

        # Verify equality
        assert recreated_config.log_level == sample_config.log_level
        assert len(recreated_config.exchanges) == len(sample_config.exchanges)
        assert recreated_config.data.batch_size == sample_config.data.batch_size
