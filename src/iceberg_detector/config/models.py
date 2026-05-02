"""Configuration data models for the iceberg detector system.

This module defines Pydantic models for all configuration aspects of the system,
including data sources, feature engineering, detection parameters, and trading settings.
"""

import os
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class LogLevel(str, Enum):
    """Logging levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class ExchangeType(str, Enum):
    """Supported exchange types."""

    BINANCE = "binance"
    COINBASE = "coinbase"
    KRAKEN = "kraken"
    BITMEX = "bitmex"
    FTX = "ftx"
    HUOBI = "huobi"
    OKEX = "okex"
    BYBIT = "bybit"


class ModelType(str, Enum):
    """Supported model types."""

    RANDOM_FOREST = "random_forest"
    LSTM = "lstm"
    XGB = "xgboost"
    ENSEMBLE = "ensemble"


class ExchangeConfig(BaseModel):
    """Configuration for a specific exchange."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid", protected_namespaces=())

    name: ExchangeType = Field(..., description="Exchange name")
    enabled: bool = Field(default=True, description="Whether this exchange is enabled")
    symbols: list[str] = Field(..., description="List of symbols to monitor")
    api_key: str | None = Field(None, description="API key for private endpoints")
    api_secret: str | None = Field(None, description="API secret for private endpoints")
    sandbox_mode: bool = Field(default=False, description="Use sandbox/testnet")
    rate_limit: int = Field(default=1200, description="Requests per minute limit")

    # Order book configuration
    depth_levels: int = Field(
        default=20, description="Number of order book levels to track"
    )
    update_frequency: float = Field(
        default=0.1, description="Min seconds between updates"
    )

    # Data quality settings
    max_spread_pct: Decimal = Field(
        default=Decimal("5.0"), description="Max spread % to consider valid"
    )
    min_liquidity: Decimal = Field(
        default=Decimal("1000"), description="Min liquidity threshold"
    )

    @field_validator("symbols")
    @classmethod
    def validate_symbols(cls, v: list[str]) -> list[str]:
        """Ensure symbols are uppercase and unique."""
        return list({symbol.upper() for symbol in v})

    @field_validator("max_spread_pct", "min_liquidity")
    @classmethod
    def validate_non_negative_decimals(cls, v: Decimal) -> Decimal:
        """Ensure decimal values are non-negative."""
        if v < 0:
            raise ValueError("Value must be non-negative")
        return v


class DataConfig(BaseModel):
    """Configuration for data ingestion and processing."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid", protected_namespaces=())

    # Data sources
    tardis_api_key: str | None = Field(None, description="Tardis.dev API key")
    cryptofeed_enabled: bool = Field(
        default=True, description="Enable real-time cryptofeed"
    )

    # Storage settings
    cache_dir: Path = Field(
        default=Path("./data/cache"), description="Data cache directory"
    )
    raw_data_retention_days: int = Field(
        default=30, description="Days to retain raw data"
    )
    feature_cache_retention_days: int = Field(
        default=7, description="Days to retain feature cache"
    )

    # Processing settings
    batch_size: int = Field(default=10000, description="Batch size for data processing")
    max_memory_gb: int = Field(default=8, description="Max memory usage in GB")
    use_polars: bool = Field(default=True, description="Use Polars for data processing")

    # Data validation
    validate_timestamps: bool = Field(
        default=True, description="Validate timestamp ordering"
    )
    drop_duplicates: bool = Field(default=True, description="Drop duplicate records")
    interpolate_gaps: bool = Field(default=True, description="Interpolate data gaps")
    max_gap_seconds: int = Field(
        default=300, description="Max gap to interpolate in seconds"
    )

    @field_validator("cache_dir")
    @classmethod
    def validate_cache_dir(cls, v: Path) -> Path:
        """Ensure cache directory exists."""
        v.mkdir(parents=True, exist_ok=True)
        return v


class FeatureConfig(BaseModel):
    """Configuration for feature engineering pipeline."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid", protected_namespaces=())

    # Time windows for features (in seconds)
    short_window: int = Field(default=30, description="Short-term window in seconds")
    medium_window: int = Field(default=300, description="Medium-term window in seconds")
    long_window: int = Field(default=1800, description="Long-term window in seconds")

    # Order flow features
    enable_flow_imbalance: bool = Field(
        default=True, description="Enable flow imbalance features"
    )
    enable_volume_clustering: bool = Field(
        default=True, description="Enable volume clustering"
    )
    enable_price_persistence: bool = Field(
        default=True, description="Enable price persistence"
    )
    enable_trade_size_analysis: bool = Field(
        default=True, description="Enable trade size features"
    )

    # Volume clustering parameters
    volume_percentiles: list[float] = Field(
        default=[0.5, 0.75, 0.9, 0.95, 0.99],
        description="Percentiles for volume clustering",
    )
    cluster_min_samples: int = Field(
        default=10, description="Min samples for clustering"
    )

    # Order book microstructure
    depth_levels: int = Field(default=10, description="Depth levels to analyze")
    spread_buckets: list[float] = Field(
        default=[0.01, 0.02, 0.05, 0.1, 0.2], description="Spread buckets for analysis"
    )

    # Feature computation
    use_numba: bool = Field(default=True, description="Use Numba for acceleration")
    parallel_jobs: int = Field(default=-1, description="Number of parallel jobs")
    feature_selection: bool = Field(default=True, description="Apply feature selection")

    @field_validator("volume_percentiles")
    @classmethod
    def validate_percentiles(cls, v: list[float]) -> list[float]:
        """Validate percentiles are between 0 and 1."""
        for p in v:
            if not 0 < p < 1:
                raise ValueError(f"Percentile {p} must be between 0 and 1")
        return sorted(set(v))


class DetectionConfig(BaseModel):
    """Configuration for iceberg detection algorithms."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid", protected_namespaces=())

    # Rule-based detection
    enable_rule_based: bool = Field(
        default=True, description="Enable rule-based detection"
    )
    min_iceberg_size: Decimal = Field(
        default=Decimal("10000"), description="Min iceberg size threshold"
    )
    size_consistency_threshold: float = Field(
        default=0.8, description="Size consistency threshold"
    )
    time_persistence_minutes: int = Field(
        default=15, description="Time persistence requirement"
    )

    # Statistical thresholds
    volume_spike_threshold: float = Field(
        default=2.0, description="Volume spike detection threshold"
    )
    order_arrival_rate_threshold: float = Field(
        default=1.5, description="Order arrival rate threshold"
    )
    size_distribution_threshold: float = Field(
        default=0.05, description="Size distribution p-value"
    )

    # Pattern matching
    enable_pattern_matching: bool = Field(
        default=True, description="Enable pattern matching"
    )
    pattern_window_minutes: int = Field(
        default=30, description="Pattern matching window"
    )
    pattern_confidence_threshold: float = Field(
        default=0.7, description="Pattern confidence threshold"
    )

    # Machine learning models
    enable_ml_models: bool = Field(
        default=False, description="Enable ML-based detection"
    )
    enable_lstm_model: bool = Field(
        default=True, description="Enable LSTM detector when ML models are enabled"
    )
    enable_ensemble: bool = Field(
        default=True, description="Enable ensemble detector over available ML models"
    )
    ensemble_min_consensus: int = Field(
        default=1, ge=1, description="Minimum agreeing model count for ensemble output"
    )
    ml_confidence_threshold: float = Field(
        default=0.7, description="ML model confidence threshold"
    )
    model_storage_path: Path = Field(
        default=Path("./models"), description="Path to store trained models"
    )

    # False positive reduction
    enable_fp_reduction: bool = Field(
        default=True, description="Enable false positive reduction"
    )
    market_impact_threshold: float = Field(
        default=0.01, description="Market impact threshold"
    )
    liquidity_check: bool = Field(
        default=True, description="Check liquidity conditions"
    )

    @field_validator("model_storage_path")
    @classmethod
    def validate_model_storage_path(cls, v: Path) -> Path:
        """Ensure model storage directory exists."""
        v.mkdir(parents=True, exist_ok=True)
        return v


class ModelConfig(BaseModel):
    """Configuration for machine learning models."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid", protected_namespaces=())

    # Model selection
    primary_model: ModelType = Field(
        default=ModelType.ENSEMBLE, description="Primary model type"
    )
    ensemble_models: list[ModelType] = Field(
        default=[ModelType.RANDOM_FOREST, ModelType.LSTM],
        description="Models to include in ensemble",
    )

    # Training configuration
    train_test_split: float = Field(default=0.8, description="Train/test split ratio")
    validation_split: float = Field(default=0.2, description="Validation split ratio")
    cross_validation_folds: int = Field(default=5, description="Number of CV folds")

    # Random Forest parameters
    rf_n_estimators: int = Field(
        default=100, description="Number of trees in Random Forest"
    )
    rf_max_depth: int = Field(default=20, description="Max depth of trees")
    rf_min_samples_split: int = Field(default=10, description="Min samples to split")
    rf_min_samples_leaf: int = Field(default=5, description="Min samples in leaf")

    # LSTM parameters
    lstm_hidden_size: int = Field(default=64, description="LSTM hidden layer size")
    lstm_num_layers: int = Field(default=2, description="Number of LSTM layers")
    lstm_dropout: float = Field(default=0.2, description="LSTM dropout rate")
    lstm_sequence_length: int = Field(default=60, description="LSTM sequence length")

    # Training parameters
    batch_size: int = Field(default=32, description="Training batch size")
    learning_rate: float = Field(default=0.001, description="Learning rate")
    max_epochs: int = Field(default=100, description="Max training epochs")
    early_stopping_patience: int = Field(
        default=10, description="Early stopping patience"
    )

    # Model persistence
    model_save_dir: Path = Field(
        default=Path("./models"), description="Model save directory"
    )
    save_best_only: bool = Field(default=True, description="Save only best models")
    model_versioning: bool = Field(default=True, description="Enable model versioning")

    @field_validator("model_save_dir")
    @classmethod
    def validate_model_dir(cls, v: Path) -> Path:
        """Ensure model directory exists."""
        v.mkdir(parents=True, exist_ok=True)
        return v


class TradingConfig(BaseModel):
    """Configuration for trading strategy and execution."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid", protected_namespaces=())

    # Trading mode
    paper_trading: bool = Field(default=True, description="Enable paper trading mode")
    max_position_size: Decimal = Field(
        default=Decimal("1000"), description="Max position size"
    )
    max_daily_trades: int = Field(default=100, description="Max trades per day")

    # Risk management
    max_drawdown_pct: float = Field(default=5.0, description="Max drawdown percentage")
    position_size_pct: float = Field(
        default=1.0, description="Position size as % of capital"
    )
    stop_loss_pct: float | None = Field(None, description="Stop loss percentage")
    take_profit_pct: float | None = Field(None, description="Take profit percentage")

    # Execution settings
    order_timeout_seconds: int = Field(
        default=30, description="Order timeout in seconds"
    )
    slippage_tolerance_pct: float = Field(default=0.1, description="Slippage tolerance")
    min_profit_threshold: float = Field(
        default=0.01, description="Min profit threshold"
    )

    # Signal filtering
    confidence_threshold: float = Field(
        default=0.7, description="Min confidence for trading"
    )
    signal_cooldown_minutes: int = Field(
        default=10, description="Cooldown between signals"
    )

    @field_validator("max_drawdown_pct", "position_size_pct")
    @classmethod
    def validate_percentages(cls, v: float, info) -> float:
        """Validate percentage values."""
        if v <= 0 or v > 100:
            raise ValueError(f"{info.field_name} must be between 0 and 100")
        return v


class IcebergConfig(BaseModel):
    """Main configuration model for the iceberg detector."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid", protected_namespaces=())

    # System settings
    log_level: LogLevel = Field(default=LogLevel.INFO, description="Logging level")
    debug_mode: bool = Field(default=False, description="Enable debug mode")
    performance_monitoring: bool = Field(
        default=True, description="Enable performance monitoring"
    )

    # Component configurations
    exchanges: dict[str, ExchangeConfig] = Field(
        default_factory=dict, description="Exchange configurations"
    )
    data: DataConfig = Field(
        default_factory=DataConfig, description="Data configuration"
    )
    features: FeatureConfig = Field(
        default_factory=FeatureConfig, description="Feature configuration"
    )
    detection: DetectionConfig = Field(
        default_factory=DetectionConfig, description="Detection configuration"
    )
    models: ModelConfig = Field(
        default_factory=ModelConfig, description="Model configuration"
    )
    trading: TradingConfig = Field(
        default_factory=TradingConfig, description="Trading configuration"
    )

    # Runtime settings
    max_workers: int = Field(default=4, description="Max worker processes/threads")
    memory_limit_gb: int = Field(default=16, description="Memory limit in GB")
    temp_dir: Path = Field(default=Path("./tmp"), description="Temporary directory")

    @model_validator(mode="after")
    def validate_config(self):
        """Perform cross-field validation."""
        # Ensure temp directory exists
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        # Validate model ensemble
        if self.models.primary_model == ModelType.ENSEMBLE:
            if len(self.models.ensemble_models) < 2:
                raise ValueError("Ensemble requires at least 2 models")

        return self


# Global configuration instance
_config: IcebergConfig | None = None


def load_config(
    config_path: str | Path | None = None, env_prefix: str = "ICEBERG_"
) -> IcebergConfig:
    """Load configuration from YAML file with environment variable overrides.

    Args:
        config_path: Path to YAML configuration file. If None, looks for default locations.
        env_prefix: Prefix for environment variables

    Returns:
        Loaded configuration instance

    Raises:
        FileNotFoundError: If config file not found
        ValueError: If configuration is invalid
    """
    global _config

    # Determine config file path
    if config_path is None:
        # Look in common locations
        possible_paths = [
            Path("./config.yaml"),
            Path("./configs/config.yaml"),
            Path("./configs/default.yaml"),
            Path.home() / ".iceberg" / "config.yaml",
        ]

        config_path = None
        for path in possible_paths:
            if path.exists():
                config_path = path
                break

        if config_path is None:
            # Create default config
            config_path = Path("./configs/config.yaml")
            config_path.parent.mkdir(parents=True, exist_ok=True)
            _create_default_config(config_path)

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Load YAML configuration
    with open(config_path) as f:
        config_data = yaml.safe_load(f) or {}

    # Apply environment variable overrides
    config_data = _apply_env_overrides(config_data, env_prefix)

    # Create and validate configuration
    _config = IcebergConfig(**config_data)

    return _config


def get_config() -> IcebergConfig:
    """Get the current configuration instance.

    Returns:
        Current configuration instance

    Raises:
        RuntimeError: If configuration not loaded
    """
    if _config is None:
        raise RuntimeError("Configuration not loaded. Call load_config() first.")
    return _config


def _apply_env_overrides(
    config_data: dict[str, Any], env_prefix: str
) -> dict[str, Any]:
    """Apply environment variable overrides to configuration data."""
    # Define mapping of known configuration structure to properly parse nested keys
    known_structure = {
        # Top-level keys
        "log_level",
        "debug_mode",
        "performance_monitoring",
        "max_workers",
        "memory_limit_gb",
        "temp_dir",
        # Nested section keys - these define the first level of nesting
        "exchanges",
        "data",
        "features",
        "detection",
        "models",
        "trading",
    }

    for key, value in os.environ.items():
        if not key.startswith(env_prefix):
            continue

        # Convert env var name to config path
        config_key = key[len(env_prefix) :].lower()
        key_parts = config_key.split("_")

        # Convert value to appropriate type
        def convert_value(val):
            try:
                if val.lower() in ("true", "false"):
                    return val.lower() == "true"
                elif val.isdigit():
                    return int(val)
                elif "." in val and all(
                    part.replace(".", "").isdigit() for part in val.split(".")
                ):
                    return float(val)
                else:
                    return val
            except (ValueError, AttributeError):
                return val

        converted_value = convert_value(value)

        # Handle top-level keys
        if config_key in known_structure:
            config_data[config_key] = converted_value
            continue

        # Handle nested keys - look for section prefix
        if len(key_parts) >= 2 and key_parts[0] in known_structure:
            # This is a nested key like data_batch_size -> data.batch_size
            section = key_parts[0]
            remaining_key = "_".join(key_parts[1:])  # Rejoin the rest with underscores

            # Ensure section exists
            if section not in config_data:
                config_data[section] = {}
            elif not isinstance(config_data[section], dict):
                config_data[section] = {}

            # Set the nested value
            config_data[section][remaining_key] = converted_value
        else:
            # Fallback: treat as nested path by splitting all underscores
            current = config_data
            for part in key_parts[:-1]:
                if part not in current:
                    current[part] = {}
                elif not isinstance(current[part], dict):
                    current[part] = {}
                current = current[part]

            current[key_parts[-1]] = converted_value

    return config_data


def _create_default_config(config_path: Path) -> None:
    """Create a default configuration file."""
    default_config = {
        "log_level": "INFO",
        "debug_mode": False,
        "performance_monitoring": True,
        "exchanges": {
            "binance": {
                "name": "binance",
                "enabled": True,
                "symbols": ["BTCUSDT", "ETHUSDT"],
                "sandbox_mode": True,
                "depth_levels": 20,
                "update_frequency": 0.1,
                "max_spread_pct": "5.0",
                "min_liquidity": "1000",
            }
        },
        "data": {
            "cryptofeed_enabled": True,
            "cache_dir": "./data/cache",
            "batch_size": 10000,
            "use_polars": True,
            "validate_timestamps": True,
            "drop_duplicates": True,
        },
        "features": {
            "short_window": 30,
            "medium_window": 300,
            "long_window": 1800,
            "enable_flow_imbalance": True,
            "enable_volume_clustering": True,
            "enable_price_persistence": True,
            "use_numba": True,
        },
        "detection": {
            "enable_rule_based": True,
            "min_iceberg_size": "10000",
            "size_consistency_threshold": 0.8,
            "time_persistence_minutes": 15,
            "enable_pattern_matching": True,
        },
        "models": {
            "primary_model": "ensemble",
            "ensemble_models": ["random_forest", "lstm"],
            "train_test_split": 0.8,
            "rf_n_estimators": 100,
            "lstm_hidden_size": 64,
            "batch_size": 32,
        },
        "trading": {
            "paper_trading": True,
            "max_position_size": "1000",
            "max_daily_trades": 100,
            "confidence_threshold": 0.7,
        },
    }

    with open(config_path, "w") as f:
        yaml.dump(default_config, f, default_flow_style=False, indent=2)
