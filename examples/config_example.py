#!/usr/bin/env python3
"""Example demonstrating the configuration system usage.

This example shows how to:
1. Load configuration from YAML files
2. Override settings with environment variables
3. Access configuration values in your code
4. Use different configuration profiles (development, production)
"""

import os

from iceberg_detector.config import get_config, load_config


def main():
    """Demonstrate configuration system usage."""
    print("🔧 Iceberg Detector - Configuration Example\n")

    # Example 1: Load default configuration
    print("1. Loading default configuration...")
    config = load_config("./configs/config.yaml")

    print(f"   ✓ Log level: {config.log_level}")
    print(f"   ✓ Exchanges configured: {list(config.exchanges.keys())}")
    print(f"   ✓ Primary model: {config.models.primary_model}")
    print(f"   ✓ Paper trading: {config.trading.paper_trading}")
    print()

    # Example 2: Access nested configuration values
    print("2. Accessing nested configuration values...")
    print(f"   ✓ Data batch size: {config.data.batch_size}")
    print(f"   ✓ Feature short window: {config.features.short_window} seconds")
    print(f"   ✓ Random Forest estimators: {config.models.rf_n_estimators}")
    print(f"   ✓ Binance symbols: {config.exchanges['binance'].symbols}")
    print()

    # Example 3: Environment variable overrides
    print("3. Demonstrating environment variable overrides...")

    # Set environment variables (in practice, these would be set in your shell)
    os.environ['ICEBERG_LOG_LEVEL'] = 'DEBUG'
    os.environ['ICEBERG_DEBUG_MODE'] = 'true'
    os.environ['ICEBERG_DATA_BATCH_SIZE'] = '2000'
    os.environ['ICEBERG_MODELS_RF_N_ESTIMATORS'] = '50'

    # Reload configuration to pick up environment overrides
    config_with_overrides = load_config("./configs/config.yaml")

    print("   Environment variables set:")
    print("   - ICEBERG_LOG_LEVEL=DEBUG")
    print("   - ICEBERG_DEBUG_MODE=true")
    print("   - ICEBERG_DATA_BATCH_SIZE=2000")
    print("   - ICEBERG_MODELS_RF_N_ESTIMATORS=50")
    print()
    print("   Configuration with overrides:")
    print(f"   ✓ Log level: {config_with_overrides.log_level} (was {config.log_level})")
    print(f"   ✓ Debug mode: {config_with_overrides.debug_mode} (was {config.debug_mode})")
    print(f"   ✓ Batch size: {config_with_overrides.data.batch_size} (was {config.data.batch_size})")
    print(f"   ✓ RF estimators: {config_with_overrides.models.rf_n_estimators} (was {config.models.rf_n_estimators})")
    print()

    # Clean up environment variables
    for key in ['ICEBERG_LOG_LEVEL', 'ICEBERG_DEBUG_MODE', 'ICEBERG_DATA_BATCH_SIZE', 'ICEBERG_MODELS_RF_N_ESTIMATORS']:
        if key in os.environ:
            del os.environ[key]

    # Example 4: Development configuration
    print("4. Loading development configuration...")
    dev_config = load_config("./configs/development.yaml")

    print(f"   ✓ Log level: {dev_config.log_level} (debug enabled)")
    print(f"   ✓ Batch size: {dev_config.data.batch_size} (smaller for development)")
    print(f"   ✓ RF estimators: {dev_config.models.rf_n_estimators} (fewer for faster training)")
    print(f"   ✓ Feature selection: {dev_config.features.feature_selection} (disabled for development)")
    print()

    # Example 5: Configuration validation
    print("5. Configuration validation examples...")

    # Show that configuration validates exchange symbols
    binance_config = config.exchanges['binance']
    print(f"   ✓ Binance symbols normalized to uppercase: {binance_config.symbols}")

    # Show decimal precision validation
    print(f"   ✓ Min iceberg size (Decimal): {config.detection.min_iceberg_size}")
    print(f"   ✓ Max position size (Decimal): {config.trading.max_position_size}")

    # Show enum validation
    print(f"   ✓ Exchange type enum: {binance_config.name}")
    print(f"   ✓ Model type enum: {config.models.primary_model}")
    print()

    # Example 6: Accessing configuration from anywhere
    print("6. Using get_config() to access configuration from anywhere...")
    current_config = get_config()
    print(f"   ✓ Same config instance: {current_config is dev_config}")
    print(f"   ✓ Current log level: {current_config.log_level}")
    print()

    # Example 7: Configuration serialization
    print("7. Configuration serialization...")
    config_dict = config.model_dump()
    print(f"   ✓ Configuration can be serialized to dict with {len(config_dict)} top-level keys")
    print("   ✓ Sample serialized values:")
    print(f"     - log_level: {config_dict['log_level']}")
    print(f"     - exchanges: {len(config_dict['exchanges'])} configured")
    print(f"     - data.use_polars: {config_dict['data']['use_polars']}")
    print()

    print("🎉 Configuration system examples completed!")
    print("\nNext steps:")
    print("- Copy configs/config.yaml to customize for your environment")
    print("- Set environment variables to override specific settings")
    print("- Use development.yaml for local development")
    print("- Add your exchange API keys via environment variables")


if __name__ == "__main__":
    main()

