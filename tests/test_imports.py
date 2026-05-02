"""Test basic package imports and structure."""


def test_package_imports():
    """Test that the main package and submodules can be imported."""
    import iceberg_detector

    assert iceberg_detector.__version__ == "0.1.0"
    assert hasattr(iceberg_detector, "data")
    assert hasattr(iceberg_detector, "features")
    assert hasattr(iceberg_detector, "models")
    assert hasattr(iceberg_detector, "strategies")
    assert hasattr(iceberg_detector, "visualization")
    assert hasattr(iceberg_detector, "utils")


def test_submodule_imports():
    """Test that submodules can be imported directly."""
    from iceberg_detector import (
        data,
        features,
        models,
        strategies,
        utils,
        visualization,
    )

    # Basic import tests - modules should exist
    assert data is not None
    assert features is not None
    assert models is not None
    assert strategies is not None
    assert visualization is not None
    assert utils is not None
