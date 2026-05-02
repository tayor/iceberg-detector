"""
Iceberg Detector - A machine learning system for detecting hidden iceberg orders in cryptocurrency order books.
"""

from importlib import import_module

__version__ = "0.1.0"
__author__ = "Iceberg Detector Team"
__email__ = "team@icebergdetector.com"

__all__ = ["data", "features", "models", "strategies", "visualization", "utils"]


def __getattr__(name: str):
    if name in __all__:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
