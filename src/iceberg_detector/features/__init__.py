"""Feature engineering modules for order book microstructure signals."""

from .cache import CachedFeatureCalculator, FeatureCache
from .extractors import FeatureExtractor
from .order_flow import OrderFlowImbalanceCalculator
from .pipeline import FeatureEngineeringPipeline, create_default_pipeline
from .price_persistence import PricePersistenceAnalyzer
from .streaming import (
    StreamingBuffer,
    StreamingFeatureConfig,
    StreamingFeatureProcessor,
    StreamingFeatureResult,
    create_streaming_processor_from_config,
)
from .trade_size_distribution import TradeSizeDistributionAnalyzer
from .volume_clustering import VolumeClusteringAnalyzer

__all__ = [
    "FeatureEngineeringPipeline",
    "create_default_pipeline",
    "FeatureExtractor",
    "OrderFlowImbalanceCalculator",
    "VolumeClusteringAnalyzer",
    "PricePersistenceAnalyzer",
    "TradeSizeDistributionAnalyzer",
    "FeatureCache",
    "CachedFeatureCalculator",
    "StreamingFeatureConfig",
    "StreamingFeatureProcessor",
    "StreamingFeatureResult",
    "StreamingBuffer",
    "create_streaming_processor_from_config",
]
