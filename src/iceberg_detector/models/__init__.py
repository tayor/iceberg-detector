"""Machine learning models for iceberg order detection."""

from .ab_testing import ABTestConfig, ABTestingFramework, ABTestResult, TestStrategy
from .detection import (
    BaseDetector,
    BookSide,
    DetectionConfidence,
    DetectionEvent,
    DetectionMethod,
    DetectionResult,
    IcebergPattern,
    PatternSignal,
    ThresholdConfig,
)
from .engine import DetectionEngine, EnsembleVoteDetector, create_detection_engine
from .monitoring import (
    AlertSeverity,
    MetricType,
    ModelMetrics,
    MonitoringConfig,
    PerformanceAlert,
    PerformanceMonitor,
)
from .random_forest import RandomForestDetector
from .registry import ModelMetadata, ModelRegistry, ModelStatus, ModelVersion
from .rule_based import OrderLevelTracker, RuleBasedDetector

__all__ = [
    # A/B Testing
    "ABTestConfig",
    "ABTestingFramework",
    "ABTestResult",
    "TestStrategy",
    # Detection
    "BaseDetector",
    "BookSide",
    "DetectionConfidence",
    "DetectionEvent",
    "DetectionMethod",
    "DetectionResult",
    "IcebergPattern",
    "PatternSignal",
    "ThresholdConfig",
    # Engine
    "DetectionEngine",
    "EnsembleVoteDetector",
    "create_detection_engine",
    "RandomForestDetector",
    "OrderLevelTracker",
    "RuleBasedDetector",
    # Monitoring
    "AlertSeverity",
    "MetricType",
    "ModelMetrics",
    "MonitoringConfig",
    "PerformanceAlert",
    "PerformanceMonitor",
    # Registry
    "ModelMetadata",
    "ModelRegistry",
    "ModelStatus",
    "ModelVersion",
]

# Optional modules (depend on heavy/optional ML backends like PyTorch).
try:  # pragma: no cover - optional dependency wiring
    from .ensemble import (
        EnsembleConfig,
        EnsembleDetector,
        EnsembleFactory,
        EnsembleStrategy,
    )

    __all__.extend(
        [
            "EnsembleConfig",
            "EnsembleDetector",
            "EnsembleFactory",
            "EnsembleStrategy",
        ]
    )
except ModuleNotFoundError:
    pass

try:  # pragma: no cover - optional dependency wiring
    from .lstm import LSTMDetector
    from .training import (
        ModelTrainer,
        TrainingDataGenerator,
        create_training_pipeline,
        train_lstm_from_data,
        train_random_forest_from_data,
    )

    __all__.extend(
        [
            "LSTMDetector",
            "ModelTrainer",
            "TrainingDataGenerator",
            "create_training_pipeline",
            "train_random_forest_from_data",
            "train_lstm_from_data",
        ]
    )
except ModuleNotFoundError:
    pass
