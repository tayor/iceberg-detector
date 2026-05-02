"""Example demonstrating performance metrics visualization.

This script shows how to use the MetricsVisualizer class to create
comprehensive performance analysis charts including confusion matrices,
ROC curves, precision-recall curves, and temporal performance analysis.
"""

import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import numpy as np
from sklearn.metrics import make_classification

from iceberg_detector.models.detection import (
    IcebergDetection, DetectionConfidence, DetectionMethod, BookSide
)
from iceberg_detector.visualization.metrics import MetricsVisualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_sample_predictions(n_samples: int = 1000) -> tuple[list[bool], list[bool], list[float]]:
    """Generate realistic sample predictions for demonstration."""
    
    # Create realistic dataset with some class imbalance
    X, y_true = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=7,
        n_redundant=2,
        n_clusters_per_class=1,
        weights=[0.8, 0.2],  # Imbalanced classes (20% positive)
        random_state=42
    )
    
    # Simulate model predictions with realistic performance
    np.random.seed(42)
    
    # Create prediction scores (probabilities)
    # Make positive class predictions generally higher but with some overlap
    y_scores = []
    for i, label in enumerate(y_true):
        if label == 1:  # Positive class (iceberg detected)
            # Higher probability for true positives
            score = np.random.beta(7, 3)  # Skewed towards higher values
        else:  # Negative class (no iceberg)
            # Lower probability for true negatives
            score = np.random.beta(3, 7)  # Skewed towards lower values
        
        y_scores.append(score)
    
    # Convert to binary predictions using threshold of 0.5
    y_pred = [score > 0.5 for score in y_scores]
    
    return list(y_true.astype(bool)), y_pred, y_scores


def generate_sample_detections(n_detections: int = 50) -> list[IcebergDetection]:
    """Generate sample iceberg detections for temporal analysis."""
    
    detections = []
    base_time = datetime.now(UTC) - timedelta(hours=24)
    
    confidence_levels = list(DetectionConfidence)
    methods = list(DetectionMethod)
    
    for i in range(n_detections):
        # Spread detections over 24 hours with some clustering
        time_offset = np.random.exponential(scale=1440/n_detections)  # minutes
        timestamp = base_time + timedelta(minutes=i * 30 + time_offset)
        
        detection = IcebergDetection(
            timestamp=timestamp,
            symbol="BTCUSDT",
            exchange="Binance",
            price=Decimal("50000") + Decimal(np.random.uniform(-2000, 2000)),
            side=np.random.choice(list(BookSide)),
            confidence=np.random.choice(confidence_levels, p=[0.4, 0.3, 0.2, 0.1]),
            detection_method=np.random.choice(methods),
            estimated_hidden_size=Decimal(np.random.uniform(5, 200)),
            pattern_strength=np.random.uniform(0.3, 1.0),
            market_impact_score=np.random.uniform(0.0, 0.8)
        )
        detections.append(detection)
    
    return detections


def generate_ground_truth_detections(model_detections: list[IcebergDetection]) -> list[IcebergDetection]:
    """Generate ground truth detections for comparison."""
    
    ground_truth = []
    
    # Create some true positives (matching detections)
    for detection in model_detections[:len(model_detections)//2]:
        # Add some noise to ground truth timing and price
        time_noise = timedelta(minutes=np.random.uniform(-5, 5))
        price_noise = Decimal(np.random.uniform(-50, 50))
        
        gt_detection = IcebergDetection(
            timestamp=detection.timestamp + time_noise,
            symbol=detection.symbol,
            exchange=detection.exchange,
            price=detection.price + price_noise,
            side=detection.side,
            confidence=DetectionConfidence.HIGH,  # Ground truth is always high confidence
            detection_method=DetectionMethod.RULE_BASED,  # GT method
            estimated_hidden_size=detection.estimated_hidden_size,
            pattern_strength=1.0,  # Perfect pattern strength for GT
            market_impact_score=0.8
        )
        ground_truth.append(gt_detection)
    
    # Add some false negatives (ground truth not detected by model)
    base_time = datetime.now(UTC) - timedelta(hours=12)
    for i in range(len(model_detections)//4):
        fn_detection = IcebergDetection(
            timestamp=base_time + timedelta(minutes=i * 60),
            symbol="BTCUSDT",
            exchange="Binance", 
            price=Decimal("51000") + Decimal(np.random.uniform(-1000, 1000)),
            side=np.random.choice(list(BookSide)),
            confidence=DetectionConfidence.HIGH,
            detection_method=DetectionMethod.RULE_BASED,
            estimated_hidden_size=Decimal(np.random.uniform(20, 150)),
            pattern_strength=1.0,
            market_impact_score=0.7
        )
        ground_truth.append(fn_detection)
    
    return ground_truth


def demonstrate_confusion_matrix():
    """Demonstrate confusion matrix visualization."""
    logger.info("Creating confusion matrix demonstration...")
    
    # Generate sample data
    y_true, y_pred, _ = generate_sample_predictions(800)
    
    # Create visualizer
    visualizer = MetricsVisualizer(theme="plotly_dark")
    
    # Create confusion matrix
    fig = visualizer.create_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        title="Iceberg Detection Confusion Matrix",
        normalize=True
    )
    
    # Save and display
    fig.write_html("confusion_matrix.html")
    logger.info("Confusion matrix saved as 'confusion_matrix.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_roc_curve():
    """Demonstrate ROC curve visualization."""
    logger.info("Creating ROC curve demonstration...")
    
    # Generate sample data
    y_true, _, y_scores = generate_sample_predictions(1000)
    
    # Create visualizer
    visualizer = MetricsVisualizer(theme="plotly_dark")
    
    # Create ROC curve
    fig = visualizer.create_roc_curve(
        y_true=y_true,
        y_scores=y_scores,
        title="Iceberg Detection ROC Curve",
        show_threshold_points=True
    )
    
    # Save and display
    fig.write_html("roc_curve.html")
    logger.info("ROC curve saved as 'roc_curve.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_precision_recall_curve():
    """Demonstrate precision-recall curve visualization."""
    logger.info("Creating precision-recall curve demonstration...")
    
    # Generate sample data
    y_true, _, y_scores = generate_sample_predictions(1000)
    
    # Create visualizer
    visualizer = MetricsVisualizer(theme="plotly_dark")
    
    # Create precision-recall curve
    fig = visualizer.create_precision_recall_curve(
        y_true=y_true,
        y_scores=y_scores,
        title="Iceberg Detection Precision-Recall Curve"
    )
    
    # Save and display
    fig.write_html("precision_recall_curve.html")
    logger.info("Precision-recall curve saved as 'precision_recall_curve.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_performance_dashboard():
    """Demonstrate comprehensive performance dashboard."""
    logger.info("Creating performance dashboard demonstration...")
    
    # Generate sample data
    y_true, y_pred, y_scores = generate_sample_predictions(1200)
    
    # Create visualizer
    visualizer = MetricsVisualizer(theme="plotly_dark")
    
    # Create performance dashboard
    fig = visualizer.create_performance_dashboard(
        y_true=y_true,
        y_pred=y_pred,
        y_scores=y_scores,
        title="Comprehensive Iceberg Detection Performance Dashboard"
    )
    
    # Save and display
    fig.write_html("performance_dashboard.html")
    logger.info("Performance dashboard saved as 'performance_dashboard.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_temporal_performance():
    """Demonstrate temporal performance analysis."""
    logger.info("Creating temporal performance demonstration...")
    
    # Generate sample data
    model_detections = generate_sample_detections(100)
    ground_truth = generate_ground_truth_detections(model_detections)
    
    # Create visualizer
    visualizer = MetricsVisualizer(theme="plotly_dark")
    
    # Create temporal performance analysis
    fig = visualizer.create_temporal_performance(
        detections=model_detections,
        ground_truth=ground_truth,
        time_window="1H",
        title="Temporal Performance Analysis (Hourly Windows)"
    )
    
    # Save and display
    fig.write_html("temporal_performance.html")
    logger.info("Temporal performance saved as 'temporal_performance.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_method_comparison():
    """Demonstrate method comparison visualization."""
    logger.info("Creating method comparison demonstration...")
    
    # Generate sample performance results for different methods
    detection_results = {
        "rule_based": {
            "precision": 0.82,
            "recall": 0.67,
            "f1_score": 0.74,
            "accuracy": 0.89,
            "specificity": 0.94
        },
        "random_forest": {
            "precision": 0.76,
            "recall": 0.84,
            "f1_score": 0.80,
            "accuracy": 0.91,
            "specificity": 0.93
        },
        "lstm": {
            "precision": 0.88,
            "recall": 0.72,
            "f1_score": 0.79,
            "accuracy": 0.92,
            "specificity": 0.96
        },
        "ensemble": {
            "precision": 0.85,
            "recall": 0.81,
            "f1_score": 0.83,
            "accuracy": 0.93,
            "specificity": 0.95
        }
    }
    
    # Create visualizer
    visualizer = MetricsVisualizer(theme="plotly_dark")
    
    # Create method comparison
    fig = visualizer.create_method_comparison(
        detection_results=detection_results,
        title="Detection Method Performance Comparison"
    )
    
    # Save and display
    fig.write_html("method_comparison.html")
    logger.info("Method comparison saved as 'method_comparison.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def main():
    """Run all metrics visualization demonstrations."""
    logger.info("Starting metrics visualization demonstrations...")
    
    try:
        # Run demonstrations
        demonstrate_confusion_matrix()
        demonstrate_roc_curve()
        demonstrate_precision_recall_curve()
        demonstrate_performance_dashboard()
        demonstrate_temporal_performance()
        demonstrate_method_comparison()
        
        logger.info("All metrics visualizations completed successfully!")
        logger.info("Check the generated HTML files for interactive charts:")
        logger.info("  - confusion_matrix.html")
        logger.info("  - roc_curve.html")
        logger.info("  - precision_recall_curve.html")
        logger.info("  - performance_dashboard.html")
        logger.info("  - temporal_performance.html")
        logger.info("  - method_comparison.html")
        
    except Exception as e:
        logger.error(f"Error during demonstration: {e}")
        raise


if __name__ == "__main__":
    main()