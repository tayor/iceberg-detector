#!/usr/bin/env python3
"""Example of training and using the LSTM-based iceberg detector.

This script demonstrates how to:
1. Load historical market data
2. Train an LSTM model for iceberg detection
3. Use the trained model for real-time detection
4. Analyze model performance and attention weights

Run with:
    python examples/lstm_example.py
"""

import logging
import time
from pathlib import Path
from datetime import datetime, UTC
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch

from iceberg_detector.config import load_config
from iceberg_detector.data import create_sample_order_books, create_sample_trades
from iceberg_detector.features import FeatureEngineeringPipeline
from iceberg_detector.models import LSTMDetector
from iceberg_detector.models.training import TrainingDataGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_synthetic_training_data(num_samples: int = 1000):
    """Create synthetic training data for demonstration.
    
    Args:
        num_samples: Number of samples to generate
        
    Returns:
        Tuple of (features_df, labels_series, orderbooks)
    """
    logger.info(f"Creating {num_samples} synthetic training samples...")
    
    # Create synthetic order books and trades
    orderbooks = create_sample_order_books(
        symbol="BTC-USDT",
        exchange="binance",
        count=num_samples,
        start_price=50000.0,
        price_volatility=0.02
    )
    
    trades = create_sample_trades(
        symbol="BTC-USDT",
        exchange="binance",
        count=num_samples * 5,  # More trades than orderbooks
        price_range=(49000.0, 51000.0)
    )
    
    # Set up feature engineering
    feature_pipeline = FeatureEngineeringPipeline()
    
    # Generate training data
    data_generator = TrainingDataGenerator(feature_pipeline)
    features, labels = data_generator.prepare_training_data(
        orderbooks=orderbooks,
        trades=trades,
        create_synthetic_labels=True
    )
    
    logger.info(f"Generated {len(features)} feature samples")
    logger.info(f"Positive label ratio: {labels.mean():.2%}")
    
    return features, labels, orderbooks


def train_lstm_model(features: pd.DataFrame, 
                    labels: pd.Series,
                    model_config: dict = None) -> LSTMDetector:
    """Train an LSTM model for iceberg detection.
    
    Args:
        features: Training features
        labels: Training labels
        model_config: Model configuration parameters
        
    Returns:
        Trained LSTM detector
    """
    logger.info("Training LSTM model...")
    
    # Default configuration
    default_config = {
        'hidden_dim': 64,
        'num_layers': 2,
        'dropout': 0.2,
        'use_attention': True,
        'bidirectional': True,
        'confidence_threshold': 0.7,
        'sequence_length': 20
    }
    
    if model_config:
        default_config.update(model_config)
    
    # Create detector
    detector = LSTMDetector(**default_config)
    
    # Train the model
    start_time = time.time()
    training_results = detector.train(
        features=features,
        labels=labels,
        validation_split=0.2,
        batch_size=32,
        num_epochs=50,
        learning_rate=0.001,
        patience=10
    )
    training_time = time.time() - start_time
    
    logger.info(f"Training completed in {training_time:.2f} seconds")
    logger.info(f"Final validation accuracy: {training_results['final_val_accuracy']:.3f}")
    logger.info(f"AUC score: {training_results.get('auc_score', 0):.3f}")
    
    return detector, training_results


def demonstrate_real_time_detection(detector: LSTMDetector, 
                                  orderbooks: list,
                                  features_df: pd.DataFrame):
    """Demonstrate real-time detection with the trained model.
    
    Args:
        detector: Trained LSTM detector
        orderbooks: Sample order books
        features_df: Features DataFrame
    """
    logger.info("Demonstrating real-time detection...")
    
    detections = []
    prediction_times = []
    
    # Simulate real-time processing
    for i, orderbook in enumerate(orderbooks[:100]):  # Use first 100 for demo
        if i >= len(features_df):
            break
            
        # Get features for this timestamp
        features = features_df.iloc[i].to_dict()
        
        # Measure prediction time
        start_time = time.perf_counter()
        detection_events = detector.detect(orderbook, features, [])
        prediction_time = (time.perf_counter() - start_time) * 1000
        
        prediction_times.append(prediction_time)
        detections.extend(detection_events)
        
        # Log detection events
        for detection in detection_events:
            logger.info(
                f"ICEBERG DETECTED: {detection.symbol} - "
                f"Confidence: {detection.confidence.value} "
                f"({detection.confidence_score:.3f}) - "
                f"Side: {detection.side.value} - "
                f"Estimated size: {detection.estimated_size}"
            )
    
    # Report statistics
    logger.info(f"Processed {len(orderbooks[:100])} order books")
    logger.info(f"Detected {len(detections)} iceberg patterns")
    logger.info(f"Average prediction time: {np.mean(prediction_times):.2f}ms")
    logger.info(f"Max prediction time: {np.max(prediction_times):.2f}ms")
    
    return detections, prediction_times


def analyze_attention_weights(detector: LSTMDetector,
                            features_df: pd.DataFrame,
                            sequence_length: int = 10):
    """Analyze attention weights for model interpretability.
    
    Args:
        detector: Trained LSTM detector with attention
        features_df: Features DataFrame
        sequence_length: Length of sequence to analyze
    """
    if not detector.use_attention:
        logger.warning("Model doesn't use attention - skipping attention analysis")
        return
    
    logger.info("Analyzing attention weights for interpretability...")
    
    # Create a sequence for analysis
    feature_sequence = []
    for i in range(min(sequence_length, len(features_df))):
        feature_dict = {col: features_df.iloc[i][col] for col in features_df.columns}
        feature_sequence.append(feature_dict)
    
    # Get prediction and attention weights
    if len(feature_sequence) >= 5:  # Minimum sequence length
        # Temporarily store in buffer and get attention
        original_buffer = detector.feature_buffer.copy()
        detector.feature_buffer = feature_sequence
        
        try:
            # Get attention weights by accessing model directly
            sequence = detector._prepare_sequence_for_prediction(feature_sequence)
            if sequence is not None:
                detector.model.eval()
                with torch.no_grad():
                    sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(detector.device)
                    length_tensor = torch.tensor([len(sequence)], dtype=torch.long).to(detector.device)
                    
                    output, attention_weights = detector.model(sequence_tensor, length_tensor)
                    
                    if attention_weights is not None:
                        weights = attention_weights[0].cpu().numpy()
                        
                        logger.info("Attention weights across sequence:")
                        for i, weight in enumerate(weights[:len(feature_sequence)]):
                            logger.info(f"  Position {i}: {weight:.4f}")
                        
                        # Find most important timesteps
                        important_positions = np.argsort(weights[:len(feature_sequence)])[-3:]
                        logger.info(f"Most important positions: {important_positions}")
        finally:
            detector.feature_buffer = original_buffer


def plot_training_history(training_results: dict, save_path: Path = None):
    """Plot training history and performance metrics.
    
    Args:
        training_results: Training results dictionary
        save_path: Optional path to save the plot
    """
    if 'training_history' not in training_results:
        logger.warning("No training history available for plotting")
        return
    
    history = training_results['training_history']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('LSTM Training Results', fontsize=16)
    
    # Plot training and validation loss
    epochs = [h['epoch'] for h in history]
    train_losses = [h['train_loss'] for h in history]
    val_losses = [h['val_loss'] for h in history]
    
    axes[0, 0].plot(epochs, train_losses, label='Training Loss')
    axes[0, 0].plot(epochs, val_losses, label='Validation Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Plot training and validation accuracy
    train_accuracies = [h['train_accuracy'] for h in history]
    val_accuracies = [h['val_accuracy'] for h in history]
    
    axes[0, 1].plot(epochs, train_accuracies, label='Training Accuracy')
    axes[0, 1].plot(epochs, val_accuracies, label='Validation Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Plot confusion matrix if available
    if 'confusion_matrix' in training_results:
        cm = np.array(training_results['confusion_matrix'])
        im = axes[1, 0].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        axes[1, 0].set_title('Confusion Matrix')
        axes[1, 0].set_ylabel('True Label')
        axes[1, 0].set_xlabel('Predicted Label')
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                axes[1, 0].text(j, i, format(cm[i, j], 'd'),
                               ha="center", va="center",
                               color="white" if cm[i, j] > thresh else "black")
    
    # Plot feature importance if available (use model statistics)
    axes[1, 1].text(0.5, 0.5, f"Model Statistics:\n"
                              f"Training Samples: {training_results.get('training_samples', 'N/A')}\n"
                              f"Validation Samples: {training_results.get('validation_samples', 'N/A')}\n"
                              f"Sequence Length: {training_results.get('sequence_length', 'N/A')}\n"
                              f"Input Dimension: {training_results.get('input_dim', 'N/A')}\n"
                              f"Epochs Trained: {training_results.get('epochs_trained', 'N/A')}\n"
                              f"Final Val Accuracy: {training_results.get('final_val_accuracy', 0):.3f}",
                   ha='center', va='center', transform=axes[1, 1].transAxes,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
    axes[1, 1].set_title('Training Summary')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training plot saved to {save_path}")
    
    plt.show()


def save_model_and_results(detector: LSTMDetector, 
                          training_results: dict,
                          output_dir: Path = Path("models/lstm_example")):
    """Save the trained model and results.
    
    Args:
        detector: Trained LSTM detector
        training_results: Training results
        output_dir: Output directory
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = output_dir / "lstm_detector.pkl"
    detector.save_model(model_path)
    
    # Save training results
    results_path = output_dir / "training_results.json"
    import json
    with open(results_path, 'w') as f:
        json.dump(training_results, f, indent=2, default=str)
    
    # Save model statistics
    stats_path = output_dir / "model_statistics.json"
    stats = detector.get_detection_statistics()
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2, default=str)
    
    logger.info(f"Model and results saved to {output_dir}")


def main():
    """Main function demonstrating LSTM iceberg detection."""
    logger.info("Starting LSTM Iceberg Detection Example")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    
    try:
        # Step 1: Create training data
        logger.info("=" * 50)
        logger.info("Step 1: Creating synthetic training data")
        features, labels, orderbooks = create_synthetic_training_data(num_samples=500)
        
        # Step 2: Train LSTM model
        logger.info("=" * 50)
        logger.info("Step 2: Training LSTM model")
        
        model_config = {
            'hidden_dim': 32,  # Smaller for faster training in example
            'num_layers': 2,
            'dropout': 0.1,
            'use_attention': True,
            'bidirectional': True,
            'sequence_length': 15
        }
        
        detector, training_results = train_lstm_model(features, labels, model_config)
        
        # Step 3: Demonstrate real-time detection
        logger.info("=" * 50)
        logger.info("Step 3: Demonstrating real-time detection")
        detections, prediction_times = demonstrate_real_time_detection(
            detector, orderbooks, features
        )
        
        # Step 4: Analyze attention weights
        logger.info("=" * 50)
        logger.info("Step 4: Analyzing attention weights")
        analyze_attention_weights(detector, features, sequence_length=10)
        
        # Step 5: Plot results
        logger.info("=" * 50)
        logger.info("Step 5: Plotting training results")
        plot_path = Path("models/lstm_example/training_plot.png")
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_training_history(training_results, save_path=plot_path)
        
        # Step 6: Save model and results
        logger.info("=" * 50)
        logger.info("Step 6: Saving model and results")
        save_model_and_results(detector, training_results)
        
        # Final summary
        logger.info("=" * 50)
        logger.info("LSTM Example Completed Successfully!")
        logger.info(f"Model accuracy: {training_results.get('final_val_accuracy', 0):.3f}")
        logger.info(f"Detections found: {len(detections)}")
        logger.info(f"Average prediction time: {np.mean(prediction_times):.2f}ms")
        logger.info("Model saved to: models/lstm_example/")
        
    except Exception as e:
        logger.error(f"Error in LSTM example: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()