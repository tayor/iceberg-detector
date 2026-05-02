"""Example of hyperparameter optimization for iceberg detection models.

This example demonstrates how to use the hyperparameter optimization module
to tune Random Forest and LSTM models for optimal performance.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

from iceberg_detector.config.models import load_config
from iceberg_detector.data.sample_data import generate_sample_data
from iceberg_detector.features.pipeline import FeatureEngineeringPipeline
from iceberg_detector.models.hyperparameter_optimization import (
    HyperparameterOptimizer,
    optimize_model_hyperparameters
)
from iceberg_detector.models.training import TrainingDataGenerator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Run hyperparameter optimization example."""
    
    logger.info("=== Hyperparameter Optimization Example ===")
    
    # Load configuration
    config = load_config()
    logger.info(f"Loaded configuration: {config.exchange}")
    
    # Generate sample data
    logger.info("Generating sample market data...")
    orderbooks, trades = generate_sample_data(
        symbol="BTC/USDT",
        exchange="binance", 
        num_snapshots=1000,
        include_trades=True
    )
    
    # Set up feature engineering
    logger.info("Setting up feature engineering pipeline...")
    feature_pipeline = FeatureEngineeringPipeline()
    
    # Generate training data
    logger.info("Preparing training data...")
    data_generator = TrainingDataGenerator(feature_pipeline)
    features, labels = data_generator.prepare_training_data(
        orderbooks=orderbooks,
        trades=trades,
        create_synthetic_labels=True
    )
    
    logger.info(f"Training data prepared: {len(features)} samples, {len(features.columns)} features")
    logger.info(f"Label distribution: {labels.value_counts().to_dict()}")
    
    # ===== EXAMPLE 1: Simple Random Forest Optimization =====
    logger.info("\n=== Example 1: Random Forest Optimization ===")
    
    # Use convenience function for simple optimization
    rf_best_params, rf_results = optimize_model_hyperparameters(
        features=features,
        labels=labels,
        model_type="random_forest",
        optimization_method="random_search",
        n_trials=20,
        save_results=True,
        output_dir=Path("models/hyperopt_results")
    )
    
    logger.info("Random Forest Optimization Results:")
    logger.info(f"  Best Score: {rf_results['best_score']:.3f}")
    logger.info(f"  Best Parameters: {rf_best_params}")
    logger.info(f"  Optimization Time: {rf_results['optimization_time_ms']:.1f} ms")
    
    # ===== EXAMPLE 2: Advanced LSTM Optimization =====
    logger.info("\n=== Example 2: Advanced LSTM Optimization ===")
    
    # Create optimizer with custom configuration
    optimizer = HyperparameterOptimizer(
        optimization_method="random_search",
        n_trials=15,  # Reduced for LSTM as it's slower
        scoring_metric="accuracy",
        random_state=42
    )
    
    # Custom LSTM parameter space
    lstm_param_space = {
        "hidden_dim": [32, 64, 128],
        "num_layers": [1, 2],
        "dropout": [0.1, 0.2, 0.3],
        "use_attention": [True, False],
        "bidirectional": [True],  # Keep bidirectional for better performance
        "confidence_threshold": [0.6, 0.7, 0.8],
        "sequence_length": [15, 20]
    }
    
    # Custom training configuration (faster for optimization)
    training_config = {
        "num_epochs": 10,  # Reduced for faster optimization
        "batch_size": 64,
        "learning_rate": 0.001,
        "patience": 3
    }
    
    lstm_best_params, lstm_results = optimizer.optimize_lstm(
        features=features,
        labels=labels,
        param_space=lstm_param_space,
        training_config=training_config
    )
    
    logger.info("LSTM Optimization Results:")
    logger.info(f"  Best Score: {lstm_results['best_score']:.3f}")
    logger.info(f"  Best Parameters: {lstm_best_params}")
    logger.info(f"  Optimization Time: {lstm_results['optimization_time_ms']:.1f} ms")
    
    # ===== EXAMPLE 3: Multiple Optimization Methods Comparison =====
    logger.info("\n=== Example 3: Comparing Optimization Methods ===")
    
    # Small parameter space for faster comparison
    small_rf_space = {
        "n_estimators": [50, 100],
        "max_depth": [5, 10],
        "confidence_threshold": [0.7]
    }
    
    methods = ["grid_search", "random_search"]
    method_results = {}
    
    for method in methods:
        logger.info(f"\nTesting {method} optimization...")
        
        method_optimizer = HyperparameterOptimizer(
            optimization_method=method,
            n_trials=10,
            scoring_metric="f1"
        )
        
        try:
            best_params, results = method_optimizer.optimize_random_forest(
                features=features,
                labels=labels,
                param_space=small_rf_space
            )
            
            method_results[method] = {
                "best_score": results["best_score"],
                "time_ms": results["optimization_time_ms"],
                "params": best_params
            }
            
            logger.info(f"  {method}: Score = {results['best_score']:.3f}, "
                       f"Time = {results['optimization_time_ms']:.1f} ms")
                       
        except Exception as e:
            logger.error(f"Error with {method}: {e}")
            method_results[method] = {"error": str(e)}
    
    # ===== EXAMPLE 4: Optimization Results Analysis =====
    logger.info("\n=== Example 4: Results Analysis ===")
    
    # Get optimization summary
    summary = optimizer.get_optimization_summary()
    logger.info("\nOptimization Summary:")
    logger.info(summary.to_string())
    
    # Save comprehensive results
    results_path = Path("models/hyperopt_results/comprehensive_optimization_results.json")
    optimizer.save_optimization_results(results_path)
    logger.info(f"Comprehensive results saved to: {results_path}")
    
    # ===== EXAMPLE 5: Using Optimized Parameters =====
    logger.info("\n=== Example 5: Training with Optimized Parameters ===")
    
    # Get best parameters for Random Forest
    best_rf_params = optimizer.get_best_params("random_forest")
    if best_rf_params:
        logger.info(f"Best Random Forest parameters: {best_rf_params}")
        
        # Train final model with optimized parameters
        from iceberg_detector.models.random_forest import RandomForestDetector
        
        optimized_rf = RandomForestDetector(**best_rf_params)
        final_results = optimized_rf.train(features, labels)
        
        logger.info(f"Final Random Forest model performance:")
        logger.info(f"  Test Accuracy: {final_results['test_accuracy']:.3f}")
        logger.info(f"  Cross-validation F1: {final_results['cv_mean_f1']:.3f} ± {final_results['cv_std_f1']:.3f}")
        
        # Save the optimized model
        model_path = Path("models/optimized_random_forest.pkl")
        optimized_rf.save_model(model_path)
        logger.info(f"Optimized model saved to: {model_path}")
    
    # ===== EXAMPLE 6: Feature Importance Analysis =====
    logger.info("\n=== Example 6: Feature Importance from Optimized Model ===")
    
    if 'optimized_rf' in locals():
        feature_importance = optimized_rf.get_feature_importance()
        logger.info("Top 10 most important features:")
        
        for i, (feature, importance) in enumerate(list(feature_importance.items())[:10]):
            logger.info(f"  {i+1:2d}. {feature}: {importance:.4f}")
    
    # ===== PERFORMANCE RECOMMENDATIONS =====
    logger.info("\n=== Performance Optimization Recommendations ===")
    
    logger.info("For production hyperparameter optimization:")
    logger.info("1. Use more trials (100-500) for thorough search")
    logger.info("2. Consider Bayesian optimization (install scikit-optimize)")
    logger.info("3. Use Optuna for advanced optimization (install optuna)")  
    logger.info("4. Implement early stopping for poor parameter combinations")
    logger.info("5. Use cross-validation for more robust evaluation")
    logger.info("6. Optimize on multiple datasets for generalization")
    
    if hasattr(optimizer, 'optimization_results') and optimizer.optimization_results:
        total_time = sum(r['optimization_time_ms'] for r in optimizer.optimization_results)
        logger.info(f"\nTotal optimization time: {total_time/1000:.1f} seconds")
    
    logger.info("\n=== Hyperparameter Optimization Example Complete ===")


if __name__ == "__main__":
    main()