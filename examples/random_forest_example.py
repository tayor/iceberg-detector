#!/usr/bin/env python3
"""Example demonstrating Random Forest iceberg detection.

This example shows how to:
1. Train a Random Forest model using historical data
2. Use the trained model for iceberg detection
3. Evaluate model performance
4. Save and load trained models

Run this example:
    python examples/random_forest_example.py
"""

import logging
from pathlib import Path

from iceberg_detector.config.models import load_config
from iceberg_detector.data.sample_data import SampleDataGenerator
from iceberg_detector.features.pipeline import FeatureEngineeringPipeline
from iceberg_detector.models.training import train_random_forest_from_data
from iceberg_detector.models.engine import create_detection_engine

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Run Random Forest iceberg detection example."""
    logger.info("Starting Random Forest iceberg detection example")
    
    try:
        # Load configuration
        config = load_config()
        
        # Create sample data
        logger.info("Generating sample market data...")
        from iceberg_detector.data.sample_data import SampleDataConfig
        
        sample_config = SampleDataConfig(
            symbol="BTCUSDT",
            exchange="binance"
        )
        data_generator = SampleDataGenerator(sample_config)
        
        # Generate order books with some iceberg patterns
        orderbooks = data_generator.generate_orderbooks(
            count=1000,
            include_icebergs=True,
            iceberg_probability=0.2  # 20% of order books have iceberg patterns
        )
        
        # Generate corresponding trades
        trades = data_generator.generate_trades_for_orderbooks(
            orderbooks=orderbooks,
            trades_per_book=5
        )
        
        logger.info(f"Generated {len(orderbooks)} order books and {len(trades)} trades")
        
        # Train Random Forest model
        logger.info("Training Random Forest model...")
        
        model_config = {
            'n_estimators': 50,  # Reduced for example speed
            'max_depth': 8,
            'min_samples_split': 10,
            'confidence_threshold': 0.7,
            'random_state': 42
        }
        
        save_path = Path("./models/example_random_forest.pkl")
        detector, training_results = train_random_forest_from_data(
            orderbooks=orderbooks,
            trades=trades,
            model_config=model_config,
            save_path=save_path
        )
        
        logger.info("Training completed!")
        logger.info(f"Training accuracy: {training_results['training_accuracy']:.3f}")
        logger.info(f"Test accuracy: {training_results['test_accuracy']:.3f}")
        logger.info(f"Cross-validation F1: {training_results['cv_mean_f1']:.3f} ± {training_results['cv_std_f1']:.3f}")
        
        # Print top features
        if 'feature_importance' in training_results:
            logger.info("\nTop 10 most important features:")
            for i, (feature, importance) in enumerate(list(training_results['feature_importance'].items())[:10], 1):
                logger.info(f"{i:2d}. {feature}: {importance:.4f}")
        
        # Test the trained model
        logger.info("\nTesting trained model on new data...")
        
        # Generate new test data
        test_orderbooks = data_generator.generate_orderbooks(
            count=100,
            include_icebergs=True,
            iceberg_probability=0.25
        )
        test_trades = data_generator.generate_trades_for_orderbooks(
            test_orderbooks, trades_per_book=3
        )
        
        # Create detection engine with trained model
        feature_pipeline = FeatureEngineeringPipeline()
        
        # Enable ML models in config for this example
        config.detection.enable_ml_models = True
        config.detection.model_storage_path = Path("./models")
        
        detection_engine = create_detection_engine(feature_pipeline, config.detection)
        
        # Add our trained detector to the engine
        from iceberg_detector.models.detection import DetectionMethod
        detection_engine.add_detector(DetectionMethod.RANDOM_FOREST, detector)
        
        # Run detections on test data
        detections_found = 0
        high_confidence_detections = 0
        
        for i, orderbook in enumerate(test_orderbooks[:20]):  # Test on first 20
            # Find relevant trades
            window_trades = [
                trade for trade in test_trades
                if abs((trade.timestamp - orderbook.timestamp).total_seconds()) <= 60
            ]
            
            # Run detection
            result = detection_engine.analyze_market_data(orderbook, window_trades)
            
            if result.has_detections:
                detections_found += len(result.icebergs_detected)
                
                for detection in result.icebergs_detected:
                    if detection.confidence_score >= 0.8:
                        high_confidence_detections += 1
                        
                    logger.info(f"Detection {detection.detection_id}:")
                    logger.info(f"  Confidence: {detection.confidence.value} ({detection.confidence_score:.3f})")
                    logger.info(f"  Side: {detection.side.value}")
                    logger.info(f"  Estimated size: {detection.estimated_size:.0f}")
                    logger.info(f"  Patterns: {[p.value for p in detection.patterns]}")
        
        logger.info(f"\nDetection Summary:")
        logger.info(f"Total detections: {detections_found}")
        logger.info(f"High confidence detections: {high_confidence_detections}")
        logger.info(f"Detection rate: {detections_found/20:.1%}")
        
        # Test model loading
        logger.info("\nTesting model persistence...")
        
        # Create new detector and load saved model
        from iceberg_detector.models.random_forest import RandomForestDetector
        loaded_detector = RandomForestDetector()
        loaded_detector.load_model(save_path)
        
        logger.info(f"Model loaded successfully!")
        logger.info(f"Training accuracy: {loaded_detector.training_accuracy:.3f}")
        logger.info(f"Training date: {loaded_detector.training_date}")
        logger.info(f"Feature count: {len(loaded_detector.feature_names)}")
        
        # Test prediction on a single sample
        if test_orderbooks:
            feature_pipeline_test = FeatureEngineeringPipeline()
            feature_pipeline_test.add_orderbook(test_orderbooks[0])
            features = feature_pipeline_test.calculate_all_features(test_orderbooks[0])
            
            probability = loaded_detector.predict_proba(features)
            if probability is not None:
                logger.info(f"Sample prediction probability: {probability:.3f}")
            else:
                logger.warning("Failed to make sample prediction")
        
        # Performance statistics
        stats = detector.get_detection_statistics()
        logger.info(f"\nDetector Statistics:")
        logger.info(f"Predictions made: {stats['prediction_count']}")
        logger.info(f"Average prediction time: {stats['avg_prediction_time_ms']:.2f} ms")
        logger.info(f"True positives: {stats['true_positive_count']}")
        
        logger.info("\nExample completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in Random Forest example: {e}")
        raise


if __name__ == "__main__":
    main()