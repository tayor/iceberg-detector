#!/usr/bin/env python3
"""
Example usage of the backtesting framework for iceberg detection validation.

This script demonstrates how to run comprehensive backtesting analysis
including historical data replay, performance evaluation, and accuracy assessment.
"""

import logging
from datetime import datetime, timedelta
from pathlib import Path

from iceberg_detector.backtesting import BacktestEngine, HistoricalDataReplay
from iceberg_detector.config.models import ConfigManager
from iceberg_detector.data.tardis_connector import TardisConnector
from iceberg_detector.features.pipeline import FeaturePipeline
from iceberg_detector.models.rule_based import RuleBasedDetector

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run backtesting example."""
    
    # Configuration
    config = ConfigManager()
    symbol = "BTCUSDT"
    exchange = "binance"
    
    # Define backtesting period (last 24 hours for demo)
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(hours=24)
    
    logger.info(f"Starting backtesting example for {symbol} on {exchange}")
    logger.info(f"Period: {start_time} to {end_time}")
    
    try:
        # Initialize components
        logger.info("Initializing backtesting components...")
        
        # Data source
        data_source = TardisConnector(config)
        
        # Feature pipeline
        feature_pipeline = FeaturePipeline(config)
        
        # Detection models
        detectors = [
            RuleBasedDetector()
        ]
        
        # Backtesting engine
        backtest_engine = BacktestEngine(
            data_source=data_source,
            feature_pipeline=feature_pipeline,
            detectors=detectors,
            config=config
        )
        
        # Setup output directory
        output_dir = Path("backtesting_results")
        output_dir.mkdir(exist_ok=True)
        
        # Optional: Load ground truth if available
        ground_truth_file = Path("data/ground_truth_icebergs.json")
        
        logger.info("Starting backtesting analysis...")
        
        # Run backtesting
        results = backtest_engine.run_backtest(
            symbol=symbol,
            exchange=exchange,
            start_time=start_time,
            end_time=end_time,
            output_directory=output_dir,
            ground_truth_file=ground_truth_file if ground_truth_file.exists() else None
        )
        
        # Display results summary
        print("\n" + "="*60)
        print("BACKTESTING RESULTS SUMMARY")
        print("="*60)
        
        print(f"Backtest ID: {results.backtest_id}")
        print(f"Symbol: {results.symbol}")
        print(f"Exchange: {results.exchange}")
        print(f"Period: {results.start_time} to {results.end_time}")
        
        print("\nREPLAY STATISTICS:")
        replay_stats = results.replay_statistics
        print(f"  Order books processed: {replay_stats.get('processed_orderbooks', 0):,}")
        print(f"  Trades processed: {replay_stats.get('total_trades', 0):,}")
        print(f"  Processing rate: {replay_stats.get('processing_rate_per_second', 0):.1f} OB/sec")
        print(f"  Processing errors: {replay_stats.get('processing_errors', 0)}")
        
        print("\nDETECTION RESULTS:")
        for detector_name, count in results.total_detections.items():
            print(f"  {detector_name}: {count} detections")
            
        # Performance metrics
        print("\nPERFORMANCE METRICS:")
        for detector_name in results.detector_names:
            if detector_name in results.performance_metrics:
                metrics = results.performance_metrics[detector_name]
                print(f"\n  {detector_name}:")
                print(f"    Detection rate: {metrics.get('detection_rate_per_hour', 0):.2f} per hour")
                print(f"    Coverage ratio: {metrics.get('coverage_ratio', 0):.4f}")
                
                # Accuracy metrics (if available)
                if 'precision' in metrics:
                    print(f"    Precision: {metrics['precision']:.3f}")
                    print(f"    Recall: {metrics['recall']:.3f}")
                    print(f"    F1 Score: {metrics['f1_score']:.3f}")
                    
                # Confidence metrics
                confidence = metrics.get('mean_confidence')
                if confidence is not None:
                    print(f"    Mean confidence: {confidence:.3f}")
                    
        # Validation results
        print("\nVALIDATION ANALYSIS:")
        validation = results.validation_results
        
        if 'cross_validation' in validation:
            cv = validation['cross_validation']
            if 'consensus_analysis' in cv:
                consensus = cv['consensus_analysis']
                print(f"  Detection groups: {consensus.get('total_detection_groups', 0)}")
                print(f"  High consensus: {consensus.get('high_consensus_groups', 0)}")
                
        if 'false_positive_analysis' in validation:
            fp_analysis = validation['false_positive_analysis']
            for detector_name, analysis in fp_analysis.items():
                if isinstance(analysis, dict):
                    suspicious_ratio = analysis.get('suspicious_ratio', 0)
                    print(f"  {detector_name} suspicious ratio: {suspicious_ratio:.3f}")
        
        print(f"\nDetailed results saved to: {output_dir}/{results.backtest_id}/")
        
        # Generate summary report
        generate_summary_report(results, output_dir)
        
        logger.info("Backtesting completed successfully")
        
    except Exception as e:
        logger.error(f"Backtesting failed: {e}")
        raise


def generate_summary_report(results, output_dir: Path):
    """Generate a summary report of backtesting results.
    
    Args:
        results: BacktestResults object
        output_dir: Output directory for reports
    """
    try:
        report_file = output_dir / f"{results.backtest_id}_summary.txt"
        
        with open(report_file, 'w') as f:
            f.write("ICEBERG DETECTION BACKTESTING REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Backtest ID: {results.backtest_id}\n")
            f.write(f"Symbol: {results.symbol}\n")
            f.write(f"Exchange: {results.exchange}\n")
            f.write(f"Time Period: {results.start_time} to {results.end_time}\n")
            f.write(f"Duration: {(results.end_time - results.start_time).total_seconds() / 3600:.1f} hours\n\n")
            
            # Replay statistics
            f.write("DATA PROCESSING\n")
            f.write("-" * 20 + "\n")
            replay_stats = results.replay_statistics
            f.write(f"Order books processed: {replay_stats.get('processed_orderbooks', 0):,}\n")
            f.write(f"Trades processed: {replay_stats.get('total_trades', 0):,}\n")
            f.write(f"Processing rate: {replay_stats.get('processing_rate_per_second', 0):.1f} order books/sec\n")
            f.write(f"Processing errors: {replay_stats.get('processing_errors', 0)}\n\n")
            
            # Detection results
            f.write("DETECTION RESULTS\n")
            f.write("-" * 20 + "\n")
            total_detections = sum(results.total_detections.values())
            f.write(f"Total detections: {total_detections}\n")
            
            for detector_name, count in results.total_detections.items():
                f.write(f"{detector_name}: {count} detections\n")
                
                if detector_name in results.performance_metrics:
                    metrics = results.performance_metrics[detector_name]
                    f.write(f"  - Detection rate: {metrics.get('detection_rate_per_hour', 0):.2f}/hour\n")
                    
                    if 'mean_confidence' in metrics:
                        f.write(f"  - Mean confidence: {metrics['mean_confidence']:.3f}\n")
                        
                    if 'precision' in metrics:
                        f.write(f"  - Precision: {metrics['precision']:.3f}\n")
                        f.write(f"  - Recall: {metrics['recall']:.3f}\n")
                        f.write(f"  - F1 Score: {metrics['f1_score']:.3f}\n")
                        
            f.write(f"\nGround truth available: {results.ground_truth_available}\n")
            
            # Quality assessment
            f.write("\nQUALITY ASSESSMENT\n")
            f.write("-" * 20 + "\n")
            
            if total_detections > 0:
                avg_detections_per_hour = total_detections / max((results.end_time - results.start_time).total_seconds() / 3600, 1)
                f.write(f"Average detection rate: {avg_detections_per_hour:.2f} detections/hour\n")
            
            # Validation summary
            validation = results.validation_results
            if 'consistency_analysis' in validation:
                f.write("Detection consistency analysis completed\n")
                
            if 'false_positive_analysis' in validation:
                f.write("False positive analysis completed\n")
                
            f.write("\nFor detailed results, see the JSON files in the results directory.\n")
            
        logger.info(f"Summary report saved to: {report_file}")
        
    except Exception as e:
        logger.error(f"Failed to generate summary report: {e}")


if __name__ == "__main__":
    main()