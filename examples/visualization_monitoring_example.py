"""Example demonstrating real-time monitoring dashboard.

This script shows how to use the RealTimeMonitor class to create
a live monitoring dashboard for iceberg detection systems with
automatic data updates and alerting capabilities.
"""

import asyncio
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import numpy as np

from iceberg_detector.data.models import (
    OrderBook, OrderBookSnapshot, OrderBookSide, OrderSide
)
from iceberg_detector.models.detection import (
    IcebergDetection, DetectionConfidence, DetectionMethod, BookSide
)
from iceberg_detector.visualization.monitoring import RealTimeMonitor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MockDataGenerator:
    """Mock data generator for demonstration purposes."""
    
    def __init__(self):
        self.running = False
        self.base_price = 50000.0
        self.price_drift = 0.0
        self.detection_probability = 0.05  # 5% chance per update
        
    def start(self, monitor: RealTimeMonitor, update_interval: float = 1.0):
        """Start generating mock data."""
        self.running = True
        
        def generate_data():
            while self.running:
                try:
                    # Generate price data
                    self._generate_price_data(monitor)
                    
                    # Occasionally generate detection data
                    if np.random.random() < self.detection_probability:
                        self._generate_detection_data(monitor)
                    
                    # Generate performance data (every 10 updates)
                    if np.random.random() < 0.1:
                        self._generate_performance_data(monitor)
                    
                    # Generate order book data
                    self._generate_order_book_data(monitor)
                    
                    time.sleep(update_interval)
                    
                except Exception as e:
                    logger.error(f"Error generating mock data: {e}")
                    
        # Start data generation in separate thread
        thread = threading.Thread(target=generate_data, daemon=True)
        thread.start()
        return thread
    
    def stop(self):
        """Stop generating mock data."""
        self.running = False
    
    def _generate_price_data(self, monitor: RealTimeMonitor):
        """Generate mock price data."""
        # Random walk with mean reversion
        price_change = np.random.normal(0, 0.001)  # Small random changes
        self.price_drift += price_change
        
        # Mean reversion
        self.price_drift *= 0.99
        
        # Update price
        self.base_price *= (1 + self.price_drift)
        
        # Generate volume
        volume = np.random.uniform(0.5, 10.0)
        
        monitor.add_price_data(
            timestamp=datetime.now(UTC),
            symbol="BTCUSDT",
            price=self.base_price,
            volume=volume
        )
    
    def _generate_detection_data(self, monitor: RealTimeMonitor):
        """Generate mock detection data."""
        # Create random detection
        detection = IcebergDetection(
            timestamp=datetime.now(UTC),
            symbol="BTCUSDT",
            exchange="Binance",
            price=Decimal(self.base_price + np.random.uniform(-100, 100)),
            side=np.random.choice(list(BookSide)),
            confidence=np.random.choice(list(DetectionConfidence)),
            detection_method=np.random.choice(list(DetectionMethod)),
            estimated_hidden_size=Decimal(np.random.uniform(10, 200)),
            pattern_strength=np.random.uniform(0.5, 1.0),
            market_impact_score=np.random.uniform(0.2, 0.9)
        )
        
        monitor.add_detection_data(detection)
    
    def _generate_performance_data(self, monitor: RealTimeMonitor):
        """Generate mock performance data."""
        # Simulate realistic but varying performance
        base_precision = 0.8
        base_recall = 0.75
        
        # Add some noise
        precision = base_precision + np.random.uniform(-0.15, 0.15)
        recall = base_recall + np.random.uniform(-0.15, 0.15)
        
        # Ensure valid ranges
        precision = max(0.0, min(1.0, precision))
        recall = max(0.0, min(1.0, recall))
        
        # Calculate F1 score
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        monitor.add_performance_data(
            timestamp=datetime.now(UTC),
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            detection_count=np.random.randint(0, 20)
        )
    
    def _generate_order_book_data(self, monitor: RealTimeMonitor):
        """Generate mock order book data."""
        # Create bid side
        bids = OrderBookSide(side=OrderSide.BUY)
        base_bid = self.base_price - 5
        
        for i in range(10):
            price = Decimal(base_bid - i * 10)
            size = Decimal(np.random.uniform(0.1, 5.0))
            orders = np.random.randint(1, 5)
            bids.add_level(price, size, orders)
        
        # Create ask side
        asks = OrderBookSide(side=OrderSide.SELL)
        base_ask = self.base_price + 5
        
        for i in range(10):
            price = Decimal(base_ask + i * 10)
            size = Decimal(np.random.uniform(0.1, 5.0))
            orders = np.random.randint(1, 5)
            asks.add_level(price, size, orders)
        
        # Create order book
        order_book = OrderBook(
            symbol="BTCUSDT",
            exchange="Binance",
            timestamp=datetime.now(UTC),
            bids=bids,
            asks=asks
        )
        
        snapshot = OrderBookSnapshot(order_book=order_book)
        monitor.add_order_book_data(snapshot)


def alert_callback(alert_type: str, message: str):
    """Callback function for handling alerts."""
    logger.warning(f"ALERT [{alert_type}]: {message}")


def demonstrate_static_charts():
    """Demonstrate creating static monitoring charts."""
    logger.info("Creating static monitoring charts...")
    
    # Create monitor with sample data
    monitor = RealTimeMonitor(update_interval=1000, max_history_points=100)
    
    # Generate some sample data first
    data_generator = MockDataGenerator()
    
    # Generate data for 30 seconds
    logger.info("Generating sample data for static charts...")
    for _ in range(30):
        data_generator._generate_price_data(monitor)
        if np.random.random() < 0.3:  # Higher chance for demo
            data_generator._generate_detection_data(monitor)
        if np.random.random() < 0.2:
            data_generator._generate_performance_data(monitor)
        data_generator._generate_order_book_data(monitor)
        time.sleep(0.1)  # Fast generation for demo
    
    # Create static charts
    logger.info("Creating price chart...")
    price_fig = monitor.create_price_chart("BTCUSDT")
    price_fig.write_html("monitoring_price_chart.html")
    
    logger.info("Creating detection chart...")
    detection_fig = monitor.create_detection_chart("BTCUSDT")
    detection_fig.write_html("monitoring_detection_chart.html")
    
    logger.info("Creating performance chart...")
    performance_fig = monitor.create_performance_chart()
    performance_fig.write_html("monitoring_performance_chart.html")
    
    logger.info("Static charts created successfully!")


def demonstrate_live_dashboard():
    """Demonstrate live monitoring dashboard."""
    logger.info("Setting up live monitoring dashboard...")
    
    # Create monitor
    monitor = RealTimeMonitor(update_interval=2000, max_history_points=200)
    
    # Add alert callback
    monitor.add_alert_callback(alert_callback)
    
    # Create Dash app
    app = monitor.create_live_dashboard()
    
    # Start mock data generator
    data_generator = MockDataGenerator()
    
    logger.info("Starting mock data generation...")
    generator_thread = data_generator.start(monitor, update_interval=1.0)
    
    try:
        logger.info("Starting live dashboard server...")
        logger.info("Open your browser and navigate to: http://127.0.0.1:8050")
        logger.info("Press Ctrl+C to stop the server")
        
        # Run the Dash app
        app.run_server(
            debug=False,
            host='127.0.0.1',
            port=8050,
            use_reloader=False  # Important: disable reloader to avoid threading issues
        )
        
    except KeyboardInterrupt:
        logger.info("Shutting down dashboard...")
    finally:
        # Clean up
        data_generator.stop()
        logger.info("Dashboard stopped")


def demonstrate_alert_system():
    """Demonstrate the alert system functionality."""
    logger.info("Demonstrating alert system...")
    
    # Create monitor with tight alert thresholds for demo
    monitor = RealTimeMonitor(update_interval=1000, max_history_points=50)
    monitor.alert_thresholds = {
        "price_change": 0.02,  # 2% price change (lower threshold)
        "detection_spike": 5,   # 5 detections per minute
        "performance_drop": 0.1  # 10% performance drop
    }
    
    # Add alert callback
    alerts_received = []
    def demo_alert_callback(alert_type: str, message: str):
        alerts_received.append(f"{alert_type}: {message}")
        logger.warning(f"DEMO ALERT - {alert_type}: {message}")
    
    monitor.add_alert_callback(demo_alert_callback)
    
    # Generate data that should trigger alerts
    logger.info("Generating data to trigger price change alert...")
    monitor.add_price_data(datetime.now(UTC), "BTCUSDT", 50000.0, 1.0)
    time.sleep(0.1)
    monitor.add_price_data(datetime.now(UTC), "BTCUSDT", 51500.0, 1.0)  # 3% increase
    
    logger.info("Generating data to trigger detection spike alert...")
    for i in range(7):  # More than threshold
        detection = IcebergDetection(
            timestamp=datetime.now(UTC),
            symbol="BTCUSDT",
            exchange="Binance",
            price=Decimal("50000"),
            side=BookSide.BID,
            confidence=DetectionConfidence.HIGH,
            detection_method=DetectionMethod.RULE_BASED,
            estimated_hidden_size=Decimal("100"),
            pattern_strength=0.8,
            market_impact_score=0.7
        )
        monitor.add_detection_data(detection)
        time.sleep(0.01)
    
    logger.info("Generating data to trigger performance alert...")
    monitor.add_performance_data(
        timestamp=datetime.now(UTC),
        precision=0.4,  # Low performance to trigger alert
        recall=0.3,
        f1_score=0.35,
        detection_count=5
    )
    
    # Give alerts time to process
    time.sleep(1)
    
    logger.info(f"Alert demonstration complete. Received {len(alerts_received)} alerts:")
    for i, alert in enumerate(alerts_received, 1):
        logger.info(f"  {i}. {alert}")


def main():
    """Run monitoring demonstrations."""
    logger.info("Starting real-time monitoring demonstrations...")
    
    print("Choose a demonstration:")
    print("1. Static monitoring charts")
    print("2. Live dashboard (interactive)")
    print("3. Alert system demonstration")
    print("4. All demonstrations")
    
    try:
        choice = input("Enter your choice (1-4): ").strip()
        
        if choice == "1":
            demonstrate_static_charts()
        elif choice == "2":
            demonstrate_live_dashboard()
        elif choice == "3":
            demonstrate_alert_system()
        elif choice == "4":
            demonstrate_static_charts()
            time.sleep(2)
            demonstrate_alert_system()
            time.sleep(2)
            print("\nStarting live dashboard (this will run until you press Ctrl+C)...")
            time.sleep(3)
            demonstrate_live_dashboard()
        else:
            logger.error("Invalid choice. Please select 1-4.")
            return
        
        logger.info("Monitoring demonstration completed!")
        
    except KeyboardInterrupt:
        logger.info("Demonstration interrupted by user")
    except Exception as e:
        logger.error(f"Error during demonstration: {e}")
        raise


if __name__ == "__main__":
    main()