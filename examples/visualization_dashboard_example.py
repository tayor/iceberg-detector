"""Example demonstrating LOB visualization dashboard usage.

This script shows how to use the LOBDashboard class to create interactive
visualizations of limit order book data, including depth charts, heatmaps,
and volume profiles with iceberg detection overlays.
"""

import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import numpy as np

from iceberg_detector.data.models import (
    Order, OrderBook, OrderBookSnapshot, OrderBookSide, OrderSide, PriceLevel
)
from iceberg_detector.models.detection import (
    IcebergDetection, DetectionConfidence, DetectionMethod, BookSide
)
from iceberg_detector.visualization.dashboard import LOBDashboard

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_sample_order_book(timestamp: datetime, symbol: str = "BTCUSDT") -> OrderBook:
    """Create a sample order book with realistic data."""
    
    # Create bid side
    bids = OrderBookSide(side=OrderSide.BUY)
    base_price = Decimal("50000")
    
    # Add bid levels with decreasing prices
    for i in range(20):
        price = base_price - Decimal(i * 10)
        size = Decimal(np.random.uniform(0.1, 5.0))
        orders = np.random.randint(1, 10)
        bids.add_level(price, size, orders)
    
    # Create ask side  
    asks = OrderBookSide(side=OrderSide.SELL)
    
    # Add ask levels with increasing prices
    for i in range(20):
        price = base_price + Decimal(10) + Decimal(i * 10)
        size = Decimal(np.random.uniform(0.1, 5.0))
        orders = np.random.randint(1, 10)
        asks.add_level(price, size, orders)
    
    # Create order book
    order_book = OrderBook(
        symbol=symbol,
        exchange="Binance",
        timestamp=timestamp,
        bids=bids,
        asks=asks,
        sequence_number=1
    )
    
    return order_book


def create_sample_detections(num_detections: int = 5) -> list[IcebergDetection]:
    """Create sample iceberg detections for demonstration."""
    
    detections = []
    base_time = datetime.now(UTC)
    
    for i in range(num_detections):
        detection = IcebergDetection(
            timestamp=base_time + timedelta(minutes=i * 5),
            symbol="BTCUSDT",
            exchange="Binance",
            price=Decimal("50000") + Decimal(np.random.uniform(-500, 500)),
            side=BookSide.BID if i % 2 == 0 else BookSide.ASK,
            confidence=np.random.choice(list(DetectionConfidence)),
            detection_method=np.random.choice(list(DetectionMethod)),
            estimated_hidden_size=Decimal(np.random.uniform(10, 100)),
            pattern_strength=np.random.uniform(0.5, 1.0),
            market_impact_score=np.random.uniform(0.0, 1.0)
        )
        detections.append(detection)
    
    return detections


def create_sample_order_book_history(num_snapshots: int = 100) -> list[OrderBookSnapshot]:
    """Create a series of order book snapshots for historical analysis."""
    
    snapshots = []
    base_time = datetime.now(UTC) - timedelta(hours=1)
    
    for i in range(num_snapshots):
        timestamp = base_time + timedelta(seconds=i * 36)  # Every 36 seconds
        order_book = create_sample_order_book(timestamp)
        
        # Add some random variation to simulate market movement
        price_drift = Decimal(np.random.uniform(-0.01, 0.01))
        
        # Adjust all prices slightly
        for level in order_book.bids.levels:
            level = PriceLevel(
                price=level.price * (1 + price_drift),
                size=level.size,
                order_count=level.order_count
            )
        
        snapshot = OrderBookSnapshot(
            order_book=order_book,
            metadata={"snapshot_id": i, "market_session": "regular"}
        )
        snapshots.append(snapshot)
    
    return snapshots


def demonstrate_depth_chart():
    """Demonstrate order book depth chart visualization."""
    logger.info("Creating depth chart demonstration...")
    
    # Create sample data
    order_book = create_sample_order_book(datetime.now(UTC))
    detections = create_sample_detections(3)
    
    # Create dashboard
    dashboard = LOBDashboard(theme="plotly_dark")
    
    # Create depth chart
    fig = dashboard.create_depth_chart(
        order_book=order_book,
        levels=15,
        iceberg_detections=detections,
        title="BTCUSDT Order Book Depth with Iceberg Detections",
        show_spread=True
    )
    
    # Save to HTML file
    fig.write_html("order_book_depth_chart.html")
    logger.info("Depth chart saved as 'order_book_depth_chart.html'")
    
    # Display chart (if running in interactive environment)
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_heatmap():
    """Demonstrate order book heatmap visualization."""
    logger.info("Creating heatmap demonstration...")
    
    # Create sample historical data
    snapshots = create_sample_order_book_history(50)
    
    # Create dashboard
    dashboard = LOBDashboard(theme="plotly_dark")
    
    # Create heatmap
    fig = dashboard.create_heatmap(
        order_books=snapshots,
        price_levels=30,
        time_window=50,
        aggregation="size"
    )
    
    # Save to HTML file
    fig.write_html("order_book_heatmap.html")
    logger.info("Heatmap saved as 'order_book_heatmap.html'")
    
    # Display chart
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_volume_profile():
    """Demonstrate volume profile visualization."""
    logger.info("Creating volume profile demonstration...")
    
    # Create sample historical data
    snapshots = create_sample_order_book_history(30)
    
    # Create dashboard
    dashboard = LOBDashboard(theme="plotly_dark")
    
    # Create volume profile
    fig = dashboard.create_volume_profile(
        order_books=snapshots,
        price_bins=50
    )
    
    # Save to HTML file
    fig.write_html("volume_profile.html")
    logger.info("Volume profile saved as 'volume_profile.html'")
    
    # Display chart
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_multi_timeframe():
    """Demonstrate multi-timeframe analysis."""
    logger.info("Creating multi-timeframe demonstration...")
    
    # Create sample historical data
    snapshots = create_sample_order_book_history(200)
    
    # Create dashboard
    dashboard = LOBDashboard(theme="plotly_dark")
    
    # Create multi-timeframe view
    fig = dashboard.create_multi_timeframe_view(
        order_books=snapshots,
        timeframes=["1m", "5m", "15m"],
        levels=10
    )
    
    # Save to HTML file
    fig.write_html("multi_timeframe_analysis.html")
    logger.info("Multi-timeframe analysis saved as 'multi_timeframe_analysis.html'")
    
    # Display chart
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def main():
    """Run all visualization demonstrations."""
    logger.info("Starting LOB Dashboard visualization demonstrations...")
    
    try:
        # Run demonstrations
        demonstrate_depth_chart()
        demonstrate_heatmap()
        demonstrate_volume_profile()
        demonstrate_multi_timeframe()
        
        logger.info("All visualizations completed successfully!")
        logger.info("Check the generated HTML files for interactive charts:")
        logger.info("  - order_book_depth_chart.html")
        logger.info("  - order_book_heatmap.html")
        logger.info("  - volume_profile.html")
        logger.info("  - multi_timeframe_analysis.html")
        
    except Exception as e:
        logger.error(f"Error during demonstration: {e}")
        raise


if __name__ == "__main__":
    main()