"""Example demonstrating historical analysis visualization.

This script shows how to use the HistoricalAnalyzer class to create
comprehensive analysis visualizations including pattern recognition,
market impact analysis, correlation studies, and seasonal analysis.
"""

import logging
from datetime import UTC, datetime, timedelta
from decimal import Decimal
import numpy as np
import pandas as pd

from iceberg_detector.data.models import (
    OrderBook, OrderBookSnapshot, OrderBookSide, OrderSide, Trade, TradeType
)
from iceberg_detector.models.detection import (
    IcebergDetection, DetectionConfidence, DetectionMethod, BookSide
)
from iceberg_detector.visualization.analysis import HistoricalAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_historical_detections(
    num_detections: int = 200,
    days_back: int = 30
) -> list[IcebergDetection]:
    """Generate historical iceberg detections with realistic patterns."""
    
    detections = []
    start_time = datetime.now(UTC) - timedelta(days=days_back)
    
    confidence_levels = list(DetectionConfidence)
    methods = list(DetectionMethod)
    sides = list(BookSide)
    
    # Create patterns in the data
    for i in range(num_detections):
        # Time with some clustering around certain hours
        hours_offset = np.random.gamma(2, 2) * 24 * days_back / num_detections
        timestamp = start_time + timedelta(hours=hours_offset)
        
        # Add hourly patterns (more detections during trading hours)
        hour = timestamp.hour
        if 8 <= hour <= 16:  # Business hours
            detection_boost = 1.5
        else:
            detection_boost = 0.7
            
        # Skip some detections based on time pattern
        if np.random.random() > detection_boost * 0.6:
            continue
        
        # Price with trending behavior
        base_price = 50000 + (i / num_detections) * 5000  # Upward trend
        price_noise = np.random.normal(0, 500)
        price = Decimal(max(40000, base_price + price_noise))
        
        # Confidence based on method
        method = np.random.choice(methods, p=[0.3, 0.25, 0.25, 0.2])
        if method == DetectionMethod.ENSEMBLE:
            confidence_probs = [0.1, 0.2, 0.4, 0.3]  # Higher confidence for ensemble
        elif method == DetectionMethod.RULE_BASED:
            confidence_probs = [0.4, 0.3, 0.2, 0.1]  # Lower confidence for rules
        else:
            confidence_probs = [0.25, 0.25, 0.25, 0.25]  # Equal distribution
        
        confidence = np.random.choice(confidence_levels, p=confidence_probs)
        
        # Hidden size correlated with confidence
        if confidence == DetectionConfidence.VERY_HIGH:
            hidden_size = Decimal(np.random.uniform(100, 500))
        elif confidence == DetectionConfidence.HIGH:
            hidden_size = Decimal(np.random.uniform(50, 200))
        else:
            hidden_size = Decimal(np.random.uniform(10, 100))
        
        detection = IcebergDetection(
            timestamp=timestamp,
            symbol="BTCUSDT",
            exchange="Binance",
            price=price,
            side=np.random.choice(sides),
            confidence=confidence,
            detection_method=method,
            estimated_hidden_size=hidden_size,
            pattern_strength=np.random.uniform(0.3, 1.0),
            market_impact_score=np.random.uniform(0.0, 0.9)
        )
        detections.append(detection)
    
    return sorted(detections, key=lambda d: d.timestamp)


def generate_historical_trades(
    detections: list[IcebergDetection],
    trades_per_detection: int = 10
) -> list[Trade]:
    """Generate historical trades around detection times."""
    
    trades = []
    
    for detection in detections:
        # Generate trades around each detection
        for i in range(trades_per_detection):
            # Time spread around detection
            time_offset = timedelta(minutes=np.random.uniform(-30, 30))
            trade_time = detection.timestamp + time_offset
            
            # Price close to detection price with some spread
            price_offset = Decimal(np.random.uniform(-100, 100))
            trade_price = detection.price + price_offset
            
            # Size varies
            trade_size = Decimal(np.random.uniform(0.01, 5.0))
            
            trade = Trade(
                trade_id=f"trade_{len(trades)}_{i}",
                symbol=detection.symbol,
                price=trade_price,
                size=trade_size,
                side=np.random.choice(list(TradeType)),
                timestamp=trade_time,
                exchange=detection.exchange
            )
            trades.append(trade)
    
    return sorted(trades, key=lambda t: t.timestamp)


def generate_price_data(
    detections: list[IcebergDetection],
    points_per_day: int = 1440  # Minute-by-minute data
) -> list[dict]:
    """Generate price data for market impact analysis."""
    
    if not detections:
        return []
    
    # Create time range
    start_time = min(d.timestamp for d in detections) - timedelta(hours=1)
    end_time = max(d.timestamp for d in detections) + timedelta(hours=1)
    total_minutes = int((end_time - start_time).total_seconds() / 60)
    
    price_data = []
    current_time = start_time
    base_price = 50000.0
    
    while current_time <= end_time:
        # Random walk with some correlation to detections
        price_change = np.random.normal(0, 0.001)  # Small random changes
        
        # Check if near any detection
        for detection in detections:
            time_diff = abs((current_time - detection.timestamp).total_seconds())
            if time_diff <= 1800:  # Within 30 minutes
                # Add some impact based on detection confidence
                impact_factor = {
                    DetectionConfidence.LOW: 0.0005,
                    DetectionConfidence.MEDIUM: 0.001,
                    DetectionConfidence.HIGH: 0.002,
                    DetectionConfidence.VERY_HIGH: 0.004
                }
                price_change += np.random.normal(0, impact_factor[detection.confidence])
        
        base_price *= (1 + price_change)
        volume = np.random.uniform(0.5, 20.0)
        
        price_data.append({
            'timestamp': current_time,
            'price': max(30000, base_price),  # Floor price
            'volume': volume,
            'symbol': 'BTCUSDT'
        })
        
        current_time += timedelta(minutes=1)
    
    return price_data


def generate_order_book_history(
    detections: list[IcebergDetection],
    snapshots_per_hour: int = 60
) -> list[OrderBookSnapshot]:
    """Generate historical order book snapshots."""
    
    if not detections:
        return []
    
    start_time = min(d.timestamp for d in detections) - timedelta(hours=1)
    end_time = max(d.timestamp for d in detections) + timedelta(hours=1)
    
    snapshots = []
    current_time = start_time
    base_price = 50000.0
    
    while current_time <= end_time:
        # Update base price with random walk
        price_change = np.random.normal(0, 0.0005)
        base_price *= (1 + price_change)
        
        # Create bid side
        bids = OrderBookSide(side=OrderSide.BUY)
        for i in range(20):
            price = Decimal(base_price - (i + 1) * 10)
            size = Decimal(np.random.uniform(0.1, 8.0))
            orders = np.random.randint(1, 12)
            bids.add_level(price, size, orders)
        
        # Create ask side
        asks = OrderBookSide(side=OrderSide.SELL)
        for i in range(20):
            price = Decimal(base_price + (i + 1) * 10)
            size = Decimal(np.random.uniform(0.1, 8.0))
            orders = np.random.randint(1, 12)
            asks.add_level(price, size, orders)
        
        # Create order book
        order_book = OrderBook(
            symbol="BTCUSDT",
            exchange="Binance",
            timestamp=current_time,
            bids=bids,
            asks=asks,
            sequence_number=len(snapshots)
        )
        
        snapshot = OrderBookSnapshot(
            order_book=order_book,
            metadata={"generated": True, "snapshot_id": len(snapshots)}
        )
        snapshots.append(snapshot)
        
        # Move to next time
        current_time += timedelta(minutes=60//snapshots_per_hour)
    
    return snapshots


def demonstrate_detection_patterns():
    """Demonstrate detection pattern analysis."""
    logger.info("Creating detection pattern analysis...")
    
    # Generate sample data
    detections = generate_historical_detections(150, 30)
    trades = generate_historical_trades(detections[:20], 5)  # Subset for demo
    
    # Create analyzer
    analyzer = HistoricalAnalyzer(theme="plotly_dark")
    
    # Create pattern analysis
    fig = analyzer.analyze_detection_patterns(
        detections=detections,
        trades=trades,
        title="30-Day Historical Iceberg Detection Pattern Analysis"
    )
    
    # Save and display
    fig.write_html("detection_patterns_analysis.html")
    logger.info("Detection patterns analysis saved as 'detection_patterns_analysis.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_market_impact():
    """Demonstrate market impact analysis."""
    logger.info("Creating market impact analysis...")
    
    # Generate sample data
    detections = generate_historical_detections(50, 7)  # Smaller dataset for impact analysis
    trades = generate_historical_trades(detections, 5)
    price_data = generate_price_data(detections)
    
    # Create analyzer
    analyzer = HistoricalAnalyzer(theme="plotly_dark")
    
    # Create market impact analysis
    fig = analyzer.analyze_market_impact(
        detections=detections,
        trades=trades,
        price_data=price_data,
        impact_window=timedelta(minutes=30),
        title="Market Impact Analysis of Iceberg Detections (±30min)"
    )
    
    # Save and display
    fig.write_html("market_impact_analysis.html")
    logger.info("Market impact analysis saved as 'market_impact_analysis.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_correlation_analysis():
    """Demonstrate correlation matrix analysis."""
    logger.info("Creating correlation analysis...")
    
    # Generate sample data
    detections = generate_historical_detections(100, 14)
    order_books = generate_order_book_history(detections, 30)
    
    # Create analyzer
    analyzer = HistoricalAnalyzer(theme="plotly_dark")
    
    # Create correlation analysis
    fig = analyzer.analyze_correlation_matrix(
        order_books=order_books,
        detections=detections,
        title="Market Features vs Iceberg Detection Correlation Matrix"
    )
    
    # Save and display
    fig.write_html("correlation_analysis.html")
    logger.info("Correlation analysis saved as 'correlation_analysis.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_backtest_summary():
    """Demonstrate backtesting results summary."""
    logger.info("Creating backtesting results summary...")
    
    # Generate sample backtesting results
    dates = pd.date_range(
        start=datetime.now() - timedelta(days=90),
        end=datetime.now(),
        freq='D'
    )
    
    # Simulate portfolio performance
    initial_value = 100000
    returns = np.random.normal(0.001, 0.02, len(dates))  # Daily returns
    portfolio_values = [initial_value]
    
    for ret in returns:
        new_value = portfolio_values[-1] * (1 + ret)
        portfolio_values.append(new_value)
    
    portfolio_values = portfolio_values[1:]  # Remove initial value
    
    # Calculate drawdown
    peak = np.maximum.accumulate(portfolio_values)
    drawdown = (np.array(portfolio_values) - peak) / peak * 100
    
    # Monthly returns
    monthly_returns = np.random.normal(0.02, 0.08, 3)  # 3 months
    months = ['Jan', 'Feb', 'Mar']
    
    # Create sample backtest results
    backtest_results = {
        'equity_curve': {
            'dates': dates.tolist(),
            'portfolio_value': portfolio_values
        },
        'drawdown': {
            'dates': dates.tolist(),
            'drawdown_pct': drawdown.tolist()
        },
        'monthly_returns': {
            'months': months,
            'returns': (monthly_returns * 100).tolist()
        },
        'metrics': {
            'Total Return': f"{((portfolio_values[-1] / initial_value - 1) * 100):.2f}%",
            'Sharpe Ratio': f"{np.random.uniform(1.2, 2.5):.2f}",
            'Max Drawdown': f"{abs(drawdown.min()):.2f}%",
            'Win Rate': f"{np.random.uniform(55, 75):.1f}%"
        },
        'detection_stats': {
            'precision_over_time': np.random.uniform(0.6, 0.9, 20),
            'recall_over_time': np.random.uniform(0.5, 0.8, 20)
        },
        'risk_metrics': {
            'VaR (95%)': f"{np.random.uniform(-3, -1):.2f}%",
            'Beta': f"{np.random.uniform(0.8, 1.2):.2f}",
            'Volatility': f"{np.random.uniform(15, 25):.1f}%"
        }
    }
    
    # Create analyzer
    analyzer = HistoricalAnalyzer(theme="plotly_dark")
    
    # Create backtest summary
    fig = analyzer.create_backtest_summary(
        backtest_results=backtest_results,
        title="Iceberg Detection Strategy Backtesting Summary"
    )
    
    # Save and display
    fig.write_html("backtest_summary.html")
    logger.info("Backtest summary saved as 'backtest_summary.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def demonstrate_seasonal_patterns():
    """Demonstrate seasonal pattern analysis."""
    logger.info("Creating seasonal pattern analysis...")
    
    # Generate sample data with seasonal patterns
    detections = generate_historical_detections(300, 365)  # Full year of data
    
    # Create analyzer
    analyzer = HistoricalAnalyzer(theme="plotly_dark")
    
    # Create seasonal analysis
    fig = analyzer.analyze_seasonal_patterns(
        detections=detections,
        lookback_period=timedelta(days=365),
        title="Annual Seasonal Patterns in Iceberg Detection"
    )
    
    # Save and display
    fig.write_html("seasonal_patterns.html")
    logger.info("Seasonal patterns saved as 'seasonal_patterns.html'")
    
    try:
        fig.show()
    except Exception as e:
        logger.info(f"Could not display chart interactively: {e}")


def main():
    """Run all historical analysis demonstrations."""
    logger.info("Starting historical analysis demonstrations...")
    
    try:
        # Run demonstrations
        logger.info("1/5 - Running detection pattern analysis...")
        demonstrate_detection_patterns()
        
        logger.info("2/5 - Running market impact analysis...")
        demonstrate_market_impact()
        
        logger.info("3/5 - Running correlation analysis...")
        demonstrate_correlation_analysis()
        
        logger.info("4/5 - Running backtest summary...")
        demonstrate_backtest_summary()
        
        logger.info("5/5 - Running seasonal pattern analysis...")
        demonstrate_seasonal_patterns()
        
        logger.info("All historical analysis visualizations completed successfully!")
        logger.info("Check the generated HTML files for interactive charts:")
        logger.info("  - detection_patterns_analysis.html")
        logger.info("  - market_impact_analysis.html")
        logger.info("  - correlation_analysis.html")
        logger.info("  - backtest_summary.html")
        logger.info("  - seasonal_patterns.html")
        
    except Exception as e:
        logger.error(f"Error during demonstration: {e}")
        raise


if __name__ == "__main__":
    main()