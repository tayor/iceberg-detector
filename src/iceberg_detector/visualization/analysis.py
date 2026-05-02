"""Historical analysis tools for iceberg detection patterns.

This module provides comprehensive tools for analyzing historical iceberg
detection patterns, market microstructure analysis, and backtesting
visualization. Includes time-series analysis, correlation studies,
and pattern recognition visualization.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

from ..data.models import OrderBookSnapshot, Trade
from ..models.detection import IcebergDetection, DetectionConfidence, DetectionMethod


class HistoricalAnalyzer:
    """Historical analysis tools for iceberg detection patterns.
    
    Provides comprehensive analysis capabilities including pattern recognition,
    correlation analysis, market microstructure studies, and backtesting
    visualization.
    """
    
    def __init__(
        self,
        theme: str = "plotly_dark",
        color_scheme: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize the historical analyzer.
        
        Args:
            theme: Plotly theme for charts
            color_scheme: Custom color scheme
        """
        self.theme = theme
        self.color_scheme = color_scheme or {
            "primary": "#636efa",
            "secondary": "#ef553b",
            "success": "#00cc96",
            "warning": "#ffa500",
            "error": "#ff6692",
            "info": "#ab63fa",
            "neutral": "#fecb52",
            "background": "#2b2b2b",
        }
    
    def analyze_detection_patterns(
        self,
        detections: List[IcebergDetection],
        trades: Optional[List[Trade]] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Analyze historical iceberg detection patterns.
        
        Args:
            detections: List of historical iceberg detections
            trades: Optional list of trades for context
            title: Custom title for analysis
            
        Returns:
            Plotly figure with pattern analysis
        """
        if not detections:
            raise ValueError("No detection data provided")
        
        # Convert to DataFrame
        detection_data = []
        for detection in detections:
            detection_data.append({
                'timestamp': detection.timestamp,
                'price': float(detection.price),
                'confidence': detection.confidence.value,
                'method': detection.detection_method.value,
                'symbol': detection.symbol,
                'hidden_size': float(detection.estimated_hidden_size) if detection.estimated_hidden_size else 0,
                'side': detection.side.value if hasattr(detection, 'side') else 'unknown'
            })
        
        df = pd.DataFrame(detection_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        
        # Create subplots
        fig = make_subplots(
            rows=4, cols=2,
            subplot_titles=[
                'Detection Timeline', 'Price Distribution',
                'Confidence Distribution', 'Method Comparison',
                'Hourly Pattern', 'Daily Pattern',
                'Detection Clustering', 'Size Distribution'
            ],
            specs=[[{"secondary_y": True}, {"type": "histogram"}],
                   [{"type": "histogram"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "histogram"}]],
            vertical_spacing=0.08,
            horizontal_spacing=0.08
        )
        
        # 1. Detection Timeline with Price Context
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['price'],
                mode='lines',
                name='Price',
                line=dict(color=self.color_scheme["neutral"], width=1),
                opacity=0.7
            ),
            row=1, col=1
        )
        
        # Add detection events
        confidence_colors = {
            'low': self.color_scheme["info"],
            'medium': self.color_scheme["warning"],
            'high': self.color_scheme["error"],
            'very_high': '#ff0000'
        }
        
        for conf in df['confidence'].unique():
            conf_data = df[df['confidence'] == conf]
            fig.add_trace(
                go.Scatter(
                    x=conf_data.index,
                    y=conf_data['price'],
                    mode='markers',
                    name=f'{conf.title()} Confidence',
                    marker=dict(
                        color=confidence_colors.get(conf, self.color_scheme["primary"]),
                        size=8 + 2 * ['low', 'medium', 'high', 'very_high'].index(conf),
                        symbol='diamond'
                    )
                ),
                row=1, col=1
            )
        
        # 2. Price Distribution
        fig.add_trace(
            go.Histogram(
                x=df['price'],
                nbinsx=30,
                name='Price Distribution',
                marker_color=self.color_scheme["primary"],
                opacity=0.7
            ),
            row=1, col=2
        )
        
        # 3. Confidence Distribution
        confidence_counts = df['confidence'].value_counts()
        fig.add_trace(
            go.Bar(
                x=confidence_counts.index,
                y=confidence_counts.values,
                name='Confidence Levels',
                marker_color=[confidence_colors.get(conf, self.color_scheme["primary"]) 
                             for conf in confidence_counts.index]
            ),
            row=2, col=1
        )
        
        # 4. Method Comparison
        method_counts = df['method'].value_counts()
        fig.add_trace(
            go.Bar(
                x=method_counts.index,
                y=method_counts.values,
                name='Detection Methods',
                marker_color=self.color_scheme["secondary"]
            ),
            row=2, col=2
        )
        
        # 5. Hourly Pattern
        df['hour'] = df.index.hour
        hourly_counts = df.groupby('hour').size()
        fig.add_trace(
            go.Bar(
                x=hourly_counts.index,
                y=hourly_counts.values,
                name='Hourly Pattern',
                marker_color=self.color_scheme["success"]
            ),
            row=3, col=1
        )
        
        # 6. Daily Pattern
        df['day_of_week'] = df.index.day_name()
        daily_counts = df['day_of_week'].value_counts()
        days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        daily_counts = daily_counts.reindex([day for day in days_order if day in daily_counts.index])
        
        fig.add_trace(
            go.Bar(
                x=daily_counts.index,
                y=daily_counts.values,
                name='Daily Pattern',
                marker_color=self.color_scheme["warning"]
            ),
            row=3, col=2
        )
        
        # 7. Detection Clustering (Price vs Time)
        df['time_numeric'] = (df.index - df.index.min()).total_seconds()
        fig.add_trace(
            go.Scatter(
                x=df['time_numeric'],
                y=df['price'],
                mode='markers',
                name='Price vs Time',
                marker=dict(
                    color=df['hidden_size'],
                    colorscale='Viridis',
                    size=8,
                    colorbar=dict(title="Hidden Size", x=1.02)
                )
            ),
            row=4, col=1
        )
        
        # 8. Hidden Size Distribution
        if 'hidden_size' in df.columns and df['hidden_size'].sum() > 0:
            fig.add_trace(
                go.Histogram(
                    x=df[df['hidden_size'] > 0]['hidden_size'],
                    nbinsx=20,
                    name='Hidden Size Distribution',
                    marker_color=self.color_scheme["info"],
                    opacity=0.7
                ),
                row=4, col=2
            )
        
        # Update layout
        chart_title = title or "Historical Iceberg Detection Pattern Analysis"
        fig.update_layout(
            title=chart_title,
            template=self.theme,
            height=1200,
            showlegend=True
        )
        
        return fig
    
    def analyze_market_impact(
        self,
        detections: List[IcebergDetection],
        trades: List[Trade],
        price_data: List[Dict[str, Any]],
        impact_window: timedelta = timedelta(minutes=30),
        title: Optional[str] = None,
    ) -> go.Figure:
        """Analyze market impact of detected iceberg orders.
        
        Args:
            detections: List of iceberg detections
            trades: List of trades
            price_data: List of price data points
            impact_window: Time window to analyze impact
            title: Custom title
            
        Returns:
            Plotly figure with market impact analysis
        """
        if not detections or not price_data:
            raise ValueError("No detection or price data provided")
        
        # Convert price data to DataFrame
        price_df = pd.DataFrame(price_data)
        price_df['timestamp'] = pd.to_datetime(price_df['timestamp'])
        price_df.set_index('timestamp', inplace=True)
        price_df.sort_index(inplace=True)
        
        # Analyze impact for each detection
        impact_results = []
        
        for detection in detections:
            detection_time = detection.timestamp
            
            # Get price before and after detection
            pre_window = detection_time - impact_window
            post_window = detection_time + impact_window
            
            pre_data = price_df[(price_df.index >= pre_window) & 
                              (price_df.index < detection_time)]
            post_data = price_df[(price_df.index > detection_time) & 
                               (price_df.index <= post_window)]
            
            if not pre_data.empty and not post_data.empty:
                pre_price = pre_data['price'].mean()
                post_price = post_data['price'].mean()
                price_impact = (post_price - pre_price) / pre_price
                
                # Calculate volume impact if available
                volume_impact = 0
                if 'volume' in price_df.columns:
                    pre_volume = pre_data['volume'].mean()
                    post_volume = post_data['volume'].mean()
                    volume_impact = (post_volume - pre_volume) / pre_volume if pre_volume > 0 else 0
                
                impact_results.append({
                    'detection_time': detection_time,
                    'detection_price': float(detection.price),
                    'confidence': detection.confidence.value,
                    'method': detection.detection_method.value,
                    'price_impact': price_impact,
                    'volume_impact': volume_impact,
                    'pre_price': pre_price,
                    'post_price': post_price,
                    'hidden_size': float(detection.estimated_hidden_size) if detection.estimated_hidden_size else 0
                })
        
        if not impact_results:
            # Return empty figure
            fig = go.Figure()
            fig.update_layout(
                title="Market Impact Analysis (No Valid Data)",
                template=self.theme
            )
            return fig
        
        impact_df = pd.DataFrame(impact_results)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                'Price Impact vs Hidden Size',
                'Price Impact Distribution',
                'Impact by Confidence Level',
                'Impact Timeline'
            ],
            specs=[[{"type": "scatter"}, {"type": "histogram"}],
                   [{"type": "box"}, {"type": "scatter"}]]
        )
        
        # 1. Price Impact vs Hidden Size
        fig.add_trace(
            go.Scatter(
                x=impact_df['hidden_size'],
                y=impact_df['price_impact'] * 100,  # Convert to percentage
                mode='markers',
                name='Price Impact',
                marker=dict(
                    color=impact_df['price_impact'],
                    colorscale='RdYlBu_r',
                    size=8,
                    showscale=False
                ),
                hovertemplate="<b>Market Impact</b><br>"
                             "Hidden Size: %{x:,.0f}<br>"
                             "Price Impact: %{y:.2f}%<br>"
                             "<extra></extra>"
            ),
            row=1, col=1
        )
        
        # 2. Price Impact Distribution
        fig.add_trace(
            go.Histogram(
                x=impact_df['price_impact'] * 100,
                nbinsx=30,
                name='Impact Distribution',
                marker_color=self.color_scheme["primary"],
                opacity=0.7
            ),
            row=1, col=2
        )
        
        # Add vertical line at zero impact
        fig.add_vline(x=0, line_dash="dash", line_color="white", 
                     annotation_text="No Impact", row=1, col=2)
        
        # 3. Impact by Confidence Level
        for conf in impact_df['confidence'].unique():
            conf_data = impact_df[impact_df['confidence'] == conf]
            fig.add_trace(
                go.Box(
                    y=conf_data['price_impact'] * 100,
                    name=conf.title(),
                    boxpoints='all',
                    jitter=0.3,
                    pointpos=-1.8
                ),
                row=2, col=1
            )
        
        # 4. Impact Timeline
        fig.add_trace(
            go.Scatter(
                x=impact_df['detection_time'],
                y=impact_df['price_impact'] * 100,
                mode='markers+lines',
                name='Impact Over Time',
                line=dict(color=self.color_scheme["secondary"], width=1),
                marker=dict(size=6),
                hovertemplate="<b>Impact Timeline</b><br>"
                             "Time: %{x}<br>"
                             "Impact: %{y:.2f}%<br>"
                             "<extra></extra>"
            ),
            row=2, col=2
        )
        
        # Add zero impact line
        fig.add_hline(y=0, line_dash="dash", line_color="white", 
                     annotation_text="No Impact", row=2, col=2)
        
        # Update layout
        chart_title = title or f"Market Impact Analysis (±{impact_window})"
        fig.update_layout(
            title=chart_title,
            template=self.theme,
            height=800,
            showlegend=True
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Hidden Size", row=1, col=1)
        fig.update_yaxes(title_text="Price Impact (%)", row=1, col=1)
        fig.update_xaxes(title_text="Price Impact (%)", row=1, col=2)
        fig.update_yaxes(title_text="Count", row=1, col=2)
        fig.update_xaxes(title_text="Confidence Level", row=2, col=1)
        fig.update_yaxes(title_text="Price Impact (%)", row=2, col=1)
        fig.update_xaxes(title_text="Time", row=2, col=2)
        fig.update_yaxes(title_text="Price Impact (%)", row=2, col=2)
        
        return fig
    
    def analyze_correlation_matrix(
        self,
        order_books: List[OrderBookSnapshot],
        detections: List[IcebergDetection],
        features: Optional[List[str]] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create correlation matrix analysis for market features and detections.
        
        Args:
            order_books: List of order book snapshots
            detections: List of iceberg detections
            features: List of features to analyze
            title: Custom title
            
        Returns:
            Plotly figure with correlation heatmap
        """
        if not order_books:
            raise ValueError("No order book data provided")
        
        # Extract order book features
        ob_data = []
        for ob_snapshot in order_books:
            ob = ob_snapshot.order_book
            
            data_point = {
                'timestamp': ob.timestamp,
                'mid_price': float(ob.mid_price) if ob.mid_price else 0,
                'spread': float(ob.spread) if ob.spread else 0,
                'bid_depth': float(ob.bids.total_size) if ob.bids.levels else 0,
                'ask_depth': float(ob.asks.total_size) if ob.asks.levels else 0,
                'bid_levels': len(ob.bids.levels),
                'ask_levels': len(ob.asks.levels),
                'total_orders': ob.bids.total_orders + ob.asks.total_orders,
            }
            
            # Calculate additional features
            if ob.mid_price and ob.spread:
                data_point['spread_bps'] = float(ob.spread) / float(ob.mid_price) * 10000
            else:
                data_point['spread_bps'] = 0
                
            data_point['depth_imbalance'] = (
                (data_point['bid_depth'] - data_point['ask_depth']) /
                (data_point['bid_depth'] + data_point['ask_depth'])
                if (data_point['bid_depth'] + data_point['ask_depth']) > 0 else 0
            )
            
            ob_data.append(data_point)
        
        # Create DataFrame
        ob_df = pd.DataFrame(ob_data)
        ob_df['timestamp'] = pd.to_datetime(ob_df['timestamp'])
        ob_df.set_index('timestamp', inplace=True)
        
        # Add detection indicators
        ob_df['iceberg_detected'] = 0
        
        for detection in detections:
            # Find closest timestamp
            time_diffs = abs(ob_df.index - detection.timestamp)
            closest_idx = time_diffs.idxmin()
            
            if time_diffs[closest_idx] <= timedelta(minutes=1):  # Within 1 minute
                ob_df.loc[closest_idx, 'iceberg_detected'] = 1
        
        # Select features for correlation
        if features is None:
            features = [
                'mid_price', 'spread', 'spread_bps', 'bid_depth', 'ask_depth',
                'depth_imbalance', 'bid_levels', 'ask_levels', 'total_orders',
                'iceberg_detected'
            ]
        
        # Filter features that exist in DataFrame
        available_features = [f for f in features if f in ob_df.columns]
        
        # Calculate correlation matrix
        corr_matrix = ob_df[available_features].corr()
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.index,
            colorscale='RdBu',
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr_matrix.values, 3),
            texttemplate="%{text}",
            textfont={"size": 10},
            hovertemplate="<b>Correlation</b><br>"
                         "X: %{x}<br>"
                         "Y: %{y}<br>"
                         "Correlation: %{z:.3f}<br>"
                         "<extra></extra>"
        ))
        
        # Update layout
        chart_title = title or "Market Features Correlation Matrix"
        fig.update_layout(
            title=chart_title,
            template=self.theme,
            width=800,
            height=800,
        )
        
        return fig
    
    def create_backtest_summary(
        self,
        backtest_results: Dict[str, Any],
        benchmark_results: Optional[Dict[str, Any]] = None,
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create comprehensive backtesting results visualization.
        
        Args:
            backtest_results: Dictionary with backtesting metrics and data
            benchmark_results: Optional benchmark comparison results
            title: Custom title
            
        Returns:
            Plotly figure with backtest analysis
        """
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=[
                'Equity Curve', 'Drawdown',
                'Monthly Returns', 'Performance Metrics',
                'Detection Accuracy', 'Risk Metrics'
            ],
            specs=[[{"secondary_y": True}, {"type": "scatter"}],
                   [{"type": "bar"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "bar"}]],
            vertical_spacing=0.1
        )
        
        # 1. Equity Curve
        if 'equity_curve' in backtest_results:
            equity_data = backtest_results['equity_curve']
            fig.add_trace(
                go.Scatter(
                    x=equity_data['dates'],
                    y=equity_data['portfolio_value'],
                    mode='lines',
                    name='Portfolio Value',
                    line=dict(color=self.color_scheme["success"], width=2)
                ),
                row=1, col=1
            )
            
            if benchmark_results and 'equity_curve' in benchmark_results:
                bench_equity = benchmark_results['equity_curve']
                fig.add_trace(
                    go.Scatter(
                        x=bench_equity['dates'],
                        y=bench_equity['portfolio_value'],
                        mode='lines',
                        name='Benchmark',
                        line=dict(color=self.color_scheme["neutral"], width=2, dash='dash')
                    ),
                    row=1, col=1
                )
        
        # 2. Drawdown
        if 'drawdown' in backtest_results:
            drawdown_data = backtest_results['drawdown']
            fig.add_trace(
                go.Scatter(
                    x=drawdown_data['dates'],
                    y=drawdown_data['drawdown_pct'],
                    mode='lines',
                    fill='tonexty',
                    name='Drawdown',
                    line=dict(color=self.color_scheme["error"]),
                    fillcolor=f"rgba(255, 102, 146, 0.3)"
                ),
                row=1, col=2
            )
        
        # 3. Monthly Returns
        if 'monthly_returns' in backtest_results:
            monthly_data = backtest_results['monthly_returns']
            colors = [self.color_scheme["success"] if ret >= 0 else self.color_scheme["error"] 
                     for ret in monthly_data['returns']]
            
            fig.add_trace(
                go.Bar(
                    x=monthly_data['months'],
                    y=monthly_data['returns'],
                    name='Monthly Returns',
                    marker_color=colors
                ),
                row=2, col=1
            )
        
        # 4. Performance Metrics
        if 'metrics' in backtest_results:
            metrics = backtest_results['metrics']
            metric_names = list(metrics.keys())
            metric_values = list(metrics.values())
            
            fig.add_trace(
                go.Bar(
                    x=metric_names,
                    y=metric_values,
                    name='Performance Metrics',
                    marker_color=self.color_scheme["primary"]
                ),
                row=2, col=2
            )
        
        # 5. Detection Accuracy
        if 'detection_stats' in backtest_results:
            det_stats = backtest_results['detection_stats']
            
            # Create precision-recall scatter
            if 'precision_over_time' in det_stats and 'recall_over_time' in det_stats:
                fig.add_trace(
                    go.Scatter(
                        x=det_stats['recall_over_time'],
                        y=det_stats['precision_over_time'],
                        mode='markers+lines',
                        name='Precision vs Recall',
                        marker=dict(color=self.color_scheme["warning"], size=6),
                        line=dict(color=self.color_scheme["warning"], width=1)
                    ),
                    row=3, col=1
                )
        
        # 6. Risk Metrics
        if 'risk_metrics' in backtest_results:
            risk_data = backtest_results['risk_metrics']
            risk_names = list(risk_data.keys())
            risk_values = list(risk_data.values())
            
            fig.add_trace(
                go.Bar(
                    x=risk_names,
                    y=risk_values,
                    name='Risk Metrics',
                    marker_color=self.color_scheme["info"]
                ),
                row=3, col=2
            )
        
        # Update layout
        chart_title = title or "Backtesting Results Summary"
        fig.update_layout(
            title=chart_title,
            template=self.theme,
            height=1000,
            showlegend=True
        )
        
        # Update axes labels
        fig.update_yaxes(title_text="Portfolio Value ($)", row=1, col=1)
        fig.update_yaxes(title_text="Drawdown (%)", row=1, col=2)
        fig.update_yaxes(title_text="Return (%)", row=2, col=1)
        fig.update_yaxes(title_text="Value", row=2, col=2)
        fig.update_xaxes(title_text="Recall", row=3, col=1)
        fig.update_yaxes(title_text="Precision", row=3, col=1)
        fig.update_yaxes(title_text="Value", row=3, col=2)
        
        return fig
    
    def analyze_seasonal_patterns(
        self,
        detections: List[IcebergDetection],
        lookback_period: timedelta = timedelta(days=365),
        title: Optional[str] = None,
    ) -> go.Figure:
        """Analyze seasonal patterns in iceberg detection.
        
        Args:
            detections: List of iceberg detections
            lookback_period: Period to analyze
            title: Custom title
            
        Returns:
            Plotly figure with seasonal analysis
        """
        if not detections:
            raise ValueError("No detection data provided")
        
        # Filter detections by lookback period
        cutoff_date = datetime.now() - lookback_period
        filtered_detections = [d for d in detections if d.timestamp >= cutoff_date]
        
        if not filtered_detections:
            # Return empty figure
            fig = go.Figure()
            fig.update_layout(
                title="Seasonal Analysis (No Data in Period)",
                template=self.theme
            )
            return fig
        
        # Convert to DataFrame
        detection_data = []
        for detection in filtered_detections:
            detection_data.append({
                'timestamp': detection.timestamp,
                'hour': detection.timestamp.hour,
                'day_of_week': detection.timestamp.weekday(),
                'day_of_month': detection.timestamp.day,
                'month': detection.timestamp.month,
                'quarter': (detection.timestamp.month - 1) // 3 + 1,
                'confidence': detection.confidence.value,
                'price': float(detection.price)
            })
        
        df = pd.DataFrame(detection_data)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=[
                'Hourly Pattern', 'Daily Pattern', 'Monthly Pattern',
                'Quarterly Pattern', 'Weekday vs Weekend', 'Confidence by Hour'
            ],
            specs=[[{"type": "bar"}, {"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}, {"type": "box"}]]
        )
        
        # 1. Hourly Pattern
        hourly_counts = df.groupby('hour').size()
        fig.add_trace(
            go.Bar(
                x=hourly_counts.index,
                y=hourly_counts.values,
                name='Hourly Detections',
                marker_color=self.color_scheme["primary"]
            ),
            row=1, col=1
        )
        
        # 2. Daily Pattern (Day of Week)
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        daily_counts = df.groupby('day_of_week').size()
        fig.add_trace(
            go.Bar(
                x=[day_names[i] for i in daily_counts.index],
                y=daily_counts.values,
                name='Daily Detections',
                marker_color=self.color_scheme["success"]
            ),
            row=1, col=2
        )
        
        # 3. Monthly Pattern
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        monthly_counts = df.groupby('month').size()
        fig.add_trace(
            go.Bar(
                x=[month_names[i-1] for i in monthly_counts.index],
                y=monthly_counts.values,
                name='Monthly Detections',
                marker_color=self.color_scheme["warning"]
            ),
            row=1, col=3
        )
        
        # 4. Quarterly Pattern
        quarterly_counts = df.groupby('quarter').size()
        fig.add_trace(
            go.Bar(
                x=[f'Q{q}' for q in quarterly_counts.index],
                y=quarterly_counts.values,
                name='Quarterly Detections',
                marker_color=self.color_scheme["info"]
            ),
            row=2, col=1
        )
        
        # 5. Weekday vs Weekend
        df['is_weekend'] = df['day_of_week'].isin([5, 6])  # Saturday, Sunday
        weekend_counts = df['is_weekend'].value_counts()
        fig.add_trace(
            go.Bar(
                x=['Weekday' if not weekend else 'Weekend' for weekend in weekend_counts.index],
                y=weekend_counts.values,
                name='Weekend vs Weekday',
                marker_color=self.color_scheme["secondary"]
            ),
            row=2, col=2
        )
        
        # 6. Confidence Distribution by Hour
        confidence_mapping = {'low': 1, 'medium': 2, 'high': 3, 'very_high': 4}
        df['confidence_numeric'] = df['confidence'].map(confidence_mapping)
        
        for hour in sorted(df['hour'].unique())[::4]:  # Every 4th hour to avoid clutter
            hour_data = df[df['hour'] == hour]
            if not hour_data.empty:
                fig.add_trace(
                    go.Box(
                        y=hour_data['confidence_numeric'],
                        name=f'{hour:02d}:00',
                        boxpoints=False,
                        showlegend=False
                    ),
                    row=2, col=3
                )
        
        # Update layout
        chart_title = title or f"Seasonal Pattern Analysis ({lookback_period.days} days)"
        fig.update_layout(
            title=chart_title,
            template=self.theme,
            height=800,
            showlegend=True
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Hour of Day", row=1, col=1)
        fig.update_xaxes(title_text="Day of Week", row=1, col=2)
        fig.update_xaxes(title_text="Month", row=1, col=3)
        fig.update_xaxes(title_text="Quarter", row=2, col=1)
        fig.update_xaxes(title_text="Day Type", row=2, col=2)
        fig.update_xaxes(title_text="Hour", row=2, col=3)
        
        for row in range(1, 3):
            for col in range(1, 4):
                fig.update_yaxes(title_text="Detection Count", row=row, col=col)
        
        fig.update_yaxes(title_text="Confidence Level", row=2, col=3)
        
        return fig