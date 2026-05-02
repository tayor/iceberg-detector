"""Real-time monitoring interface for iceberg detection system.

This module provides real-time visualization capabilities for monitoring
iceberg detection performance, market conditions, and system health.
Uses Dash for interactive web-based dashboards and plotly for real-time
chart updates.
"""

import asyncio
import json
from collections import deque
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, callback
from dash.exceptions import PreventUpdate

from ..data.models import OrderBook, OrderBookSnapshot
from ..models.detection import IcebergDetection, DetectionConfidence, DetectionMethod


class RealTimeMonitor:
    """Real-time monitoring system for iceberg detection.
    
    Provides live dashboards, alerts, and performance monitoring
    for the iceberg detection system with automatic updates.
    """
    
    def __init__(
        self,
        update_interval: int = 1000,  # milliseconds
        max_history_points: int = 1000,
        theme: str = "plotly_dark",
        color_scheme: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize the real-time monitor.
        
        Args:
            update_interval: Chart update interval in milliseconds
            max_history_points: Maximum number of historical points to keep
            theme: Plotly theme for charts
            color_scheme: Custom color scheme
        """
        self.update_interval = update_interval
        self.max_history_points = max_history_points
        self.theme = theme
        self.color_scheme = color_scheme or {
            "primary": "#636efa",
            "secondary": "#ef553b",
            "success": "#00cc96",
            "warning": "#ffa500",
            "error": "#ff6692",
            "info": "#ab63fa",
            "bid": "#00cc96",
            "ask": "#ff6692",
            "iceberg": "#ffa500",
        }
        
        # Data storage
        self.price_history: deque = deque(maxlen=max_history_points)
        self.detection_history: deque = deque(maxlen=max_history_points)
        self.performance_history: deque = deque(maxlen=max_history_points)
        self.order_book_history: deque = deque(maxlen=max_history_points)
        
        # Alert system
        self.alert_callbacks: List[Callable] = []
        self.alert_thresholds = {
            "price_change": 0.05,  # 5% price change
            "detection_spike": 10,  # 10 detections per minute
            "performance_drop": 0.2  # 20% performance drop
        }
        
    def add_price_data(
        self,
        timestamp: datetime,
        symbol: str,
        price: float,
        volume: float,
    ) -> None:
        """Add new price data point.
        
        Args:
            timestamp: Data timestamp
            symbol: Trading symbol
            price: Current price
            volume: Trading volume
        """
        data_point = {
            'timestamp': timestamp,
            'symbol': symbol,
            'price': price,
            'volume': volume
        }
        self.price_history.append(data_point)
        self._check_price_alerts(data_point)
    
    def add_detection_data(
        self,
        detection: IcebergDetection,
    ) -> None:
        """Add new detection data.
        
        Args:
            detection: Iceberg detection event
        """
        detection_data = {
            'timestamp': detection.timestamp,
            'symbol': detection.symbol,
            'price': float(detection.price),
            'confidence': detection.confidence.value,
            'method': detection.detection_method.value,
            'hidden_size': float(detection.estimated_hidden_size) if detection.estimated_hidden_size else 0
        }
        self.detection_history.append(detection_data)
        self._check_detection_alerts(detection_data)
    
    def add_performance_data(
        self,
        timestamp: datetime,
        precision: float,
        recall: float,
        f1_score: float,
        detection_count: int,
    ) -> None:
        """Add performance metrics data.
        
        Args:
            timestamp: Data timestamp
            precision: Current precision score
            recall: Current recall score
            f1_score: Current F1 score
            detection_count: Number of detections in period
        """
        performance_data = {
            'timestamp': timestamp,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'detection_count': detection_count
        }
        self.performance_history.append(performance_data)
        self._check_performance_alerts(performance_data)
    
    def add_order_book_data(
        self,
        order_book_snapshot: OrderBookSnapshot,
    ) -> None:
        """Add order book data.
        
        Args:
            order_book_snapshot: Order book snapshot
        """
        ob = order_book_snapshot.order_book
        
        # Calculate key metrics
        spread = float(ob.spread) if ob.spread else 0
        mid_price = float(ob.mid_price) if ob.mid_price else 0
        bid_depth = float(ob.bids.total_size) if ob.bids.levels else 0
        ask_depth = float(ob.asks.total_size) if ob.asks.levels else 0
        
        order_book_data = {
            'timestamp': ob.timestamp,
            'symbol': ob.symbol,
            'mid_price': mid_price,
            'spread': spread,
            'bid_depth': bid_depth,
            'ask_depth': ask_depth,
            'bid_levels': len(ob.bids.levels),
            'ask_levels': len(ob.asks.levels)
        }
        self.order_book_history.append(order_book_data)
    
    def create_live_dashboard(self) -> Dash:
        """Create a live monitoring dashboard using Dash.
        
        Returns:
            Dash app instance
        """
        app = Dash(__name__)
        
        # Dashboard layout
        app.layout = html.Div([
            html.H1("Iceberg Detection - Real-Time Monitor", 
                   style={'textAlign': 'center', 'marginBottom': 30}),
            
            # Control panel
            html.Div([
                html.Div([
                    html.Label("Update Interval (ms):"),
                    dcc.Input(
                        id='update-interval',
                        type='number',
                        value=self.update_interval,
                        min=100,
                        max=10000,
                        step=100
                    ),
                ], style={'width': '20%', 'display': 'inline-block'}),
                
                html.Div([
                    html.Label("Symbol Filter:"),
                    dcc.Input(
                        id='symbol-filter',
                        type='text',
                        placeholder='Enter symbol (e.g., BTCUSDT)',
                        value='BTCUSDT'
                    ),
                ], style={'width': '20%', 'display': 'inline-block', 'marginLeft': 20}),
                
                html.Div([
                    html.Button('Start Monitoring', id='start-btn', n_clicks=0),
                    html.Button('Stop Monitoring', id='stop-btn', n_clicks=0, 
                              style={'marginLeft': 10}),
                ], style={'width': '30%', 'display': 'inline-block', 'marginLeft': 20}),
                
            ], style={'margin': '20px', 'padding': '10px', 'border': '1px solid #ddd'}),
            
            # Status indicators
            html.Div([
                html.Div([
                    html.H4("System Status", style={'margin': 0}),
                    html.P(id='status-indicator', children="🟢 Online", 
                          style={'fontSize': 18, 'margin': 0})
                ], style={'width': '25%', 'display': 'inline-block', 'textAlign': 'center'}),
                
                html.Div([
                    html.H4("Active Detections", style={'margin': 0}),
                    html.P(id='detection-count', children="0", 
                          style={'fontSize': 24, 'fontWeight': 'bold', 'margin': 0})
                ], style={'width': '25%', 'display': 'inline-block', 'textAlign': 'center'}),
                
                html.Div([
                    html.H4("Current Precision", style={'margin': 0}),
                    html.P(id='current-precision', children="N/A", 
                          style={'fontSize': 24, 'fontWeight': 'bold', 'margin': 0})
                ], style={'width': '25%', 'display': 'inline-block', 'textAlign': 'center'}),
                
                html.Div([
                    html.H4("Current Recall", style={'margin': 0}),
                    html.P(id='current-recall', children="N/A", 
                          style={'fontSize': 24, 'fontWeight': 'bold', 'margin': 0})
                ], style={'width': '25%', 'display': 'inline-block', 'textAlign': 'center'}),
                
            ], style={'margin': '20px', 'padding': '20px', 'backgroundColor': '#f8f9fa'}),
            
            # Charts
            dcc.Graph(id='price-chart'),
            dcc.Graph(id='detection-chart'),
            dcc.Graph(id='performance-chart'),
            dcc.Graph(id='order-book-chart'),
            
            # Alert panel
            html.Div([
                html.H3("Recent Alerts"),
                html.Div(id='alert-panel', style={'maxHeight': '200px', 'overflowY': 'scroll'})
            ], style={'margin': '20px', 'padding': '10px', 'border': '1px solid #ddd'}),
            
            # Auto-refresh component
            dcc.Interval(
                id='interval-component',
                interval=self.update_interval,
                n_intervals=0,
                disabled=True
            ),
            
            # Data store
            dcc.Store(id='monitoring-state', data={'active': False}),
            dcc.Store(id='alert-store', data=[]),
        ])
        
        # Callbacks
        self._register_callbacks(app)
        
        return app
    
    def create_price_chart(
        self,
        symbol_filter: Optional[str] = None,
        time_range: Optional[timedelta] = None,
    ) -> go.Figure:
        """Create real-time price chart.
        
        Args:
            symbol_filter: Filter data by symbol
            time_range: Time range to display
            
        Returns:
            Plotly figure with price and volume data
        """
        # Filter data
        data = list(self.price_history)
        if symbol_filter:
            data = [d for d in data if d['symbol'] == symbol_filter]
        if time_range:
            cutoff = datetime.now() - time_range
            data = [d for d in data if d['timestamp'] >= cutoff]
        
        if not data:
            # Return empty chart
            fig = go.Figure()
            fig.update_layout(
                title="Price Data (No Data Available)",
                template=self.theme
            )
            return fig
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            subplot_titles=['Price', 'Volume'],
            vertical_spacing=0.05,
            row_width=[0.7, 0.3]
        )
        
        # Price chart
        fig.add_trace(
            go.Scatter(
                x=df['timestamp'],
                y=df['price'],
                mode='lines',
                name='Price',
                line=dict(color=self.color_scheme["primary"]),
                hovertemplate="<b>Price</b><br>"
                             "Time: %{x}<br>"
                             "Price: $%{y:,.2f}<br>"
                             "<extra></extra>"
            ),
            row=1, col=1
        )
        
        # Volume chart
        fig.add_trace(
            go.Bar(
                x=df['timestamp'],
                y=df['volume'],
                name='Volume',
                marker_color=self.color_scheme["secondary"],
                opacity=0.7,
                hovertemplate="<b>Volume</b><br>"
                             "Time: %{x}<br>"
                             "Volume: %{y:,.2f}<br>"
                             "<extra></extra>"
            ),
            row=2, col=1
        )
        
        # Update layout
        symbol_display = symbol_filter or "All Symbols"
        fig.update_layout(
            title=f"Real-Time Price Data - {symbol_display}",
            template=self.theme,
            showlegend=False,
            height=600
        )
        
        fig.update_xaxes(title_text="Time", row=2, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        
        return fig
    
    def create_detection_chart(
        self,
        symbol_filter: Optional[str] = None,
        time_range: Optional[timedelta] = None,
    ) -> go.Figure:
        """Create real-time detection chart.
        
        Args:
            symbol_filter: Filter data by symbol
            time_range: Time range to display
            
        Returns:
            Plotly figure with detection events
        """
        # Filter data
        data = list(self.detection_history)
        if symbol_filter:
            data = [d for d in data if d['symbol'] == symbol_filter]
        if time_range:
            cutoff = datetime.now() - time_range
            data = [d for d in data if d['timestamp'] >= cutoff]
        
        if not data:
            # Return empty chart
            fig = go.Figure()
            fig.update_layout(
                title="Detection Events (No Data Available)",
                template=self.theme
            )
            return fig
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Create figure
        fig = go.Figure()
        
        # Group by confidence level
        confidence_colors = {
            'low': self.color_scheme["info"],
            'medium': self.color_scheme["warning"],
            'high': self.color_scheme["error"],
            'very_high': '#ff0000'
        }
        
        for confidence in df['confidence'].unique():
            conf_data = df[df['confidence'] == confidence]
            
            fig.add_trace(go.Scatter(
                x=conf_data['timestamp'],
                y=conf_data['price'],
                mode='markers',
                name=f'{confidence.title()} Confidence',
                marker=dict(
                    color=confidence_colors.get(confidence, self.color_scheme["primary"]),
                    size=10 + 5 * ['low', 'medium', 'high', 'very_high'].index(confidence),
                    opacity=0.8,
                    line=dict(width=2, color='white')
                ),
                hovertemplate=f"<b>Iceberg Detection</b><br>"
                             f"Time: %{{x}}<br>"
                             f"Price: $%{{y:,.2f}}<br>"
                             f"Confidence: {confidence}<br>"
                             f"<extra></extra>"
            ))
        
        # Update layout
        symbol_display = symbol_filter or "All Symbols"
        fig.update_layout(
            title=f"Real-Time Detection Events - {symbol_display}",
            xaxis_title="Time",
            yaxis_title="Price ($)",
            template=self.theme,
            showlegend=True,
            height=400
        )
        
        return fig
    
    def create_performance_chart(
        self,
        time_range: Optional[timedelta] = None,
    ) -> go.Figure:
        """Create real-time performance metrics chart.
        
        Args:
            time_range: Time range to display
            
        Returns:
            Plotly figure with performance metrics
        """
        # Filter data
        data = list(self.performance_history)
        if time_range:
            cutoff = datetime.now() - time_range
            data = [d for d in data if d['timestamp'] >= cutoff]
        
        if not data:
            # Return empty chart
            fig = go.Figure()
            fig.update_layout(
                title="Performance Metrics (No Data Available)",
                template=self.theme
            )
            return fig
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Create figure
        fig = go.Figure()
        
        # Add performance metrics
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df['precision'],
            mode='lines+markers',
            name='Precision',
            line=dict(color=self.color_scheme["success"]),
            hovertemplate="<b>Precision</b><br>"
                         "Time: %{x}<br>"
                         "Value: %{y:.3f}<br>"
                         "<extra></extra>"
        ))
        
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df['recall'],
            mode='lines+markers',
            name='Recall',
            line=dict(color=self.color_scheme["warning"]),
            hovertemplate="<b>Recall</b><br>"
                         "Time: %{x}<br>"
                         "Value: %{y:.3f}<br>"
                         "<extra></extra>"
        ))
        
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=df['f1_score'],
            mode='lines+markers',
            name='F1 Score',
            line=dict(color=self.color_scheme["primary"]),
            hovertemplate="<b>F1 Score</b><br>"
                         "Time: %{x}<br>"
                         "Value: %{y:.3f}<br>"
                         "<extra></extra>"
        ))
        
        # Add threshold lines
        fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                     annotation_text="Good Performance (0.8)")
        fig.add_hline(y=0.6, line_dash="dash", line_color="orange", 
                     annotation_text="Warning Threshold (0.6)")
        fig.add_hline(y=0.4, line_dash="dash", line_color="red", 
                     annotation_text="Poor Performance (0.4)")
        
        # Update layout
        fig.update_layout(
            title="Real-Time Performance Metrics",
            xaxis_title="Time",
            yaxis_title="Score",
            template=self.theme,
            showlegend=True,
            height=400,
            yaxis=dict(range=[0, 1])
        )
        
        return fig
    
    def add_alert_callback(self, callback: Callable[[str, str], None]) -> None:
        """Add callback function for alerts.
        
        Args:
            callback: Function to call when alert is triggered
        """
        self.alert_callbacks.append(callback)
    
    def _check_price_alerts(self, data_point: Dict[str, Any]) -> None:
        """Check for price-based alerts."""
        if len(self.price_history) < 2:
            return
        
        # Check for significant price movements
        prev_price = self.price_history[-2]['price']
        current_price = data_point['price']
        price_change = abs(current_price - prev_price) / prev_price
        
        if price_change > self.alert_thresholds['price_change']:
            direction = "increase" if current_price > prev_price else "decrease"
            message = (f"Significant price {direction} detected: "
                      f"{price_change:.2%} change in {data_point['symbol']}")
            self._trigger_alert("Price Alert", message)
    
    def _check_detection_alerts(self, detection_data: Dict[str, Any]) -> None:
        """Check for detection-based alerts."""
        # Count recent detections (last minute)
        recent_cutoff = datetime.now() - timedelta(minutes=1)
        recent_detections = [
            d for d in self.detection_history 
            if d['timestamp'] >= recent_cutoff
        ]
        
        if len(recent_detections) > self.alert_thresholds['detection_spike']:
            message = (f"Detection spike: {len(recent_detections)} detections "
                      f"in the last minute")
            self._trigger_alert("Detection Alert", message)
        
        # Check for high-confidence detections
        if detection_data['confidence'] in ['high', 'very_high']:
            message = (f"High-confidence iceberg detected at "
                      f"${detection_data['price']:.2f} in {detection_data['symbol']}")
            self._trigger_alert("High Confidence Detection", message)
    
    def _check_performance_alerts(self, performance_data: Dict[str, Any]) -> None:
        """Check for performance-based alerts."""
        # Check for performance drops
        for metric in ['precision', 'recall', 'f1_score']:
            if performance_data[metric] < (1 - self.alert_thresholds['performance_drop']):
                message = (f"Performance degradation: {metric} dropped to "
                          f"{performance_data[metric]:.2%}")
                self._trigger_alert("Performance Alert", message)
    
    def _trigger_alert(self, alert_type: str, message: str) -> None:
        """Trigger an alert."""
        alert = {
            'timestamp': datetime.now(),
            'type': alert_type,
            'message': message
        }
        
        # Call registered callbacks
        for callback in self.alert_callbacks:
            try:
                callback(alert_type, message)
            except Exception as e:
                print(f"Alert callback error: {e}")
    
    def _register_callbacks(self, app: Dash) -> None:
        """Register Dash callbacks for the monitoring interface."""
        
        @app.callback(
            [Output('monitoring-state', 'data'),
             Output('interval-component', 'disabled')],
            [Input('start-btn', 'n_clicks'),
             Input('stop-btn', 'n_clicks')],
            [State('monitoring-state', 'data')]
        )
        def toggle_monitoring(start_clicks, stop_clicks, current_state):
            if start_clicks > stop_clicks:
                return {'active': True}, False
            else:
                return {'active': False}, True
        
        @app.callback(
            [Output('price-chart', 'figure'),
             Output('detection-chart', 'figure'),
             Output('performance-chart', 'figure'),
             Output('detection-count', 'children'),
             Output('current-precision', 'children'),
             Output('current-recall', 'children')],
            [Input('interval-component', 'n_intervals')],
            [State('symbol-filter', 'value'),
             State('monitoring-state', 'data')]
        )
        def update_charts(n_intervals, symbol_filter, monitoring_state):
            if not monitoring_state.get('active', False):
                raise PreventUpdate
            
            # Create charts
            price_fig = self.create_price_chart(symbol_filter)
            detection_fig = self.create_detection_chart(symbol_filter)
            performance_fig = self.create_performance_chart()
            
            # Update metrics
            detection_count = len([d for d in self.detection_history 
                                 if d['timestamp'] >= datetime.now() - timedelta(hours=1)])
            
            current_precision = "N/A"
            current_recall = "N/A"
            if self.performance_history:
                latest_perf = self.performance_history[-1]
                current_precision = f"{latest_perf['precision']:.2%}"
                current_recall = f"{latest_perf['recall']:.2%}"
            
            return (
                price_fig, detection_fig, performance_fig,
                str(detection_count), current_precision, current_recall
            )