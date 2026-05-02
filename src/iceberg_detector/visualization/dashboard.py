"""Interactive LOB (Limit Order Book) visualization dashboard.

This module provides comprehensive visualization tools for analyzing limit order book
data, including depth charts, order flow visualization, and iceberg detection overlays.
Uses plotly for interactive charts that can be embedded in web applications or
Jupyter notebooks.
"""

from datetime import datetime
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..data.models import OrderBook, OrderBookSnapshot, OrderSide
from ..models.detection import DetectionEvent


class LOBDashboard:
    """Interactive dashboard for limit order book visualization.
    
    Provides methods to create various types of order book visualizations
    including depth charts, heatmaps, and time-series analysis with optional
    iceberg detection overlays.
    """
    
    def __init__(
        self,
        theme: str = "plotly_dark",
        color_scheme: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize the LOB dashboard.
        
        Args:
            theme: Plotly theme to use for all charts
            color_scheme: Custom color scheme for different elements
        """
        self.theme = theme
        self.color_scheme = color_scheme or {
            "bid": "#00cc96",      # Green for bids
            "ask": "#ff6692",      # Red for asks
            "iceberg": "#ffa500",  # Orange for iceberg alerts
            "background": "#2b2b2b",
            "grid": "#404040",
            "text": "#ffffff"
        }
        
    def create_depth_chart(
        self,
        order_book: OrderBook,
        levels: int = 20,
        iceberg_detections: Optional[List[DetectionEvent]] = None,
        title: Optional[str] = None,
        show_spread: bool = True,
    ) -> go.Figure:
        """Create an order book depth visualization.
        
        Args:
            order_book: Order book snapshot to visualize
            levels: Number of price levels to show on each side
            iceberg_detections: Optional list of iceberg detections to overlay
            title: Custom title for the chart
            show_spread: Whether to highlight the bid-ask spread
            
        Returns:
            Plotly figure with depth chart
        """
        # Extract bid and ask data
        bid_prices, bid_sizes = self._extract_book_side_data(
            order_book.bids, levels, reverse=True
        )
        ask_prices, ask_sizes = self._extract_book_side_data(
            order_book.asks, levels, reverse=False
        )
        
        # Create figure
        fig = go.Figure()
        
        # Add bid side (step chart)
        if bid_prices:
            cumulative_bid_size = np.cumsum(bid_sizes[::-1])[::-1]  # Reverse cumsum
            fig.add_trace(go.Scatter(
                x=bid_prices,
                y=cumulative_bid_size,
                mode='lines',
                fill='tonextx',
                name='Bids',
                line=dict(
                    color=self.color_scheme["bid"],
                    width=2,
                    shape='hv'  # Step chart
                ),
                fillcolor=f"rgba(0, 204, 150, 0.3)",
                hovertemplate="<b>Bid</b><br>"
                             "Price: $%{x:,.2f}<br>"
                             "Cumulative Size: %{y:,.2f}<br>"
                             "<extra></extra>"
            ))
        
        # Add ask side (step chart)
        if ask_prices:
            cumulative_ask_size = np.cumsum(ask_sizes)
            fig.add_trace(go.Scatter(
                x=ask_prices,
                y=cumulative_ask_size,
                mode='lines',
                fill='tonextx',
                name='Asks',
                line=dict(
                    color=self.color_scheme["ask"],
                    width=2,
                    shape='hv'  # Step chart
                ),
                fillcolor=f"rgba(255, 102, 146, 0.3)",
                hovertemplate="<b>Ask</b><br>"
                             "Price: $%{x:,.2f}<br>"
                             "Cumulative Size: %{y:,.2f}<br>"
                             "<extra></extra>"
            ))
        
        # Add spread visualization
        if show_spread and order_book.bid_price and order_book.ask_price:
            fig.add_vline(
                x=float(order_book.bid_price),
                line_dash="dash",
                line_color=self.color_scheme["bid"],
                annotation_text=f"Best Bid: ${order_book.bid_price:,.2f}",
                annotation_position="top left"
            )
            fig.add_vline(
                x=float(order_book.ask_price),
                line_dash="dash",
                line_color=self.color_scheme["ask"],
                annotation_text=f"Best Ask: ${order_book.ask_price:,.2f}",
                annotation_position="top right"
            )
        
        # Add iceberg detection overlays
        if iceberg_detections:
            self._add_iceberg_overlays(fig, iceberg_detections)
        
        # Update layout
        chart_title = title or f"{order_book.symbol} Order Book Depth - {order_book.exchange}"
        fig.update_layout(
            title=chart_title,
            xaxis_title="Price ($)",
            yaxis_title="Cumulative Size",
            template=self.theme,
            hovermode='x unified',
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            )
        )
        
        return fig
    
    def create_heatmap(
        self,
        order_books: List[OrderBookSnapshot],
        price_levels: int = 50,
        time_window: int = 100,
        aggregation: str = "size",
    ) -> go.Figure:
        """Create an order book heatmap showing liquidity over time.
        
        Args:
            order_books: List of order book snapshots
            price_levels: Number of price levels to show
            time_window: Number of time periods to display
            aggregation: How to aggregate data ("size" or "order_count")
            
        Returns:
            Plotly figure with heatmap
        """
        if not order_books:
            raise ValueError("No order book data provided")
        
        # Create price grid and time series
        timestamps = [ob.timestamp for ob in order_books[-time_window:]]
        
        # Determine price range
        all_prices = []
        for ob in order_books[-time_window:]:
            if ob.order_book.bid_price:
                all_prices.append(float(ob.order_book.bid_price))
            if ob.order_book.ask_price:
                all_prices.append(float(ob.order_book.ask_price))
        
        if not all_prices:
            raise ValueError("No valid price data found")
        
        min_price = min(all_prices)
        max_price = max(all_prices)
        price_step = (max_price - min_price) / price_levels
        price_grid = np.linspace(min_price, max_price, price_levels)
        
        # Create data matrix
        heatmap_data = np.zeros((price_levels, len(timestamps)))
        
        for t_idx, ob_snapshot in enumerate(order_books[-time_window:]):
            ob = ob_snapshot.order_book
            
            # Process bid side
            for level in ob.bids.levels:
                price_val = float(level.price)
                size_val = float(getattr(level, aggregation))
                price_idx = np.searchsorted(price_grid, price_val)
                if 0 <= price_idx < price_levels:
                    heatmap_data[price_idx, t_idx] += size_val
            
            # Process ask side
            for level in ob.asks.levels:
                price_val = float(level.price)
                size_val = float(getattr(level, aggregation))
                price_idx = np.searchsorted(price_grid, price_val)
                if 0 <= price_idx < price_levels:
                    heatmap_data[price_idx, t_idx] += size_val
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=[ts.strftime("%H:%M:%S") for ts in timestamps],
            y=[f"${p:,.2f}" for p in price_grid],
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(
                title=f"Total {aggregation.title()}",
                titleside="right"
            ),
            hovertemplate="<b>Liquidity Heatmap</b><br>"
                         "Time: %{x}<br>"
                         "Price: %{y}<br>"
                         f"{aggregation.title()}: %{{z:,.2f}}<br>"
                         "<extra></extra>"
        ))
        
        # Update layout
        symbol = order_books[0].symbol if order_books else "Unknown"
        fig.update_layout(
            title=f"{symbol} Order Book Liquidity Heatmap",
            xaxis_title="Time",
            yaxis_title="Price Level",
            template=self.theme,
        )
        
        return fig
    
    def create_volume_profile(
        self,
        order_books: List[OrderBookSnapshot],
        price_bins: int = 100,
    ) -> go.Figure:
        """Create a volume profile chart showing liquidity distribution by price.
        
        Args:
            order_books: List of order book snapshots
            price_bins: Number of price bins for aggregation
            
        Returns:
            Plotly figure with volume profile
        """
        if not order_books:
            raise ValueError("No order book data provided")
        
        # Collect all price and size data
        bid_data = []
        ask_data = []
        
        for ob_snapshot in order_books:
            ob = ob_snapshot.order_book
            
            # Collect bid data
            for level in ob.bids.levels:
                bid_data.append({
                    'price': float(level.price),
                    'size': float(level.size)
                })
            
            # Collect ask data
            for level in ob.asks.levels:
                ask_data.append({
                    'price': float(level.price),
                    'size': float(level.size)
                })
        
        if not bid_data and not ask_data:
            raise ValueError("No valid order book data found")
        
        # Create DataFrames
        bid_df = pd.DataFrame(bid_data) if bid_data else pd.DataFrame(columns=['price', 'size'])
        ask_df = pd.DataFrame(ask_data) if ask_data else pd.DataFrame(columns=['price', 'size'])
        
        # Determine price range
        all_prices = []
        if not bid_df.empty:
            all_prices.extend(bid_df['price'].tolist())
        if not ask_df.empty:
            all_prices.extend(ask_df['price'].tolist())
        
        if not all_prices:
            raise ValueError("No price data found")
        
        min_price = min(all_prices)
        max_price = max(all_prices)
        
        # Create price bins
        price_edges = np.linspace(min_price, max_price, price_bins + 1)
        
        # Aggregate volume by price bins
        bid_volume = np.zeros(price_bins)
        ask_volume = np.zeros(price_bins)
        
        if not bid_df.empty:
            bid_indices = np.digitize(bid_df['price'], price_edges) - 1
            bid_indices = np.clip(bid_indices, 0, price_bins - 1)
            for i, size in zip(bid_indices, bid_df['size']):
                bid_volume[i] += size
        
        if not ask_df.empty:
            ask_indices = np.digitize(ask_df['price'], price_edges) - 1
            ask_indices = np.clip(ask_indices, 0, price_bins - 1)
            for i, size in zip(ask_indices, ask_df['size']):
                ask_volume[i] += size
        
        # Create bin centers for plotting
        bin_centers = (price_edges[:-1] + price_edges[1:]) / 2
        
        # Create figure
        fig = go.Figure()
        
        # Add bid volume bars
        fig.add_trace(go.Bar(
            x=bin_centers,
            y=bid_volume,
            name='Bid Volume',
            marker_color=self.color_scheme["bid"],
            opacity=0.7,
            hovertemplate="<b>Bid Volume</b><br>"
                         "Price Range: $%{x:,.2f}<br>"
                         "Volume: %{y:,.2f}<br>"
                         "<extra></extra>"
        ))
        
        # Add ask volume bars
        fig.add_trace(go.Bar(
            x=bin_centers,
            y=ask_volume,
            name='Ask Volume',
            marker_color=self.color_scheme["ask"],
            opacity=0.7,
            hovertemplate="<b>Ask Volume</b><br>"
                         "Price Range: $%{x:,.2f}<br>"
                         "Volume: %{y:,.2f}<br>"
                         "<extra></extra>"
        ))
        
        # Update layout
        symbol = order_books[0].symbol if order_books else "Unknown"
        fig.update_layout(
            title=f"{symbol} Volume Profile",
            xaxis_title="Price ($)",
            yaxis_title="Total Volume",
            template=self.theme,
            barmode='overlay'
        )
        
        return fig
    
    def create_multi_timeframe_view(
        self,
        order_books: List[OrderBookSnapshot],
        timeframes: List[str] = ["1m", "5m", "15m"],
        levels: int = 10,
    ) -> go.Figure:
        """Create a multi-timeframe view of order book evolution.
        
        Args:
            order_books: List of order book snapshots
            timeframes: List of timeframe strings for aggregation
            levels: Number of levels to show for each timeframe
            
        Returns:
            Plotly figure with multiple subplots
        """
        # Create subplots
        fig = make_subplots(
            rows=len(timeframes),
            cols=1,
            shared_xaxes=True,
            subplot_titles=[f"{tf} Timeframe" for tf in timeframes],
            vertical_spacing=0.05
        )
        
        # Process each timeframe
        for i, timeframe in enumerate(timeframes, 1):
            # Aggregate order books for this timeframe
            aggregated_books = self._aggregate_order_books(order_books, timeframe)
            
            for j, ob in enumerate(aggregated_books):
                # Extract bid and ask data
                bid_prices, bid_sizes = self._extract_book_side_data(
                    ob.order_book.bids, levels, reverse=True
                )
                ask_prices, ask_sizes = self._extract_book_side_data(
                    ob.order_book.asks, levels, reverse=False
                )
                
                # Add traces for this timeframe
                if bid_prices:
                    fig.add_trace(
                        go.Scatter(
                            x=bid_prices,
                            y=bid_sizes,
                            mode='lines+markers',
                            name=f'Bids {timeframe}',
                            line=dict(color=self.color_scheme["bid"]),
                            showlegend=(j == 0)  # Only show legend for first trace
                        ),
                        row=i, col=1
                    )
                
                if ask_prices:
                    fig.add_trace(
                        go.Scatter(
                            x=ask_prices,
                            y=ask_sizes,
                            mode='lines+markers',
                            name=f'Asks {timeframe}',
                            line=dict(color=self.color_scheme["ask"]),
                            showlegend=(j == 0)  # Only show legend for first trace
                        ),
                        row=i, col=1
                    )
        
        # Update layout
        symbol = order_books[0].symbol if order_books else "Unknown"
        fig.update_layout(
            title=f"{symbol} Multi-Timeframe Order Book Analysis",
            template=self.theme,
            height=200 * len(timeframes)
        )
        
        # Update axes labels
        for i in range(1, len(timeframes) + 1):
            fig.update_xaxes(title_text="Price ($)", row=i, col=1)
            fig.update_yaxes(title_text="Size", row=i, col=1)
        
        return fig
    
    def _extract_book_side_data(
        self,
        book_side: Any,
        levels: int,
        reverse: bool = False,
    ) -> Tuple[List[float], List[float]]:
        """Extract price and size data from order book side.
        
        Args:
            book_side: OrderBookSide instance
            levels: Number of levels to extract
            reverse: Whether to reverse the order (for bids)
            
        Returns:
            Tuple of (prices, sizes) lists
        """
        prices = []
        sizes = []
        
        levels_to_process = book_side.levels[:levels]
        if reverse:
            levels_to_process = list(reversed(levels_to_process))
        
        for level in levels_to_process:
            prices.append(float(level.price))
            sizes.append(float(level.size))
        
        return prices, sizes
    
    def _add_iceberg_overlays(
        self,
        fig: go.Figure,
        detections: List[DetectionEvent],
    ) -> None:
        """Add iceberg detection overlays to a figure.
        
        Args:
            fig: Plotly figure to add overlays to
            detections: List of iceberg detections
        """
        for detection in detections:
            # Calculate hidden size (estimated - visible)
            hidden_size = detection.estimated_size - detection.visible_size
            
            # Add vertical line at detection price
            fig.add_vline(
                x=float(detection.price_level),
                line_dash="dot",
                line_color=self.color_scheme["iceberg"],
                line_width=3,
                annotation_text=f"🧊 {detection.confidence.value.title()}",
                annotation_position="top"
            )
            
            # Add annotation with detection details
            fig.add_annotation(
                x=float(detection.price_level),
                y=float(hidden_size) if hidden_size else 0,
                text=f"Iceberg Detected<br>"
                     f"Method: {detection.method.value}<br>"
                     f"Confidence: {detection.confidence.value}<br>"
                     f"Hidden Size: {hidden_size or 'Unknown'}",
                showarrow=True,
                arrowhead=2,
                arrowcolor=self.color_scheme["iceberg"],
                bgcolor="rgba(255, 165, 0, 0.8)",
                bordercolor=self.color_scheme["iceberg"],
                borderwidth=2,
                font=dict(color="black")
            )
    
    def _aggregate_order_books(
        self,
        order_books: List[OrderBookSnapshot],
        timeframe: str,
    ) -> List[OrderBookSnapshot]:
        """Aggregate order books by timeframe.
        
        Args:
            order_books: List of order book snapshots
            timeframe: Timeframe string (e.g., "1m", "5m", "15m")
            
        Returns:
            List of aggregated order book snapshots
        """
        # For now, return a simple sampling based on timeframe
        # In a full implementation, this would properly aggregate data
        if timeframe == "1m":
            step = max(1, len(order_books) // 60)
        elif timeframe == "5m":
            step = max(1, len(order_books) // 12)
        elif timeframe == "15m":
            step = max(1, len(order_books) // 4)
        else:
            step = 1
        
        return order_books[::step]