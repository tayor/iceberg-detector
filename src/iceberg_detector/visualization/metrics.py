"""Performance metrics visualization for iceberg detection models.

This module provides comprehensive visualization tools for analyzing detection
performance, including confusion matrices, ROC curves, precision-recall curves,
and temporal performance analysis.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    auc
)

from ..models.detection import DetectionConfidence, DetectionMethod, IcebergDetection


class MetricsVisualizer:
    """Visualizer for detection performance metrics and analysis.
    
    Provides methods to create various performance visualizations including
    confusion matrices, ROC curves, precision-recall curves, and temporal
    performance analysis.
    """
    
    def __init__(
        self,
        theme: str = "plotly_dark",
        color_scheme: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize the metrics visualizer.
        
        Args:
            theme: Plotly theme to use for all charts
            color_scheme: Custom color scheme for different elements
        """
        self.theme = theme
        self.color_scheme = color_scheme or {
            "primary": "#636efa",
            "secondary": "#ef553b",
            "success": "#00cc96",
            "warning": "#ffa500",
            "error": "#ff6692",
            "info": "#ab63fa",
            "background": "#2b2b2b",
            "grid": "#404040",
            "text": "#ffffff"
        }
    
    def create_confusion_matrix(
        self,
        y_true: List[bool],
        y_pred: List[bool],
        labels: Optional[List[str]] = None,
        title: Optional[str] = None,
        normalize: bool = False,
    ) -> go.Figure:
        """Create an interactive confusion matrix visualization.
        
        Args:
            y_true: True labels (iceberg present/absent)
            y_pred: Predicted labels
            labels: Custom labels for classes
            title: Custom title for the chart
            normalize: Whether to normalize the confusion matrix
            
        Returns:
            Plotly figure with confusion matrix heatmap
        """
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length")
        
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm = np.nan_to_num(cm)  # Handle division by zero
        
        # Set default labels
        class_labels = labels or ["No Iceberg", "Iceberg"]
        
        # Create annotations for the heatmap
        annotations = []
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                value = cm[i, j]
                text = f"{value:.2%}" if normalize else str(int(value))
                annotations.append(
                    dict(
                        x=j,
                        y=i,
                        text=text,
                        showarrow=False,
                        font=dict(color="white" if value > cm.max()/2 else "black", size=16)
                    )
                )
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=class_labels,
            y=class_labels,
            colorscale="Blues",
            showscale=True,
            hovertemplate="<b>Confusion Matrix</b><br>"
                         "Predicted: %{x}<br>"
                         "Actual: %{y}<br>"
                         "Count: %{z}<br>"
                         "<extra></extra>"
        ))
        
        # Add annotations
        fig.update_layout(annotations=annotations)
        
        # Update layout
        chart_title = title or "Confusion Matrix"
        fig.update_layout(
            title=chart_title,
            xaxis_title="Predicted Label",
            yaxis_title="True Label",
            template=self.theme,
            width=500,
            height=500,
        )
        
        return fig
    
    def create_roc_curve(
        self,
        y_true: List[bool],
        y_scores: List[float],
        title: Optional[str] = None,
        show_threshold_points: bool = True,
    ) -> go.Figure:
        """Create ROC curve visualization.
        
        Args:
            y_true: True binary labels
            y_scores: Target scores (probability estimates)
            title: Custom title for the chart
            show_threshold_points: Whether to show threshold points
            
        Returns:
            Plotly figure with ROC curve
        """
        if len(y_true) != len(y_scores):
            raise ValueError("y_true and y_scores must have the same length")
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        # Create figure
        fig = go.Figure()
        
        # Add ROC curve
        fig.add_trace(go.Scatter(
            x=fpr,
            y=tpr,
            mode='lines',
            name=f'ROC Curve (AUC = {roc_auc:.3f})',
            line=dict(color=self.color_scheme["primary"], width=3),
            hovertemplate="<b>ROC Curve</b><br>"
                         "False Positive Rate: %{x:.3f}<br>"
                         "True Positive Rate: %{y:.3f}<br>"
                         "<extra></extra>"
        ))
        
        # Add diagonal reference line
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray'),
            showlegend=True
        ))
        
        # Add threshold points if requested
        if show_threshold_points:
            # Select key threshold points
            key_indices = [0, len(thresholds)//4, len(thresholds)//2, 3*len(thresholds)//4, -1]
            for idx in key_indices:
                if 0 <= idx < len(thresholds):
                    fig.add_trace(go.Scatter(
                        x=[fpr[idx]],
                        y=[tpr[idx]],
                        mode='markers',
                        name=f'Threshold = {thresholds[idx]:.3f}',
                        marker=dict(size=8, color=self.color_scheme["warning"]),
                        showlegend=False,
                        hovertemplate=f"<b>Threshold Point</b><br>"
                                     f"Threshold: {thresholds[idx]:.3f}<br>"
                                     f"FPR: {fpr[idx]:.3f}<br>"
                                     f"TPR: {tpr[idx]:.3f}<br>"
                                     "<extra></extra>"
                    ))
        
        # Update layout
        chart_title = title or f"ROC Curve (AUC = {roc_auc:.3f})"
        fig.update_layout(
            title=chart_title,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template=self.theme,
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="bottom",
                y=0.02,
                xanchor="right",
                x=0.98
            )
        )
        
        # Set axis ranges
        fig.update_xaxes(range=[0, 1])
        fig.update_yaxes(range=[0, 1])
        
        return fig
    
    def create_precision_recall_curve(
        self,
        y_true: List[bool],
        y_scores: List[float],
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create precision-recall curve visualization.
        
        Args:
            y_true: True binary labels
            y_scores: Target scores (probability estimates)
            title: Custom title for the chart
            
        Returns:
            Plotly figure with precision-recall curve
        """
        if len(y_true) != len(y_scores):
            raise ValueError("y_true and y_scores must have the same length")
        
        # Calculate precision-recall curve
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)
        
        # Calculate baseline (random classifier)
        baseline = sum(y_true) / len(y_true)
        
        # Create figure
        fig = go.Figure()
        
        # Add precision-recall curve
        fig.add_trace(go.Scatter(
            x=recall,
            y=precision,
            mode='lines',
            name=f'PR Curve (AUC = {pr_auc:.3f})',
            line=dict(color=self.color_scheme["primary"], width=3),
            fill='tonexty',
            fillcolor=f"rgba(99, 110, 250, 0.3)",
            hovertemplate="<b>Precision-Recall Curve</b><br>"
                         "Recall: %{x:.3f}<br>"
                         "Precision: %{y:.3f}<br>"
                         "<extra></extra>"
        ))
        
        # Add baseline line
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[baseline, baseline],
            mode='lines',
            name=f'Baseline ({baseline:.3f})',
            line=dict(dash='dash', color='gray'),
            showlegend=True
        ))
        
        # Update layout
        chart_title = title or f"Precision-Recall Curve (AUC = {pr_auc:.3f})"
        fig.update_layout(
            title=chart_title,
            xaxis_title="Recall",
            yaxis_title="Precision",
            template=self.theme,
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=0.02
            )
        )
        
        # Set axis ranges
        fig.update_xaxes(range=[0, 1])
        fig.update_yaxes(range=[0, 1])
        
        return fig
    
    def create_performance_dashboard(
        self,
        y_true: List[bool],
        y_pred: List[bool],
        y_scores: List[float],
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create a comprehensive performance dashboard.
        
        Args:
            y_true: True binary labels
            y_pred: Predicted binary labels
            y_scores: Target scores (probability estimates)
            title: Custom title for the dashboard
            
        Returns:
            Plotly figure with multiple performance metrics
        """
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[
                "Confusion Matrix",
                "ROC Curve",
                "Precision-Recall Curve",
                "Score Distribution"
            ],
            specs=[[{"type": "heatmap"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "histogram"}]]
        )
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        fig.add_trace(
            go.Heatmap(
                z=cm,
                x=["No Iceberg", "Iceberg"],
                y=["No Iceberg", "Iceberg"],
                colorscale="Blues",
                showscale=False,
                name="Confusion Matrix"
            ),
            row=1, col=1
        )
        
        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        fig.add_trace(
            go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'ROC (AUC={roc_auc:.3f})',
                line=dict(color=self.color_scheme["primary"])
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name='Random',
                line=dict(dash='dash', color='gray'),
                showlegend=False
            ),
            row=1, col=2
        )
        
        # 3. Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)
        baseline = sum(y_true) / len(y_true)
        
        fig.add_trace(
            go.Scatter(
                x=recall, y=precision,
                mode='lines',
                name=f'PR (AUC={pr_auc:.3f})',
                line=dict(color=self.color_scheme["success"])
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=[0, 1], y=[baseline, baseline],
                mode='lines',
                name='Baseline',
                line=dict(dash='dash', color='gray'),
                showlegend=False
            ),
            row=2, col=1
        )
        
        # 4. Score Distribution
        positive_scores = [s for i, s in enumerate(y_scores) if y_true[i]]
        negative_scores = [s for i, s in enumerate(y_scores) if not y_true[i]]
        
        fig.add_trace(
            go.Histogram(
                x=negative_scores,
                name="No Iceberg",
                opacity=0.7,
                nbinsx=30,
                marker_color=self.color_scheme["secondary"]
            ),
            row=2, col=2
        )
        
        fig.add_trace(
            go.Histogram(
                x=positive_scores,
                name="Iceberg",
                opacity=0.7,
                nbinsx=30,
                marker_color=self.color_scheme["success"]
            ),
            row=2, col=2
        )
        
        # Update layout
        chart_title = title or "Model Performance Dashboard"
        fig.update_layout(
            title=chart_title,
            template=self.theme,
            height=800,
            showlegend=True
        )
        
        # Update axes
        fig.update_xaxes(title_text="Predicted", row=1, col=1)
        fig.update_yaxes(title_text="Actual", row=1, col=1)
        fig.update_xaxes(title_text="False Positive Rate", row=1, col=2)
        fig.update_yaxes(title_text="True Positive Rate", row=1, col=2)
        fig.update_xaxes(title_text="Recall", row=2, col=1)
        fig.update_yaxes(title_text="Precision", row=2, col=1)
        fig.update_xaxes(title_text="Prediction Score", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=2)
        
        return fig
    
    def create_temporal_performance(
        self,
        detections: List[IcebergDetection],
        ground_truth: List[IcebergDetection],
        time_window: str = "1H",
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create temporal performance analysis.
        
        Args:
            detections: List of model detections
            ground_truth: List of ground truth detections
            time_window: Time window for aggregation
            title: Custom title for the chart
            
        Returns:
            Plotly figure with temporal performance metrics
        """
        # Convert to DataFrames for easier manipulation
        det_df = pd.DataFrame([{
            'timestamp': d.timestamp,
            'price': float(d.price),
            'confidence': d.confidence.value,
            'method': d.detection_method.value,
            'is_detection': True
        } for d in detections])
        
        gt_df = pd.DataFrame([{
            'timestamp': d.timestamp,
            'price': float(d.price),
            'confidence': d.confidence.value,
            'method': d.detection_method.value,
            'is_ground_truth': True
        } for d in ground_truth])
        
        if det_df.empty and gt_df.empty:
            # Create empty figure
            fig = go.Figure()
            fig.update_layout(
                title="No detection data available",
                template=self.theme
            )
            return fig
        
        # Set time index
        if not det_df.empty:
            det_df.set_index('timestamp', inplace=True)
        if not gt_df.empty:
            gt_df.set_index('timestamp', inplace=True)
        
        # Resample by time window
        det_counts = det_df.resample(time_window).size() if not det_df.empty else pd.Series()
        gt_counts = gt_df.resample(time_window).size() if not gt_df.empty else pd.Series()
        
        # Align time series
        all_timestamps = set()
        if not det_counts.empty:
            all_timestamps.update(det_counts.index)
        if not gt_counts.empty:
            all_timestamps.update(gt_counts.index)
        
        all_timestamps = sorted(all_timestamps)
        
        # Create aligned series
        det_aligned = pd.Series(0, index=all_timestamps)
        gt_aligned = pd.Series(0, index=all_timestamps)
        
        for ts in all_timestamps:
            if not det_counts.empty and ts in det_counts.index:
                det_aligned[ts] = det_counts[ts]
            if not gt_counts.empty and ts in gt_counts.index:
                gt_aligned[ts] = gt_counts[ts]
        
        # Calculate precision and recall over time
        precision_over_time = []
        recall_over_time = []
        
        for i, ts in enumerate(all_timestamps):
            tp = min(det_aligned[ts], gt_aligned[ts])  # Simplified matching
            fp = max(0, det_aligned[ts] - tp)
            fn = max(0, gt_aligned[ts] - tp)
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            precision_over_time.append(precision)
            recall_over_time.append(recall)
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            subplot_titles=[
                "Detection Counts Over Time",
                "Precision Over Time",
                "Recall Over Time"
            ],
            vertical_spacing=0.05
        )
        
        # Detection counts
        fig.add_trace(
            go.Scatter(
                x=all_timestamps,
                y=det_aligned.values,
                mode='lines+markers',
                name='Model Detections',
                line=dict(color=self.color_scheme["primary"])
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=all_timestamps,
                y=gt_aligned.values,
                mode='lines+markers',
                name='Ground Truth',
                line=dict(color=self.color_scheme["success"])
            ),
            row=1, col=1
        )
        
        # Precision
        fig.add_trace(
            go.Scatter(
                x=all_timestamps,
                y=precision_over_time,
                mode='lines+markers',
                name='Precision',
                line=dict(color=self.color_scheme["warning"]),
                showlegend=False
            ),
            row=2, col=1
        )
        
        # Recall
        fig.add_trace(
            go.Scatter(
                x=all_timestamps,
                y=recall_over_time,
                mode='lines+markers',
                name='Recall',
                line=dict(color=self.color_scheme["info"]),
                showlegend=False
            ),
            row=3, col=1
        )
        
        # Update layout
        chart_title = title or f"Temporal Performance Analysis ({time_window} windows)"
        fig.update_layout(
            title=chart_title,
            template=self.theme,
            height=800,
            showlegend=True
        )
        
        # Update axes
        fig.update_yaxes(title_text="Detection Count", row=1, col=1)
        fig.update_yaxes(title_text="Precision", row=2, col=1, range=[0, 1])
        fig.update_yaxes(title_text="Recall", row=3, col=1, range=[0, 1])
        fig.update_xaxes(title_text="Time", row=3, col=1)
        
        return fig
    
    def create_method_comparison(
        self,
        detection_results: Dict[str, Dict[str, float]],
        title: Optional[str] = None,
    ) -> go.Figure:
        """Create comparison of different detection methods.
        
        Args:
            detection_results: Dictionary mapping method names to their metrics
                              Format: {"method_name": {"precision": 0.8, "recall": 0.7, "f1": 0.75}}
            title: Custom title for the chart
            
        Returns:
            Plotly figure with method comparison radar chart
        """
        if not detection_results:
            raise ValueError("No detection results provided")
        
        # Extract metrics
        methods = list(detection_results.keys())
        metrics = list(next(iter(detection_results.values())).keys())
        
        # Create radar chart
        fig = go.Figure()
        
        colors = [
            self.color_scheme["primary"],
            self.color_scheme["success"],
            self.color_scheme["warning"],
            self.color_scheme["info"],
            self.color_scheme["error"]
        ]
        
        for i, method in enumerate(methods):
            values = [detection_results[method][metric] for metric in metrics]
            values += [values[0]]  # Close the polygon
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics + [metrics[0]],
                fill='toself',
                name=method.replace('_', ' ').title(),
                line_color=colors[i % len(colors)],
                opacity=0.6
            ))
        
        # Update layout
        chart_title = title or "Detection Method Comparison"
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title=chart_title,
            template=self.theme,
        )
        
        return fig