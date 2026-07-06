"""Visualization rendering component for the DataInsightAI Streamlit dashboard."""

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger("DataInsightAI.ChartsComponent")

def render_charts(
    df: pd.DataFrame, 
    chart_recommendations: Any,
    reports_dir: str = "reports"
) -> List[str]:
    """Generates, displays, and caches Plotly charts as static images.

    Args:
        df: Cleaned pandas DataFrame.
        chart_recommendations: VisualizationRecommendations object.
        reports_dir: Target directory to save temp PNG charts.

    Returns:
        List of absolute file paths to the generated static PNG charts.
    """
    st.markdown("## 🎨 Visualizations")
    
    if not chart_recommendations or not chart_recommendations.charts:
        st.info("No visualizations recommended for this dataset.")
        return []

    chart_image_paths = []
    
    # Custom color palette (sleek corporate blues and grays)
    custom_colors = ["#1E3A8A", "#3B82F6", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]
    
    for idx, chart in enumerate(chart_recommendations.charts):
        st.markdown(
            f"""
            <div style="margin-top: 15px; border-bottom: 2px solid #F3F4F6; padding-bottom: 10px;">
                <h4 style="color: #1E3A8A; margin-bottom: 5px;">{chart.title}</h4>
                <p style="color: #4B5563; font-size: 0.9rem; margin-top: 0;">{chart.description}</p>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
        # Verify columns exist
        x = chart.x_col.strip()
        y = chart.y_col.strip()
        color = chart.color_col.strip() if chart.color_col else None
        
        if x not in df.columns or y not in df.columns:
            st.error(f"Cannot generate chart: Columns '{x}' or '{y}' not found in the dataset.")
            continue
            
        fig = None
        
        try:
            # Construct Plotly Figures
            if chart.chart_type == "bar":
                # Average or Sum grouping if categorical X
                if df[x].nunique() < 30 and pd.api.types.is_numeric_dtype(df[y]):
                    # Group data to keep chart clean
                    group_cols = [x]
                    if color and color in df.columns:
                        group_cols.append(color)
                    grouped_df = df.groupby(group_cols)[y].mean().reset_index()
                    fig = px.bar(
                        grouped_df,
                        x=x,
                        y=y,
                        color=color,
                        color_discrete_sequence=custom_colors,
                        title=f"Average {y} by {x}"
                    )
                else:
                    fig = px.bar(
                        df.head(100),  # Limit to 100 rows to prevent dashboard lag
                        x=x,
                        y=y,
                        color=color,
                        color_discrete_sequence=custom_colors,
                        title=chart.title
                    )
            elif chart.chart_type == "line":
                # Sort values by X axis for line graph
                sorted_df = df.sort_values(by=x)
                fig = px.line(
                    sorted_df,
                    x=x,
                    y=y,
                    color=color,
                    color_discrete_sequence=custom_colors,
                    title=chart.title
                )
            elif chart.chart_type == "scatter":
                fig = px.scatter(
                    df,
                    x=x,
                    y=y,
                    color=color,
                    color_discrete_sequence=custom_colors,
                    title=chart.title,
                    opacity=0.75
                )
            elif chart.chart_type == "box":
                fig = px.box(
                    df,
                    x=x,
                    y=y,
                    color=color,
                    color_discrete_sequence=custom_colors,
                    title=chart.title
                )
            else:
                st.warning(f"Unsupported chart type: {chart.chart_type}")
                continue
                
            if fig:
                # Enhance visuals (premium styling)
                fig.update_layout(
                    template="plotly_white",
                    font_family="Outfit, sans-serif",
                    title_font_color="#1E3A8A",
                    title_font_size=16,
                    margin=dict(l=40, r=40, t=50, b=40),
                    hovermode="closest",
                )
                fig.update_traces(marker=dict(line=dict(width=0.5, color="rgba(255,255,255,0.5)")))
                
                # Show interactive plot in Streamlit
                st.plotly_chart(fig, use_container_width=True)
                
                # Save static PNG for report embedding
                os.makedirs(reports_dir, exist_ok=True)
                img_filename = f"temp_chart_{idx}.png"
                img_path = os.path.join(reports_dir, img_filename)
                
                try:
                    # Write image using kaleido
                    fig.write_image(img_path, width=700, height=400, scale=2.0)
                    chart_image_paths.append(os.path.abspath(img_path))
                    logger.info(f"Saved static chart image to {img_path}")
                except Exception as img_ex:
                    # Logging kaleido issues and not crashing
                    logger.warning(
                        f"Plotly could not save static image via kaleido: {img_ex}. "
                        "Static PDF reports will not include charts, but dashboard charts remain fully operational."
                    )
                    
        except Exception as e:
            logger.error(f"Error rendering chart {chart.title}: {e}")
            st.error(f"Failed to render chart '{chart.title}': {str(e)}")
            
    return chart_image_paths
