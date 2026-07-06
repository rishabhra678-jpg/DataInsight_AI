"""Visualization Agent implementation for DataInsightAI.

Scans dataset column structures (numerical, temporal, categorical) to recommend
Plotly configuration proposals (Bar, Line, Scatter, Histogram, Box, Pie, and Heatmaps).
"""

import logging
import pandas as pd
from typing import Dict, Any, List
from agents.base_agent import BaseAgent

class VisualizationAgent(BaseAgent):
    """Specialized AI Agent that proposes visual graph settings based on variables."""

    def __init__(self) -> None:
        """Initialize the Visualization Agent."""
        super().__init__()

    def run(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Scans column metadata to recommend Plotly chart configurations.

        Args:
            df: Input pandas DataFrame.
            metadata: Dataset metadata information.

        Returns:
            List[Dict[str, Any]]: List of proposed charts containing config parameters.
        """
        self.logger.info("Executing visualization layout scanner...")
        
        proposals: List[Dict[str, Any]] = []
        
        # 1. Identify columns by data type
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        categorical_cols = [
            c for c in df.columns 
            if not pd.api.types.is_numeric_dtype(df[c]) 
            and not pd.api.types.is_datetime64_any_dtype(df[c])
        ]
        
        # 2. Heuristic 1: Correlation Matrix (Heatmap)
        if len(numeric_cols) >= 2:
            proposals.append({
                "chart_type": "correlation_matrix",
                "title": "Numerical Variables Correlation Heatmap",
                "description": "Recommended to display linear correlation coefficients and check for collinearity relationships.",
                "columns": numeric_cols
            })

        # 3. Heuristic 2: Line Chart (Time Series)
        if len(datetime_cols) >= 1 and len(numeric_cols) >= 1:
            date_col = datetime_cols[0]
            num_col = numeric_cols[0]
            proposals.append({
                "chart_type": "line",
                "title": f"Trends of '{num_col}' Over Time ('{date_col}')",
                "description": f"Recommended because temporal column '{date_col}' exists, charting running aggregate profiles.",
                "x_col": date_col,
                "y_col": num_col
            })
            
        # 4. Heuristic 3: Bar Chart
        # Look for a low-cardinality categorical column (between 2 and 15 unique values)
        bar_cats = [c for c in categorical_cols if 1 < df[c].nunique() <= 15]
        if bar_cats and len(numeric_cols) >= 1:
            # Prefer names indicating category, region, type, etc.
            keyword_cats = [
                c for c in bar_cats 
                if any(k in c.lower() for k in ["category", "region", "type", "dept", "department", "segment"])
            ]
            target_cat = keyword_cats[0] if keyword_cats else bar_cats[0]
            num_col = numeric_cols[0]
            proposals.append({
                "chart_type": "bar",
                "title": f"Average '{num_col}' by '{target_cat}' Groupings",
                "description": "Recommended to compare numeric averages across categorical groups.",
                "x_col": target_cat,
                "y_col": num_col
            })

        # 5. Heuristic 4: Pie Chart
        # Look for a very low-cardinality categorical column (between 2 and 8 unique values)
        pie_cats = [c for c in categorical_cols if 1 < df[c].nunique() <= 8]
        if pie_cats:
            target_cat = pie_cats[0]
            proposals.append({
                "chart_type": "pie",
                "title": f"Share Split by '{target_cat}'",
                "description": "Recommended to show relative size and ratios of low-cardinality categories.",
                "names_col": target_cat,
                "values_col": numeric_cols[0] if len(numeric_cols) >= 1 else None
            })

        # 6. Heuristic 5: Scatter Plot
        if len(numeric_cols) >= 2:
            num_col1 = numeric_cols[0]
            num_col2 = numeric_cols[1]
            proposals.append({
                "chart_type": "scatter",
                "title": f"Scatter Relationship: '{num_col1}' vs '{num_col2}'",
                "description": "Recommended to explore clustering, correlation spreads, or outliers between numerical variables.",
                "x_col": num_col1,
                "y_col": num_col2,
                "color_col": categorical_cols[0] if len(categorical_cols) >= 1 else None
            })

        # 7. Heuristic 6: Histogram
        if len(numeric_cols) >= 1:
            num_col = numeric_cols[0]
            proposals.append({
                "chart_type": "histogram",
                "title": f"Probability Density Distribution of '{num_col}'",
                "description": "Recommended to view the distribution skewness and counts of value buckets.",
                "x_col": num_col
            })

        # 8. Heuristic 7: Box Plot
        if len(numeric_cols) >= 1:
            num_col = numeric_cols[0]
            proposals.append({
                "chart_type": "box",
                "title": f"Statistical Spread and Outliers of '{num_col}'",
                "description": "Recommended to visualize the quartile spread, median, and detect outlier values.",
                "y_col": num_col,
                "x_col": categorical_cols[0] if len(categorical_cols) >= 1 else None
            })

        self.logger.info(f"Layout scanner completed. Generated {len(proposals)} chart suggestions.")
        return proposals
