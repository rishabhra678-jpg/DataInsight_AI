"""Analysis Agent implementation for DataInsightAI.

Computes descriptive statistics, KPI metrics, correlation pairs,
category summaries, time-series trends, outliers, and Z-score anomalies.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from agents.base_agent import BaseAgent

class AnalysisAgent(BaseAgent):
    """Specialized AI Agent that calculates descriptive and predictive aggregates."""

    def __init__(self) -> None:
        """Initialize the Analysis Agent."""
        super().__init__()

    def run(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Calculates statistics, correlations, KPIs, categories, trends, and anomalies.

        Args:
            df: Cleaned pandas DataFrame.
            metadata: Dataset metadata information.

        Returns:
            Dict[str, Any]: Dictionary containing descriptive stats, KPIs, correlations,
                             category summaries, time-series trends, outliers, and anomalies.
        """
        self.logger.info("Starting automated statistical analysis pipeline...")
        
        # 1. Identify columns by data type
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        datetime_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
        categorical_cols = [
            c for c in df.columns 
            if not pd.api.types.is_numeric_dtype(df[c]) 
            and not pd.api.types.is_datetime64_any_dtype(df[c])
        ]
        
        # 2. Descriptive Statistics
        descriptive_stats: Dict[str, Dict[str, Any]] = {}
        
        # Numeric Stats
        for col in numeric_cols:
            series = df[col].dropna()
            if not series.empty:
                descriptive_stats[col] = {
                    "type": "numeric",
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "std": float(series.std()) if len(series) > 1 else 0.0,
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "sum": float(series.sum()),
                    "count": int(series.count())
                }
                
        # Categorical Stats
        for col in categorical_cols:
            series = df[col].dropna()
            if not series.empty:
                val_counts = series.value_counts()
                top_val = val_counts.index[0] if not val_counts.empty else None
                top_freq = int(val_counts.iloc[0]) if not val_counts.empty else 0
                descriptive_stats[col] = {
                    "type": "categorical",
                    "count": int(series.count()),
                    "unique_values": int(series.nunique()),
                    "top_value": top_val,
                    "top_frequency": top_freq
                }

        # 3. Correlation Matrix (High pairs)
        correlations: List[Dict[str, Any]] = []
        if len(numeric_cols) > 1:
            try:
                corr_matrix = df[numeric_cols].corr()
                for i in range(len(numeric_cols)):
                    for j in range(i + 1, len(numeric_cols)):
                        col1 = numeric_cols[i]
                        col2 = numeric_cols[j]
                        val = corr_matrix.loc[col1, col2]
                        if not pd.isna(val) and abs(val) >= 0.4:
                            correlations.append({
                                "column_1": col1,
                                "column_2": col2,
                                "correlation_coefficient": float(val)
                            })
            except Exception as e:
                self.logger.warning(f"Failed to calculate correlation matrix: {e}")

        # 4. KPI Aggregations Selection
        kpis: List[Dict[str, Any]] = []
        kpi_keywords = ["sale", "revenue", "profit", "amount", "cost", "quantity", "rating", "score", "total"]
        target_kpi_cols = [c for c in numeric_cols if any(k in c.lower() for k in kpi_keywords)]
        if not target_kpi_cols:
            target_kpi_cols = numeric_cols[:2]  # Fallback to first two numeric columns
            
        for col in target_kpi_cols:
            stats = descriptive_stats.get(col, {})
            if stats:
                kpis.append({
                    "column": col,
                    "kpi_name": f"Total {col}",
                    "metric_type": "sum",
                    "value": stats["sum"],
                    "description": f"Consolidated aggregate sum calculated for the '{col}' variable."
                })
                kpis.append({
                    "column": col,
                    "kpi_name": f"Average {col}",
                    "metric_type": "mean",
                    "value": stats["mean"],
                    "description": f"Arithmetic average value calculated for the '{col}' variable."
                })

        # 5. Category-wise summaries
        category_summaries: Dict[str, Dict[str, Any]] = {}
        # Select best categorical column to group by (2 to 30 unique values)
        groupable_cats = [
            c for c in categorical_cols 
            if 1 < df[c].nunique() <= 30
        ]
        # Prefer names indicating category/segment/region/department
        keyword_cats = [
            c for c in groupable_cats 
            if any(k in c.lower() for k in ["category", "region", "type", "dept", "department", "segment", "class"])
        ]
        target_cat = keyword_cats[0] if keyword_cats else (groupable_cats[0] if groupable_cats else None)
        
        if target_cat and numeric_cols:
            # Group by and aggregate means for top 3 numeric cols
            target_nums = numeric_cols[:3]
            try:
                grouped = df.groupby(target_cat)[target_nums].mean()
                # Cast keys/values to standard python float types
                grouped_dict = {}
                for category, row in grouped.iterrows():
                    grouped_dict[str(category)] = {col: float(val) for col, val in row.items()}
                category_summaries[target_cat] = grouped_dict
            except Exception as e:
                self.logger.warning(f"Failed to group category summaries for '{target_cat}': {e}")

        # 6. Time-series trends
        time_series_trends: Dict[str, List[Dict[str, Any]]] = {}
        if datetime_cols and numeric_cols:
            target_date = datetime_cols[0]
            target_nums = numeric_cols[:2]
            try:
                # Group by Month or Date depending on variation
                period_str = df[target_date].dt.to_period("M").astype(str)
                grouped_time = df.groupby(period_str)[target_nums].mean().reset_index()
                
                records = []
                for _, row in grouped_time.iterrows():
                    record = {"date_period": str(row[target_date])}
                    for col in target_nums:
                        record[col] = float(row[col]) if not pd.isna(row[col]) else 0.0
                    records.append(record)
                time_series_trends[target_date] = records
            except Exception as e:
                self.logger.warning(f"Failed to extract time-series aggregates: {e}")

        # 7. Outliers detection (IQR)
        outliers: Dict[str, List[int]] = {}
        for col in numeric_cols:
            if df[col].nunique() > 2:
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                
                outlier_indices = df[(df[col] < lower) | (df[col] > upper)].index.tolist()
                if outlier_indices:
                    outliers[col] = [int(idx) for idx in outlier_indices]

        # 8. Anomaly detection (Z-score > 3)
        anomalies: Dict[str, List[Dict[str, Any]]] = {}
        for col in numeric_cols:
            stats = descriptive_stats.get(col, {})
            mean = stats.get("mean")
            std = stats.get("std", 0.0)
            
            if mean is not None and std > 0.0:
                # Calculate z-score
                z_scores = (df[col] - mean) / std
                anomaly_rows = df[abs(z_scores) > 3.0]
                
                col_anomalies = []
                for idx, row in anomaly_rows.iterrows():
                    val = row[col]
                    col_anomalies.append({
                        "row_index": int(idx),
                        "value": float(val),
                        "z_score": float(z_scores.loc[idx]),
                        "deviation_sigma": float(abs(z_scores.loc[idx]))
                    })
                if col_anomalies:
                    anomalies[col] = col_anomalies

        # 9. Formulate Consolidated State Dictionary
        analysis_results = {
            "descriptive_statistics": descriptive_stats,
            "kpis": kpis,
            "correlation_pairs": correlations,
            "category_summaries": category_summaries,
            "time_series_trends": time_series_trends,
            "outliers_found": outliers,
            "anomalies_detected": anomalies,
            "status": "Statistical aggregates compiled successfully"
        }
        
        self.logger.info("Automated statistical analysis completed successfully.")
        return analysis_results
