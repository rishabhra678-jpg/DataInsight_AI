"""Data Cleaning Agent implementation for DataInsightAI.

Executes deduplication, handles null imputations, detects incorrect datatypes,
auto-converts date fields, scans for numeric outliers, and outputs summaries.
"""

import logging
import pandas as pd
from typing import Dict, Any, Tuple, List
from agents.base_agent import BaseAgent

class DataCleaningAgent(BaseAgent):
    """Specialized AI Agent that sanitizes datasets and reports anomalies."""

    def __init__(self) -> None:
        """Initialize the Data Cleaning Agent and standard loggers."""
        super().__init__()

    def run(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Scans, cleans, and structures variables on the DataFrame.

        Features:
        - Removes duplicate rows
        - Converts date columns automatically
        - Converts numeric ID columns to strings
        - Imputes missing numerical values with the mean
        - Imputes missing categorical values with the mode
        - Detects outliers using the Interquartile Range (IQR) method
        - Compiles a detailed step-by-step cleaning report log

        Args:
            df: Input raw pandas DataFrame.

        Returns:
            Tuple[pd.DataFrame, Dict[str, Any]]:
                1. Cleaned pandas DataFrame.
                2. Metadata dictionary (raw stats, cleaned stats, report logs, and method).
        """
        self.logger.info("Starting automated dataset cleaning routine...")
        
        cleaned_df = df.copy()
        report: List[str] = []
        raw_rows, raw_cols = df.shape
        
        # 1. Remove duplicate rows
        duplicates = int(cleaned_df.duplicated().sum())
        if duplicates > 0:
            cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
            report.append(f"Deduplication: Identified and dropped {duplicates} duplicate rows.")
        else:
            report.append("Deduplication: Checked for duplicates. None were detected.")

        # 2. Convert date columns automatically
        for col in cleaned_df.columns:
            dtype = str(cleaned_df[col].dtype)
            col_lower = col.lower()
            
            # Key indicator check: name implies dates/time
            if any(k in col_lower for k in ["date", "time", "timestamp"]):
                if dtype == "object":
                    try:
                        coerced = pd.to_datetime(cleaned_df[col], errors='coerce')
                        if coerced.notnull().sum() > 0:
                            cleaned_df[col] = coerced
                            report.append(f"Type Alignment: Automatically converted string column '{col}' to datetime64 format.")
                            continue
                    except Exception as e:
                        self.logger.debug(f"Failed to auto-parse datetime column '{col}': {e}")
                        
            # Heuristic check: values parse successfully
            if dtype == "object" and cleaned_df[col].notnull().sum() > 0:
                try:
                    samples = cleaned_df[col].dropna().head(10)
                    coerced_samples = pd.to_datetime(samples, errors='coerce')
                    # If more than 80% of samples parse as datetime, try full column
                    if len(samples) > 0 and (coerced_samples.notnull().sum() / len(samples) > 0.8):
                        cleaned_df[col] = pd.to_datetime(cleaned_df[col], errors='coerce')
                        report.append(f"Type Alignment: Coerced string column '{col}' to datetime based on value parser heuristic.")
                except Exception:
                    pass

        # 3. Correct identifier data types (ID, Zip, Code, Phone floats/ints to string)
        for col in cleaned_df.columns:
            dtype = str(cleaned_df[col].dtype)
            col_lower = col.lower()
            if any(k in col_lower for k in ["id", "zip", "code", "phone"]):
                if "float" in dtype or "int" in dtype:
                    cleaned_df[col] = cleaned_df[col].astype(str)
                    # Strip fractional '.0' if parsed from float
                    cleaned_df[col] = cleaned_df[col].apply(lambda x: x.split(".")[0] if x.endswith(".0") else x)
                    report.append(f"Type Alignment: Converted numerical column '{col}' to categorical string format.")

        # 4. Impute missing values intelligently
        for col in cleaned_df.columns:
            null_count = int(cleaned_df[col].isnull().sum())
            if null_count > 0:
                dtype = str(cleaned_df[col].dtype)
                
                # Numeric Imputation
                if "int" in dtype or "float" in dtype:
                    mean_val = cleaned_df[col].mean()
                    if pd.isna(mean_val):
                        mean_val = 0.0
                    cleaned_df[col] = cleaned_df[col].fillna(mean_val)
                    report.append(f"Missing Imputation: Imputed {null_count} cells in numeric column '{col}' with mean value ({mean_val:.2f}).")
                
                # Date Imputation
                elif "datetime" in dtype:
                    mode_val = cleaned_df[col].mode()
                    if not mode_val.empty:
                        fill_val = mode_val[0]
                        cleaned_df[col] = cleaned_df[col].fillna(fill_val)
                        report.append(f"Missing Imputation: Imputed {null_count} cells in temporal column '{col}' with mode date ({fill_val}).")
                    else:
                        cleaned_df[col] = cleaned_df[col].ffill().bfill()
                        report.append(f"Missing Imputation: Filled {null_count} temporal cells in column '{col}' using forward/backward ffill.")
                
                # Categorical/Object Imputation
                else:
                    mode_val = cleaned_df[col].mode()
                    if not mode_val.empty:
                        fill_val = mode_val[0]
                    else:
                        fill_val = "Missing"
                    cleaned_df[col] = cleaned_df[col].fillna(fill_val)
                    report.append(f"Missing Imputation: Imputed {null_count} cells in categorical column '{col}' with mode value ('{fill_val}').")

        # 5. Outlier detection using IQR method
        outlier_reports: Dict[str, int] = {}
        for col in cleaned_df.columns:
            dtype = str(cleaned_df[col].dtype)
            if "int" in dtype or "float" in dtype:
                # Only check columns with sufficient variation
                if cleaned_df[col].nunique() > 2:
                    q1 = cleaned_df[col].quantile(0.25)
                    q3 = cleaned_df[col].quantile(0.75)
                    iqr = q3 - q1
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    
                    outliers = int(((cleaned_df[col] < lower_bound) | (cleaned_df[col] > upper_bound)).sum())
                    if outliers > 0:
                        outlier_reports[col] = outliers
                        report.append(f"Outlier Detection: Found {outliers} outliers in numeric column '{col}' using IQR method (Q1={q1:.2f}, Q3={q3:.2f}).")

        # 6. Gather cleaning statistics metadata
        clean_rows, clean_cols = cleaned_df.shape
        metadata = {
            "raw_rows": raw_rows,
            "raw_columns": raw_cols,
            "cleaned_rows": clean_rows,
            "cleaned_columns": clean_cols,
            "duplicates_removed": duplicates,
            "outliers_found": outlier_reports,
            "cleaning_report": report,
            "cleaning_method": "Deterministic Rules-based Agent"
        }
        
        self.logger.info("Dataset cleaning completed successfully.")
        return cleaned_df, metadata
