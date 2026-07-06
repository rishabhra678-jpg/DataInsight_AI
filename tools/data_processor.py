"""Data loading, processing, and cleaning engine for DataInsightAI."""

import logging
from typing import Any, Dict, List, Tuple, Union, Optional
import io
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

logger = logging.getLogger("DataInsightAI.DataProcessor")

class CleaningAction(BaseModel):
    """Specification of a single data cleaning operation."""
    action_type: str = Field(
        ..., 
        description="Type of action: 'remove_duplicates', 'fill_missing', 'drop_missing', 'coerce_type', 'rename_columns'"
    )
    columns: List[str] = Field(
        ..., 
        description="List of target columns to apply the cleaning action on."
    )
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional action configuration parameters. "
                    "For 'fill_missing': {'strategy': 'mean'|'median'|'mode'|'constant', 'fill_value': optional_constant_val} "
                    "For 'coerce_type': {'target_type': 'int'|'float'|'datetime'|'str'|'category'} "
                    "For 'remove_duplicates': {'keep': 'first'|'last'|False} "
                    "For 'rename_columns': {'mapping': {'old_name': 'new_name'}}"
    )

class CleaningPipeline(BaseModel):
    """Pipeline containing multiple cleaning actions to be executed sequentially."""
    actions: List[CleaningAction] = Field(default_factory=list)



def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, str]:
    """Validates the uploaded dataframe.

    Checks if it is empty, has no columns, or contains other fundamental reading flaws.

    Returns:
        Tuple[bool, str]: (is_valid, error_message_or_success_text)
    """
    if df is None:
        return False, "Dataset is null or uninitialized."
    
    if df.empty:
        return False, "The uploaded file is empty (contains 0 rows)."
        
    if len(df.columns) == 0:
        return False, "The dataset has 0 columns. Please check the file formatting."
        
    # Check if headers are purely placeholder/unnamed (e.g. Unnamed: 0)
    unnamed_cols = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if len(unnamed_cols) == len(df.columns):
        return False, "The dataset contains no valid column names (all columns are unnamed placeholders)."
        
    return True, "Dataset is valid."


def read_data(
    file_source: Union[str, io.BytesIO], 
    file_name: str
) -> pd.DataFrame:
    """Reads a CSV or Excel dataset into a pandas DataFrame.

    Args:
        file_source: File path (str) or binary buffer.
        file_name: Name of the file, used to determine format.

    Returns:
        A pandas DataFrame.
    
    Raises:
        ValueError: If file type is unsupported or reading fails.
    """
    logger.info(f"Loading data from file: {file_name}")
    try:
        if file_name.endswith(".csv"):
            # Try UTF-8 first, fallback to latin-1
            try:
                if isinstance(file_source, str):
                    return pd.read_csv(file_source)
                else:
                    file_source.seek(0)
                    return pd.read_csv(file_source)
            except UnicodeDecodeError:
                if isinstance(file_source, str):
                    return pd.read_csv(file_source, encoding="latin-1")
                else:
                    file_source.seek(0)
                    return pd.read_csv(file_source, encoding="latin-1")
        elif file_name.endswith((".xls", ".xlsx")):
            if isinstance(file_source, str):
                return pd.read_excel(file_source)
            else:
                file_source.seek(0)
                return pd.read_excel(file_source)
        else:
            raise ValueError("Unsupported file format. Please upload a CSV or Excel (.xlsx/.xls) file.")
    except Exception as e:
        logger.error(f"Error reading file {file_name}: {e}")
        raise ValueError(f"Failed to read dataset: {str(e)}")


def get_basic_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes foundational statistics and metadata about the DataFrame.

    Args:
        df: Input pandas DataFrame.

    Returns:
        Dictionary of stats containing shape, types, missing counts, and duplicate counts.
    """
    total_rows, total_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    
    # Analyze column details
    columns_info = {}
    for col in df.columns:
        null_count = int(df[col].isnull().sum())
        null_percentage = float((null_count / total_rows) * 100) if total_rows > 0 else 0.0
        dtype = str(df[col].dtype)
        unique_count = int(df[col].nunique(dropna=True))
        
        # Sample values
        sample_vals = df[col].dropna().head(3).tolist()
        sample_vals = [str(x) for x in sample_vals]
        
        columns_info[col] = {
            "type": dtype,
            "missing_count": null_count,
            "missing_percentage": round(null_percentage, 2),
            "unique_count": unique_count,
            "sample_values": sample_vals
        }
        
    # Get memory usage in human-readable form
    mem_bytes = df.memory_usage(deep=True).sum()
    if mem_bytes < 1024 * 1024:
        memory_usage = f"{mem_bytes / 1024:.2f} KB"
    else:
        memory_usage = f"{mem_bytes / (1024 * 1024):.2f} MB"

    return {
        "rows": total_rows,
        "columns": total_cols,
        "duplicate_rows": duplicate_rows,
        "memory_usage": memory_usage,
        "columns_info": columns_info
    }


def apply_cleaning_pipeline(
    df: pd.DataFrame, 
    pipeline: CleaningPipeline
) -> Tuple[pd.DataFrame, List[str]]:
    """Applies a sequence of cleaning actions to the DataFrame.

    Args:
        df: Input pandas DataFrame (will be copied to prevent side-effects).
        pipeline: CleaningPipeline containing clean actions to run.

    Returns:
        Tuple containing:
            1. The cleaned pandas DataFrame.
            2. A list of strings logging the actions executed.
    """
    cleaned_df = df.copy()
    logs = []
    
    for action in pipeline.actions:
        action_type = action.action_type
        cols = [c for c in action.columns if c in cleaned_df.columns]
        
        if not cols and action_type != "remove_duplicates":
            # If no columns exist in df for this operation, skip with note
            logs.append(f"Skipped {action_type}: columns {action.columns} not found in dataset.")
            continue

        try:
            if action_type == "remove_duplicates":
                initial_rows = len(cleaned_df)
                keep_param = action.parameters.get("keep", "first")
                
                # If specific columns provided, drop duplicates based on them, else global
                if cols:
                    cleaned_df.drop_duplicates(subset=cols, keep=keep_param, inplace=True)
                else:
                    cleaned_df.drop_duplicates(keep=keep_param, inplace=True)
                
                removed = initial_rows - len(cleaned_df)
                logs.append(f"Removed {removed} duplicate rows (keep='{keep_param}').")

            elif action_type == "fill_missing":
                strategy = action.parameters.get("strategy", "constant")
                fill_value = action.parameters.get("fill_value")

                for col in cols:
                    nulls_before = cleaned_df[col].isnull().sum()
                    if nulls_before == 0:
                        continue
                        
                    if strategy == "mean":
                        if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                            mean_val = cleaned_df[col].mean()
                            cleaned_df[col].fillna(mean_val, inplace=True)
                            logs.append(f"Filled {nulls_before} missing values in '{col}' with mean value ({mean_val:.2f}).")
                        else:
                            logs.append(f"Failed to apply mean fill on non-numeric column '{col}'.")
                            
                    elif strategy == "median":
                        if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                            median_val = cleaned_df[col].median()
                            cleaned_df[col].fillna(median_val, inplace=True)
                            logs.append(f"Filled {nulls_before} missing values in '{col}' with median value ({median_val:.2f}).")
                        else:
                            logs.append(f"Failed to apply median fill on non-numeric column '{col}'.")
                            
                    elif strategy == "mode":
                        mode_series = cleaned_df[col].mode()
                        if not mode_series.empty:
                            mode_val = mode_series[0]
                            cleaned_df[col].fillna(mode_val, inplace=True)
                            logs.append(f"Filled {nulls_before} missing values in '{col}' with mode value ('{mode_val}').")
                        else:
                            logs.append(f"No mode found for column '{col}'. Missing values unchanged.")
                            
                    elif strategy == "constant":
                        cleaned_df[col].fillna(fill_value if fill_value is not None else "Missing", inplace=True)
                        logs.append(f"Filled {nulls_before} missing values in '{col}' with constant value '{fill_value}'.")
                    else:
                        logs.append(f"Unknown missing fill strategy: '{strategy}' on column '{col}'.")

            elif action_type == "drop_missing":
                initial_rows = len(cleaned_df)
                cleaned_df.dropna(subset=cols, inplace=True)
                removed = initial_rows - len(cleaned_df)
                logs.append(f"Dropped {removed} rows with missing values in columns: {cols}.")

            elif action_type == "coerce_type":
                target_type = action.parameters.get("target_type")
                
                for col in cols:
                    initial_type = str(cleaned_df[col].dtype)
                    try:
                        if target_type == "int":
                            # Use pandas Nullable integer type to handle potential nulls safely
                            cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce').astype('Int64')
                        elif target_type == "float":
                            cleaned_df[col] = pd.to_numeric(cleaned_df[col], errors='coerce')
                        elif target_type == "datetime":
                            cleaned_df[col] = pd.to_datetime(cleaned_df[col], errors='coerce')
                        elif target_type == "str":
                            cleaned_df[col] = cleaned_df[col].astype(str)
                        elif target_type == "category":
                            cleaned_df[col] = cleaned_df[col].astype("category")
                        else:
                            logs.append(f"Unsupported target datatype: '{target_type}' on '{col}'.")
                            continue
                            
                        logs.append(f"Coerced column '{col}' from '{initial_type}' to '{target_type}'.")
                    except Exception as ex:
                        logs.append(f"Failed to coerce column '{col}' to '{target_type}': {str(ex)}")

            elif action_type == "rename_columns":
                mapping = action.parameters.get("mapping", {})
                if mapping:
                    cleaned_df.rename(columns=mapping, inplace=True)
                    logs.append(f"Renamed columns: {mapping}.")
            
            else:
                logs.append(f"Warning: Cleaning action '{action_type}' is not supported.")
                
        except Exception as e:
            logger.error(f"Error applying cleaning action {action_type} on columns {cols}: {e}")
            logs.append(f"Error applying {action_type} on {cols}: {str(e)}")

    return cleaned_df, logs


def compute_kpi(df: pd.DataFrame, col: str, metric: str) -> Union[str, float, int, None]:
    """Computes a specific statistical summary metric on a target column.

    Args:
        df: The pandas DataFrame.
        col: The target column name (or names separated by comma).
        metric: The operation (mean, sum, min, max, count, std, median, nunique, corr).

    Returns:
        The calculated scalar value formatted as a string/float, or None on failure.
    """
    metric = metric.strip().lower()
    
    # Handle Correlation
    if metric == "corr" or "," in col:
        cols = [c.strip() for c in col.split(",") if c.strip() in df.columns]
        if len(cols) == 2:
            try:
                # Ensure they are numeric
                if pd.api.types.is_numeric_dtype(df[cols[0]]) and pd.api.types.is_numeric_dtype(df[cols[1]]):
                    correlation = df[cols[0]].corr(df[cols[1]])
                    return float(correlation) if not pd.isna(correlation) else None
                else:
                    return "Error: non-numeric columns for correlation"
            except Exception as e:
                return f"Error: {str(e)}"
        else:
            return "Error: correlation requires exactly two valid columns"

    # Regular single column metrics
    if col not in df.columns:
        return f"Error: column '{col}' not found"

    series = df[col]
    
    try:
        if metric == "count":
            return int(series.count())
        elif metric == "nunique":
            return int(series.nunique())
        
        # Numeric checks
        if not pd.api.types.is_numeric_dtype(series):
            # Check if it can be coerced
            coerced = pd.to_numeric(series, errors='coerce')
            if coerced.dropna().empty:
                return f"Error: column '{col}' is non-numeric for metric '{metric}'"
            series = coerced

        if metric == "mean":
            val = series.mean()
            return float(val) if not pd.isna(val) else None
        elif metric == "sum":
            val = series.sum()
            return float(val) if not pd.isna(val) else None
        elif metric == "min":
            val = series.min()
            return float(val) if not pd.isna(val) else None
        elif metric == "max":
            val = series.max()
            return float(val) if not pd.isna(val) else None
        elif metric == "std":
            val = series.std()
            return float(val) if not pd.isna(val) else None
        elif metric == "median":
            val = series.median()
            return float(val) if not pd.isna(val) else None
        else:
            return f"Error: Unsupported metric '{metric}'"
    except Exception as e:
        logger.error(f"Error computing KPI {metric} on column {col}: {e}")
        return f"Error: {str(e)}"

