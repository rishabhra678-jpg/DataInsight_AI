"""Unit tests for the data processor utility of DataInsightAI."""

import pandas as pd
import numpy as np
import pytest
from tools.data_processor import (
    get_basic_stats,
    apply_cleaning_pipeline,
    compute_kpi,
    CleaningPipeline,
    CleaningAction,
    validate_dataframe
)

def test_get_basic_stats():
    """Verify that dataframe column descriptions, null counts, and duplicates are correctly computed."""
    df = pd.DataFrame({
        "A": [1, 2, np.nan, 4],
        "B": ["x", "y", "z", "z"],
        "C": [10.0, 20.0, 30.0, 40.0]
    })
    
    # Concatenate a duplicate row (row index 1)
    df_dup = pd.concat([df, df.iloc[1:2]], ignore_index=True)
    
    stats = get_basic_stats(df_dup)
    
    assert stats["rows"] == 5
    assert stats["columns"] == 3
    assert stats["duplicate_rows"] == 1
    assert stats["columns_info"]["A"]["missing_count"] == 1
    assert stats["columns_info"]["A"]["missing_percentage"] == 20.0  # 1 out of 5
    assert stats["columns_info"]["B"]["unique_count"] == 3  # x, y, z

def test_apply_cleaning_pipeline():
    """Verify deduplication and value imputation cleaning operations behave correctly."""
    df = pd.DataFrame({
        "A": [1.0, 2.0, None, 6.0],
        "B": ["x", "x", "y", "y"]
    })
    
    # Append a duplicate row
    df = pd.concat([df, df.iloc[0:1]], ignore_index=True)
    
    # Pipeline actions
    action_dedup = CleaningAction(action_type="remove_duplicates", columns=[])
    action_impute = CleaningAction(
        action_type="fill_missing", 
        columns=["A"], 
        parameters={"strategy": "mean"}
    )
    
    pipeline = CleaningPipeline(actions=[action_dedup, action_impute])
    cleaned_df, logs = apply_cleaning_pipeline(df, pipeline)
    
    # Expected rows: 5 initial - 1 duplicate = 4 rows.
    assert len(cleaned_df) == 4
    
    # Null values should be imputed
    assert cleaned_df["A"].isnull().sum() == 0
    
    # Mean of non-null A values (1.0, 2.0, 6.0) is 9.0 / 3 = 3.0
    # Cleaned series: index 0: 1.0, index 1: 2.0, index 2: 3.0 (imputed), index 3: 6.0
    assert cleaned_df["A"].iloc[2] == 3.0
    
    # Verify log output details
    assert any("duplicate" in log.lower() for log in logs)
    assert any("filled" in log.lower() for log in logs)

def test_compute_kpi_aggregations():
    """Verify statistical aggregate evaluations and correlation calculations."""
    df = pd.DataFrame({
        "Sales": [100.0, 200.0, 300.0],
        "Profit": [10.0, 20.0, 40.0],
        "Category": ["A", "B", "A"]
    })
    
    # Check mean calculation
    mean_sales = compute_kpi(df, "Sales", "mean")
    assert mean_sales == 200.0
    
    # Check sum calculation
    sum_profit = compute_kpi(df, "Profit", "sum")
    assert sum_profit == 70.0
    
    # Check nunique on categorical values
    nunique_cat = compute_kpi(df, "Category", "nunique")
    assert nunique_cat == 2
    
    # Check correlation between Sales and Profit
    correlation = compute_kpi(df, "Sales,Profit", "corr")
    assert isinstance(correlation, float)
    assert correlation > 0.90  # Extremely positive correlation
    
    # Check non-existent column error response
    err_res = compute_kpi(df, "Revenue", "mean")
    assert "not found" in str(err_res)


def test_validate_dataframe():
    """Verify that dataframe validation logic detects empty and corrupted tables."""
    # Valid dataframe
    df_valid = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    is_valid, msg = validate_dataframe(df_valid)
    assert is_valid is True
    assert msg == "Dataset is valid."

    # Empty dataframe
    df_empty = pd.DataFrame()
    is_valid, msg = validate_dataframe(df_empty)
    assert is_valid is False
    assert "empty" in msg.lower()

    # Unnamed columns dataframe
    df_unnamed = pd.DataFrame([[1, 2], [3, 4]], columns=["Unnamed: 0", "Unnamed: 1"])
    is_valid, msg = validate_dataframe(df_unnamed)
    assert is_valid is False
    assert "unnamed placeholders" in msg.lower()

