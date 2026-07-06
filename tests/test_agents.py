"""Unit tests for the DataInsightAI specialized AI Agent architecture."""

import pandas as pd
import pytest

# Import agents
from agents.orchestrator import OrchestratorAgent
from agents.understanding import DatasetUnderstandingAgent
from agents.data_cleaning import DataCleaningAgent
from agents.analysis import AnalysisAgent
from agents.visualization import VisualizationAgent
from agents.insight import InsightAgent
from agents.report import ReportAgent
from agents.chat import ChatAgent

@pytest.fixture
def sample_df():
    """Returns a simple pandas DataFrame for testing."""
    return pd.DataFrame({"A": [1, 2, 3], "B": [10, 20, 30]})


def test_dataset_understanding_agent(sample_df):
    """Verify DatasetUnderstandingAgent run method, returns structure, and type classifications."""
    agent = DatasetUnderstandingAgent()
    result = agent.run(sample_df)
    
    assert isinstance(result, dict)
    assert "json_data" in result
    assert "explanation" in result
    
    json_data = result["json_data"]
    assert json_data["inferred_domain"] == "General Operations"
    assert "A" in json_data["metadata_summary"]
    assert json_data["metadata_summary"]["A"]["detected_type"] == "Numerical"
    assert len(json_data["suggested_analyses"]) == 3
    assert len(result["explanation"]) > 0



def test_data_cleaning_agent():
    """Verify DataCleaningAgent removes duplicates, fills missing cells, auto-dates, and detects outliers."""
    # Create custom dirty dataframe
    df = pd.DataFrame({
        "Transaction_Date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-02", "2025-01-05"],
        "Sales": [10.0, 20.0, 30.0, None, 20.0, 20.0],
        "Customer_ID": [101.0, 102.0, 103.0, 104.0, 102.0, 102.0],
        "Category": ["A", "B", "A", "C", "B", "B"],
        "Outlier_Col": [1, 2, 1, 2, 2, 500]  # Row 1 and 4 are identical, 500 in row 5 is outlier
    })
    
    # Row index 1 and 4 are exact duplicates
    
    agent = DataCleaningAgent()
    cleaned_df, metadata = agent.run(df)
    
    # 1. Duplicates: 6 rows total. 1 duplicate dropped, leaving 5 rows.
    assert len(cleaned_df) == 5
    assert metadata["duplicates_removed"] == 1
    
    # 2. Missing values: Sales null filled with mean (mean of 10, 20, 30, 20 is 20.0)
    assert cleaned_df["Sales"].isnull().sum() == 0
    assert cleaned_df["Sales"].iloc[3] == 20.0  # index 3 was None
    
    # 3. Auto-Date: Transaction_Date should be cast to datetime
    assert pd.api.types.is_datetime64_any_dtype(cleaned_df["Transaction_Date"])
    
    # 4. Identifier alignment: Customer_ID floats cast to strings
    assert str(cleaned_df["Customer_ID"].dtype) == "object"
    assert cleaned_df["Customer_ID"].iloc[0] == "101"
    
    # 5. Outliers: Outlier_Col has 500 which is outlier
    assert "Outlier_Col" in metadata["outliers_found"]
    assert metadata["outliers_found"]["Outlier_Col"] == 1



def test_analysis_agent():
    """Verify AnalysisAgent calculates descriptive stats, KPIs, correlations, and anomalies."""
    sales = [100.0] * 10 + [10000.0]
    quantity = [10] * 10 + [1000]
    dates = pd.date_range("2025-01-01", periods=11)
    categories = ["A"] * 6 + ["B"] * 5
    
    df = pd.DataFrame({
        "Transaction_Date": dates,
        "Sales": sales,
        "Quantity": quantity,
        "Category": categories
    })
    
    agent = AnalysisAgent()
    result = agent.run(df, {})
    
    assert isinstance(result, dict)
    assert "descriptive_statistics" in result
    assert "kpis" in result
    assert "correlation_pairs" in result
    assert "category_summaries" in result
    assert "anomalies_detected" in result
    
    # 1. Descriptive stats checks
    assert result["descriptive_statistics"]["Sales"]["type"] == "numeric"
    assert result["descriptive_statistics"]["Category"]["type"] == "categorical"
    assert result["descriptive_statistics"]["Category"]["unique_values"] == 2
    
    # 2. KPI checks
    assert len(result["kpis"]) > 0
    
    # 3. Correlation checks (Sales and Quantity are highly correlated)
    assert len(result["correlation_pairs"]) > 0
    assert result["correlation_pairs"][0]["column_1"] in ["Sales", "Quantity"]
    assert result["correlation_pairs"][0]["correlation_coefficient"] > 0.9
    
    # 4. Group-by categories check
    assert "Category" in result["category_summaries"]
    assert "A" in result["category_summaries"]["Category"]
    
    # 5. Anomaly checks (10000 is flagged)
    assert "Sales" in result["anomalies_detected"]
    assert result["anomalies_detected"]["Sales"][0]["value"] == 10000.0




def test_visualization_agent():
    """Verify VisualizationAgent scans and proposes all supported chart categories."""
    df = pd.DataFrame({
        "Transaction_Date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
        "Sales": [10.0, 20.0, 30.0],
        "Quantity": [1, 2, 3],
        "Category": ["A", "B", "A"]
    })
    
    agent = VisualizationAgent()
    result = agent.run(df, {})
    
    assert isinstance(result, list)
    chart_types = [p["chart_type"] for p in result]
    
    assert "correlation_matrix" in chart_types
    assert "line" in chart_types
    assert "bar" in chart_types
    assert "pie" in chart_types
    assert "scatter" in chart_types
    assert "histogram" in chart_types
    assert "box" in chart_types



def test_insight_agent():
    """Verify InsightAgent run method, fallback returns, and content properties."""
    df = pd.DataFrame({
        "A": [1, 2, 3],
        "B": [10, 20, 30]
    })
    
    # Mock analysis results
    analysis = {
        "kpis": [{"column": "A", "kpi_name": "Total A", "value": 6.0, "description": "Sum of A"}],
        "correlation_pairs": [{"column_1": "A", "column_2": "B", "correlation_coefficient": 1.0}],
        "anomalies_detected": {"A": []},
        "outliers_found": {"A": []}
    }
    
    agent = InsightAgent()
    result = agent.run(df, analysis)
    
    assert isinstance(result, list)
    assert len(result) > 0
    
    first = result[0]
    assert "title" in first
    assert "type" in first
    assert "content" in first
    
    # Check that KPI and Correlation fallbacks were processed
    titles = [item["title"] for item in result]
    assert any("KPI Focus" in t for t in titles)
    assert any("Collinear Growth" in t for t in titles)



def test_report_agent(sample_df):
    """Verify ReportAgent run method compiles a valid physical PDF file on disk."""
    import os
    agent = ReportAgent()
    
    # Mock data summaries
    cleaning = {"duplicates_removed": 1, "cleaning_report": ["Deduplication check: 1 duplicate row dropped."]}
    analysis = {
        "descriptive_statistics": {
            "A": {"type": "numeric", "mean": 2.0, "median": 2.0, "std": 1.0, "min": 1.0, "max": 3.0, "sum": 6.0, "count": 3}
        }
    }
    insights = [
        {"title": "KPI Aggregates Reached", "type": "Opportunity", "content": "Sample business content."}
    ]
    
    result_path = agent.run(sample_df, cleaning, analysis, insights)
    
    assert isinstance(result_path, str)
    assert result_path.endswith(".pdf")
    assert os.path.exists(result_path)
    assert os.path.getsize(result_path) > 0



def test_chat_agent(sample_df):
    """Verify ChatAgent run method, returns, and fallback QA parsing checks."""
    agent = ChatAgent()
    
    # 1. Test row count fallback
    res_rows = agent.run("How many rows are in the table?", sample_df, [])
    assert isinstance(res_rows, str)
    assert "3" in res_rows
    
    # 2. Test column names fallback
    res_cols = agent.run("What are the columns?", sample_df, [])
    assert "A" in res_cols
    assert "B" in res_cols
    
    # 3. Test average fallback
    res_avg = agent.run("What is average of A?", sample_df, [])
    assert "2.00" in res_avg



def test_orchestrator_agent(sample_df):
    """Verify OrchestratorAgent coordinates the sub-agents and runs pipeline."""
    orchestrator = OrchestratorAgent()
    state = orchestrator.run(sample_df)
    
    assert isinstance(state, dict)
    assert "cleaning_metadata" in state
    assert "understanding_metadata" in state
    assert "analysis_metadata" in state
    assert "visualization_metadata" in state
    assert "insight_metadata" in state
    assert "pdf_report_path" in state
    assert "completed" in state["status"].lower()
