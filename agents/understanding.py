"""Dataset Understanding Agent implementation for DataInsightAI.

Detects column datatypes (numerical, categorical, datetime, boolean),
infers dataset domains, suggests analyses, and generates natural summaries.
"""

import logging
import pandas as pd
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from agents.base_agent import BaseAgent
from tools.llm import LLMClient

logger = logging.getLogger("DataInsightAI.DatasetUnderstandingAgent")

class ColumnClassification(BaseModel):
    """Pydantic model describing column classification properties."""
    detected_type: str = Field(..., description="Numerical, Categorical, Boolean, or Datetime")
    description: str = Field(..., description="A short description of the column's role in this dataset.")

class DatasetUnderstandingResult(BaseModel):
    """Pydantic model containing consolidated understanding metadata."""
    dataset_name: str = Field(..., description="Descriptive name of the dataset.")
    inferred_domain: str = Field(..., description="Sales, Finance, HR, Healthcare, Marketing, or General.")
    metadata_summary: Dict[str, ColumnClassification] = Field(..., description="Classification of columns and descriptions.")
    suggested_analyses: List[str] = Field(..., description="3 useful analyses or business questions to explore.")
    natural_language_summary: str = Field(..., description="A 2-3 sentence executive summary of the dataset.")


class DatasetUnderstandingAgent(BaseAgent):
    """Agent responsible for semantic analysis and context understanding of dataframes."""

    def __init__(self, client: Optional[LLMClient] = None) -> None:
        """Initialize the Dataset Understanding Agent.

        Args:
            client: Optional LLM client wrapper.
        """
        super().__init__()
        self.client = client or LLMClient()

    def _classify_column_type(self, series: pd.Series) -> str:
        """Programmatically classifies the pandas series column data type."""
        if series.dropna().empty:
            return "Categorical"
            
        dtype = str(series.dtype)
        
        # 1. Check Boolean
        if pd.api.types.is_bool_dtype(series):
            return "Boolean"
        # Check binary integer/float/object representation
        unique_vals = series.dropna().unique()
        if len(unique_vals) <= 2:
            unique_set = set(unique_vals)
            if unique_set.issubset({0, 1, 0.0, 1.0, True, False, "True", "False", "Yes", "No"}):
                return "Boolean"
                
        # 2. Check Datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            return "Datetime"
        # Try checking string parsing
        if dtype == "object":
            try:
                # Sample head values to parse quickly
                samples = series.dropna().head(10)
                coerced = pd.to_datetime(samples, errors='coerce')
                if coerced.notnull().sum() > 0 and (coerced.notnull().sum() / len(samples) > 0.8):
                    return "Datetime"
            except Exception:
                pass
                
        # 3. Check Numerical
        if pd.api.types.is_numeric_dtype(series):
            return "Numerical"
            
        return "Categorical"

    def _infer_domain_rules(self, df: pd.DataFrame) -> str:
        """Rule-based domain inference based on column name keyword indicators."""
        columns_lower = [str(col).lower() for col in df.columns]
        
        domain_keywords = {
            "Sales/Retail": ["sales", "revenue", "profit", "price", "quantity", "product", "discount", "cost", "orders"],
            "Human Resources (HR)": ["salary", "employee", "department", "hire", "tenure", "manager", "rate", "performance", "job"],
            "Finance/Accounting": ["stock", "balance", "loan", "interest", "expense", "asset", "liability", "tax", "equity"],
            "Healthcare": ["patient", "diagnosis", "doctor", "age", "blood", "hospital", "clinical", "disease", "visit"],
            "Marketing/Web Analytics": ["visitor", "click", "campaign", "impressions", "channel", "ad", "conversion", "session"]
        }
        
        scores = {domain: 0 for domain in domain_keywords}
        for domain, keywords in domain_keywords.items():
            for kw in keywords:
                scores[domain] += sum(1 for col in columns_lower if kw in col)
                
        best_domain = max(scores, key=scores.get)
        if scores[best_domain] > 0:
            return best_domain
        return "General Operations"

    def _get_suggested_analyses(self, domain: str) -> List[str]:
        """Provides 3 descriptive suggested analyses based on the inferred domain."""
        if "Sales" in domain:
            return [
                "Determine high-revenue product categories and examine transaction volumes.",
                "Calculate discount-to-profit margin correlations to assess discount effectiveness.",
                "Track seasonal revenue trends over transaction date intervals."
            ]
        elif "HR" in domain:
            return [
                "Examine department-wise salary and compensation distributions.",
                "Analyze employee performance satisfaction correlations.",
                "Assess employee tenure indicators and turnover risk factors."
            ]
        elif "Finance" in domain:
            return [
                "Identify expense variation patterns over date cycle logs.",
                "Examine loan category distributions and interest margins.",
                "Analyze overall asset to liability weight structures."
            ]
        elif "Marketing" in domain:
            return [
                "Examine channel conversion rates and visitor clicks.",
                "Track marketing campaign impressions vs click-through scores.",
                "Map user session frequencies against click conversions."
            ]
        else:
            return [
                "Examine numeric aggregates and descriptive stats for variables.",
                "Count categorical items and chart frequency distributions.",
                "Calculate correlation scores across all numerical variables."
            ]

    def _generate_markdown_report(self, result: Dict[str, Any], rows: int, cols: int) -> str:
        """Compiles metadata structures into a polished Markdown report."""
        markdown = f"""
## 🔍 Dataset Inferred Profile

* **Inferred Domain**: **{result.get('inferred_domain', 'General')}**
* **Total Rows**: `{rows}`
* **Total Columns**: `{cols}`

### 📝 Executive Summary
{result.get('natural_language_summary', 'No summary generated.')}

### 💡 Suggested Analytical Questions
"""
        for idx, question in enumerate(result.get("suggested_analyses", []), 1):
            markdown += f"{idx}. {question}\n"
            
        markdown += "\n### 📖 Column Dictionary & Classification\n"
        markdown += "| Column Name | Classified Type | Inferred Role / Description |\n"
        markdown += "| :--- | :--- | :--- |\n"
        
        for col, info in result.get("metadata_summary", {}).items():
            dtype = info.get("detected_type", "Unknown")
            desc = info.get("description", "Column attribute.")
            markdown += f"| **{col}** | `{dtype}` | {desc} |\n"
            
        return markdown

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Scans DataFrame column types and constructs metadata summaries.

        Args:
            df: Input pandas DataFrame.

        Returns:
            Dict[str, Any]:
                - "json_data": Structured understanding result dictionary.
                - "explanation": Human-readable Markdown summary.
        """
        self.logger.info("Executing dataset understanding analysis...")
        
        rows, cols = df.shape
        
        # 1. Programmatic Pre-classification
        pre_classified_meta = {}
        for col in df.columns:
            detected = self._classify_column_type(df[col])
            pre_classified_meta[col] = {
                "detected_type": detected,
                "description": f"Variable representing '{col}' column attributes."
            }
            
        inferred_dom = self._infer_domain_rules(df)
        suggestions = self._get_suggested_analyses(inferred_dom)
        
        # 2. Try LLM Call (if API key exists)
        llm_result = None
        if self.client and self.client.api_key:
            try:
                self.logger.info("Requesting Gemini for semantic metadata descriptions...")
                prompt = f"""
Please analyze the dataset properties below and generate structured understanding metadata.
Rows: {rows}
Columns: {cols}

Programmatic Column Classification:
{pre_classified_meta}

Inferred Domain: {inferred_dom}

Columns preview values (first 5 rows):
{df.head(5).to_dict(orient='records')}

Generate the dataset name, inferred domain, a natural language summary, suggested analyses,
and refine the descriptions of columns to represent real business terms.
"""
                # Query Gemini using structured Pydantic schema
                llm_result = self.call_llm_structured(prompt=prompt, response_schema=DatasetUnderstandingResult)
            except Exception as e:
                self.logger.error(f"Gemini understanding request failed: {e}. Falling back to rules.")
                
        # 3. Handle Fallback if LLM failed/keyless
        if llm_result is not None:
            json_dict = llm_result.model_dump()
        else:
            self.logger.info("No Gemini response. Utilizing rules-based pre-classifications.")
            # Refine descriptions programmatically
            refined_dictionary = {}
            for col, item in pre_classified_meta.items():
                refined_dictionary[col] = ColumnClassification(
                    detected_type=item["detected_type"],
                    description=f"Tracks {item['detected_type'].lower()} elements for '{col}' variables."
                )
                
            summary_text = (
                f"This dataset contains {rows} rows and {cols} columns, capturing attributes within the "
                f"'{inferred_dom}' domain. Visual scanning identified keys corresponding to "
                f"{', '.join(list(df.columns)[:5])} columns."
            )
            
            fallback_obj = DatasetUnderstandingResult(
                dataset_name="Programmatic Data Profile",
                inferred_domain=inferred_dom,
                metadata_summary=refined_dictionary,
                suggested_analyses=suggestions,
                natural_language_summary=summary_text
            )
            json_dict = fallback_obj.model_dump()

        # 4. Generate Markdown Explanation
        markdown_report = self._generate_markdown_report(json_dict, rows, cols)
        
        result_state = {
            "json_data": json_dict,
            "explanation": markdown_report
        }
        
        self.logger.info("Dataset understanding analysis completed successfully.")
        return result_state
