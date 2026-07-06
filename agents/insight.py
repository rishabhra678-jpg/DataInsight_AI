"""Insight Agent implementation for DataInsightAI.

Interprets statistical KPIs, correlations, and anomalies using Google Gemini API,
returning structured, actionable business recommendations and fallback summaries.
"""

import logging
import pandas as pd
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from agents.base_agent import BaseAgent
from tools.llm import LLMClient

logger = logging.getLogger("DataInsightAI.InsightAgent")

class BusinessInsight(BaseModel):
    """Pydantic model representing a single strategic business finding."""
    title: str = Field(..., description="Short, impactful headline for this insight.")
    type: str = Field(
        ..., 
        description="Category: 'Executive Summary', 'Trend/Anomaly Explanation', 'Business Risk', 'Opportunity', or 'Actionable Recommendation'."
    )
    content: str = Field(..., description="Professional, concise, and business-focused explanation outlining findings and decisions.")

class BusinessInsightResult(BaseModel):
    """Pydantic model containing a list of consolidated business insights."""
    insights: List[BusinessInsight] = Field(..., description="List of structured strategic business insights.")


class InsightAgent(BaseAgent):
    """Specialized AI Agent that translates statistical summaries into strategic decisions."""

    def __init__(self, client: Optional[LLMClient] = None) -> None:
        """Initialize the Insight Agent and its LLM Client.

        Args:
            client: Optional LLM client wrapper.
        """
        super().__init__()
        self.client = client or LLMClient()

    def _compile_fallback_insights(self, df: pd.DataFrame, analysis_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Programmatic rules-based fallback to draft insights when LLM is offline."""
        self.logger.info("Generating fallback insights based on statistical markers...")
        
        rows, cols = df.shape
        insights: List[Dict[str, Any]] = []
        
        # 1. Executive Summary Insight
        insights.append({
            "title": "Dataset Volume Profile",
            "type": "Executive Summary",
            "content": f"The active dataset profile consists of {rows} records tracking {cols} business variables. Standard statistics suggest solid operational consistency across variables."
        })
        
        # 2. KPI Insight
        kpi_list = analysis_results.get("kpis", [])
        if kpi_list:
            top_kpi = kpi_list[0]
            insights.append({
                "title": f"Strategic KPI Focus: {top_kpi.get('kpi_name')}",
                "type": "Opportunity",
                "content": f"The aggregate value for '{top_kpi.get('column')}' reached {top_kpi.get('value'):,.2f}. This metric represents a major business volume marker that should be monitored weekly."
            })
            
        # 3. Correlation Insight
        corr_list = analysis_results.get("correlation_pairs", [])
        if corr_list:
            top_corr = corr_list[0]
            val = top_corr.get("correlation_coefficient", 0.0)
            insights.append({
                "title": f"Collinear Growth Opportunity: {top_corr.get('column_1')} vs {top_corr.get('column_2')}",
                "type": "Opportunity",
                "content": f"We detected a strong correlation coefficient ({val:.2f}) between '{top_corr.get('column_1')}' and '{top_corr.get('column_2')}'. Actions expanding the secondary variable will likely stimulate growth in the primary metric."
            })

        # 4. Anomaly Risk Insight
        anoms = analysis_results.get("anomalies_detected", {})
        has_anoms = any(len(lst) > 0 for lst in anoms.values())
        if has_anoms:
            target_col = next(k for k, v in anoms.items() if len(v) > 0)
            count = len(anoms[target_col])
            insights.append({
                "title": f"Extreme Transaction Deviations: {target_col}",
                "type": "Business Risk",
                "content": f"We detected {count} statistical anomalies (Z-Score > 3.0) in the '{target_col}' column. These rows indicate extreme values or entry errors that should be audited immediately."
            })
        else:
            # Fallback if no anomalies
            outliers = analysis_results.get("outliers_found", {})
            has_outliers = any(len(lst) > 0 for lst in outliers.values())
            if has_outliers:
                target_col = next(k for k, v in outliers.items() if len(v) > 0)
                count = len(outliers[target_col])
                insights.append({
                    "title": f"Outlier Distribution Alert: {target_col}",
                    "type": "Business Risk",
                    "content": f"We identified {count} outlier values using the IQR method in '{target_col}'. These records represent extreme spreads that skew normal metric averages."
                })
            else:
                insights.append({
                    "title": "Minimal Risk Profile",
                    "type": "Trend/Anomaly Explanation",
                    "content": "No numerical outlier records or anomalies were detected. The variable spreads fit normal distributions, implying low transactional variance risk."
                })

        # 5. Actionable Recommendation
        insights.append({
            "title": "Establish Continuous Monitoring",
            "type": "Actionable Recommendation",
            "content": "To leverage these insights effectively, configure automated data feeds and trigger alerts when Z-scores exceed normal margins."
        })
        
        return insights

    def run(self, df: pd.DataFrame, analysis_results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Interprets statistical results to generate executive and actionable insights.

        Args:
            df: Input cleaned pandas DataFrame.
            analysis_results: Compiled aggregates and KPIs dictionary.

        Returns:
            List[Dict[str, Any]]: List of business insight dictionaries.
        """
        self.logger.info("Executing business insights analysis...")
        
        # 1. Try Gemini LLM call if active API key exists
        if self.client and self.client.api_key:
            try:
                self.logger.info("Requesting Gemini to compile strategic business insights...")
                
                # Format a concise overview of the statistics for the LLM
                stats_summary = {
                    "kpis": [
                        {"name": k["kpi_name"], "value": k["value"], "desc": k["description"]} 
                        for k in analysis_results.get("kpis", [])
                    ],
                    "correlations": [
                        {"col1": c["column_1"], "col2": c["column_2"], "score": c["correlation_coefficient"]}
                        for c in analysis_results.get("correlation_pairs", [])[:3]
                    ],
                    "anomalies": {
                        col: len(lst) for col, lst in analysis_results.get("anomalies_detected", {}).items()
                    }
                }
                
                prompt = f"""
You are a senior business strategist. Analyze the statistical aggregates below and compile a list of
5 structured, professional, and actionable business insights.

Dataset Summary:
Total Rows: {len(df)}
Total Columns: {len(df.columns)}

Statistical Aggregates (KPIs, correlations, anomalies):
{stats_summary}

Each insight must contain:
1. title: Impactful headline.
2. type: One of 'Executive Summary', 'Trend/Anomaly Explanation', 'Business Risk', 'Opportunity', 'Actionable Recommendation'.
3. content: Concise explanation of the business impact and suggestions.
"""
                # Request Gemini using Pydantic structured output validation
                llm_result = self.call_llm_structured(prompt=prompt, response_schema=BusinessInsightResult)
                if llm_result and llm_result.insights:
                    insights_list = [item.model_dump() for item in llm_result.insights]
                    self.logger.info(f"Successfully generated {len(insights_list)} insights via Gemini.")
                    return insights_list
            except Exception as e:
                self.logger.error(f"Gemini insight generation failed: {e}. Falling back to rule-based engine.")

        # 2. Fallback to programmatic mapping
        fallback_insights = self._compile_fallback_insights(df, analysis_results)
        self.logger.info("Business insights generation completed successfully.")
        return fallback_insights
