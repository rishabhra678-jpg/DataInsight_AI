"""Orchestrator Agent class definition for DataInsightAI."""

import pandas as pd
import logging
from typing import Dict, Any

# Import Specialized Agents
from agents.base_agent import BaseAgent
from agents.understanding import DatasetUnderstandingAgent
from agents.data_cleaning import DataCleaningAgent
from agents.analysis import AnalysisAgent
from agents.visualization import VisualizationAgent
from agents.insight import InsightAgent
from agents.report import ReportAgent
from agents.chat import ChatAgent

logger = logging.getLogger("DataInsightAI.OrchestratorAgent")

class OrchestratorAgent(BaseAgent):
    """Core coordinating agent that sequences and manages the multi-agent pipeline."""

    def __init__(self) -> None:
        """Initialize OrchestratorAgent and its specialized sub-agents."""
        super().__init__()
        self.understanding_agent = DatasetUnderstandingAgent()
        self.cleaning_agent = DataCleaningAgent()
        self.analysis_agent = AnalysisAgent()
        self.visualization_agent = VisualizationAgent()
        self.insight_agent = InsightAgent()
        self.report_agent = ReportAgent()
        self.chat_agent = ChatAgent()

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Runs the entire multi-agent analysis sequence.

        Args:
            df: Input raw pandas DataFrame.

        Returns:
            Dict[str, Any]: Consolidated pipeline state metadata.
        """
        self.logger.info("Initializing multi-agent pipeline orchestration...")
        
        # 1. Run Data Cleaning Agent
        self.logger.info("Triggering Data Cleaning Agent...")
        cleaned_df, cleaning_meta = self.cleaning_agent.run(df)
        
        # 2. Run Dataset Understanding Agent
        self.logger.info("Triggering Dataset Understanding Agent...")
        understanding_meta = self.understanding_agent.run(cleaned_df)
        
        # 3. Run Analysis Agent
        self.logger.info("Triggering Analysis Agent...")
        analysis_meta = self.analysis_agent.run(cleaned_df, understanding_meta)
        
        # 4. Run Visualization Agent
        self.logger.info("Triggering Visualization Agent...")
        visualization_meta = self.visualization_agent.run(cleaned_df, understanding_meta)
        
        # 5. Run Insight Agent
        self.logger.info("Triggering Insight Agent...")
        insight_meta = self.insight_agent.run(cleaned_df, analysis_meta)
        
        # 6. Run Report Agent
        self.logger.info("Triggering Report Agent...")
        pdf_path = self.report_agent.run(
            cleaned_df, 
            cleaning_meta, 
            analysis_meta, 
            insight_meta
        )
        
        # Consolidate pipeline state metrics
        pipeline_state = {
            "cleaning_metadata": cleaning_meta,
            "understanding_metadata": understanding_meta,
            "analysis_metadata": analysis_meta,
            "visualization_metadata": visualization_meta,
            "insight_metadata": insight_meta,
            "pdf_report_path": pdf_path,
            "status": "Pipeline completed successfully (mock mode)"
        }
        
        self.logger.info("Multi-agent pipeline orchestration completed successfully.")
        return pipeline_state
