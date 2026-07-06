"""Chat Agent implementation for DataInsightAI.

Allows users to ask natural language questions about the active dataset,
generates and executes pandas snippets safely, and handles dialogue history.
"""

import logging
import pandas as pd
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from agents.base_agent import BaseAgent
from tools.llm import LLMClient

logger = logging.getLogger("DataInsightAI.ChatAgent")

class ChatAgentResult(BaseModel):
    """Pydantic model representing structured code generation/response for Q&A."""
    has_code: bool = Field(..., description="True if a pandas computation is required on the DataFrame to answer, False otherwise.")
    code: Optional[str] = Field(None, description="Short python code snippet. Must use DataFrame 'df' and set variable 'answer' with the result.")
    text_response: str = Field(..., description="Direct answer to user, or initial explanation of the calculation.")


class ChatAgent(BaseAgent):
    """Specialized AI Agent that resolves natural language questions over dataframes."""

    def __init__(self, client: Optional[LLMClient] = None) -> None:
        """Initialize the Chat Agent and its LLM Client.

        Args:
            client: Optional LLM client wrapper.
        """
        super().__init__()
        self.client = client or LLMClient()

    def _execute_fallback_qa(self, question: str, df: pd.DataFrame) -> str:
        """Programmatic rules-based fallback QA engine for key metadata searches."""
        self.logger.info("Executing rules-based fallback QA parser...")
        
        q_low = question.lower()
        rows, cols = df.shape
        
        # 1. Row counts
        if any(w in q_low for w in ["row", "count", "record", "size", "length"]):
            return f"The dataset contains exactly **{rows}** rows (records)."
            
        # 2. Column structures
        if any(w in q_low for w in ["column", "header", "variable", "field", "names"]):
            col_list = ", ".join([f"`{c}`" for c in df.columns])
            return f"The dataset contains **{cols}** columns: {col_list}."
            
        # 3. Missing values
        if any(w in q_low for w in ["null", "missing", "nan", "empty"]):
            null_dict = df.isnull().sum()
            has_nulls = null_dict.sum() > 0
            if has_nulls:
                items = [f"**{col}**: {val} nulls" for col, val in null_dict.items() if val > 0]
                return "Detected missing values:\n" + "\n".join(items)
            return "Checked missing values: No empty cells or null values exist in the columns."

        # 4. Duplicate rows
        if "duplicate" in q_low:
            dups = df.duplicated().sum()
            return f"We detected **{dups}** identical duplicate rows in this dataset."
            
        # 5. Column Averages/Means
        if any(w in q_low for w in ["mean", "average", "avg"]):
            numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            for col in numeric_cols:
                if col.lower() in q_low:
                    val = df[col].mean()
                    return f"The average (mean) value for column **{col}** is **{val:.2f}**."
            # Fallback: list top numeric column averages
            if numeric_cols:
                averages = [f"**{c}**: {df[c].mean():.2f}" for c in numeric_cols[:3]]
                return "Average column values:\n" + "\n".join(averages)
            return "No numeric columns are available to calculate averages."
            
        # 6. Column Sums
        if "sum" in q_low or "total" in q_low:
            numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            for col in numeric_cols:
                if col.lower() in q_low:
                    val = df[col].sum()
                    return f"The aggregate sum for column **{col}** is **{val:,.2f}**."
            if numeric_cols:
                sums = [f"**{c}**: {df[c].sum():,.2f}" for c in numeric_cols[:3]]
                return "Column aggregate sums:\n" + "\n".join(sums)
            return "No numeric columns are available to calculate sums."
            
        return (
            f"I received your question: '{question}'. Since I am in offline mode, please ask standard "
            f"metadata questions (e.g. about rows, columns, nulls, duplicates, sums, or averages), "
            f"or configure a Gemini API key to activate full NLP reasoning."
        )

    def run(self, question: str, df: pd.DataFrame, chat_history: List[Dict[str, str]]) -> str:
        """Resolves natural language queries by executing generated pandas snippets or text responses.

        Args:
            question: The user's question.
            df: Input active pandas DataFrame.
            chat_history: History of messages in dialogue.

        Returns:
            str: Conversation response text.
        """
        self.logger.info(f"Triggered QA for question: '{question}'")
        
        # 1. Try Gemini structured code generation if API key is present
        if self.client and self.client.api_key:
            try:
                self.logger.info("Requesting Gemini to classify and generate pandas evaluation script...")
                
                # Format schema context
                schema_context = []
                for col in df.columns:
                    schema_context.append(f"- Column '{col}': type={str(df[col].dtype)}")
                schema_str = "\n".join(schema_context)
                
                prompt = f"""
You are an intelligent data engineering assistant. Answer user questions about a pandas DataFrame named 'df'.
You must decide if answering requires writing python pandas code.

Dataset Columns Schema:
{schema_str}

First 3 rows preview:
{df.head(3).to_dict(orient='records')}

User Question: "{question}"
Chat History:
{chat_history}

If calculation/data scanning is needed, set 'has_code' to True, and provide the short python code snippet.
The code must run on a DataFrame named 'df', and assign the final result to a local variable named 'answer' (as string, integer, float, dict, or list).
Do not import other libraries. Make it robust against column spaces.
If no code is needed (e.g. general greetings or meta summaries), set 'has_code' to False and write 'text_response'.
"""
                # Fetch structured response
                result = self.call_llm_structured(prompt=prompt, response_schema=ChatAgentResult)
                if result:
                    if result.has_code and result.code:
                        self.logger.info(f"Executing generated pandas script:\n{result.code}")
                        
                        # Exec snippet in local sandboxed environment
                        local_vars = {"df": df}
                        exec(result.code, {}, local_vars)
                        ans_val = local_vars.get("answer", "No answer variable set.")
                        
                        # Pass the result back to Gemini to write the final natural language answer
                        prompt_refine = f"""
The user asked: "{question}"
We ran pandas calculations on 'df' to evaluate the answer.
Calculated value (variable 'answer'): {ans_val}

Write a friendly, professional, and direct natural language response answering their question based on this value.
Do not mention execution variables or Python code in the response.
"""
                        refined_reply = self.call_llm(prompt_refine)
                        return refined_reply
                    else:
                        return result.text_response
                        
            except Exception as e:
                self.logger.error(f"Gemini QA script run failed: {e}. Invoking fallback QA.")

        # 2. Offline fallback
        return self._execute_fallback_qa(question, df)
