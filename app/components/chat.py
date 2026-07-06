"""Conversational QA Chat component for the DataInsightAI Streamlit dashboard."""

import streamlit as st
from typing import Any

def render_chat(orchestrator: Any, state: Any):
    """Renders the interactive natural language chat panel.

    Args:
        orchestrator: Orchestrator instance.
        state: Active OrchestratorState.
    """
    st.markdown("## 💬 Chat with Dataset")
    st.markdown("Ask direct natural language questions about your data schema, columns, or metrics.")
    
    # Display message history
    for msg in state.chat_history:
        role = msg.get("role")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            
    # Input box
    user_query = st.chat_input("Type your question here (e.g. 'Which product has the highest sales?', 'Are there null values?')")
    
    if user_query:
        # Display user message
        with st.chat_message("user"):
            st.markdown(user_query)
            
        # Generate and display assistant answer
        with st.chat_message("assistant"):
            with st.spinner("AI Agent is examining dataset..."):
                answer = orchestrator.handle_chat_query(state, user_query)
                st.markdown(answer)
                
        # Trigger screen refresh to maintain chat sequence
        st.rerun()
