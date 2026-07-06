"""Sidebar component for the DataInsightAI Streamlit dashboard."""

import streamlit as st
import os

def render_sidebar():
    """Renders the settings and configuration sidebar."""
    st.sidebar.markdown(
        """
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="color: #1E3A8A; font-family: 'Outfit', sans-serif; margin-bottom: 0;">DataInsightAI 📊</h2>
            <p style="color: #6B7280; font-size: 0.9rem; margin-top: 5px;">Intelligent Multi-Agent Platform</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.sidebar.markdown("### ⚙️ API Configuration")
    
    # Check if API key is in environment variables
    env_api_key = os.getenv("GEMINI_API_KEY", "")
    
    # Input field for Gemini API key (prepopulated from env if exists)
    api_key_input = st.sidebar.text_input(
        "Google Gemini API Key",
        type="password",
        value=env_api_key,
        help="Provide your Google Gemini API key. Alternatively, set GEMINI_API_KEY in your .env file."
    )
    
    # Store API key in session state
    if api_key_input:
        st.session_state["gemini_api_key"] = api_key_input
        # Update os.environ as fallback for libraries
        os.environ["GEMINI_API_KEY"] = api_key_input
    
    st.sidebar.markdown("### 🤖 Agent Settings")
    
    default_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    model_options = ["gemini-2.5-flash", "gemini-2.5-pro"]
    default_idx = model_options.index(default_model) if default_model in model_options else 0
    
    selected_model = st.sidebar.selectbox(
        "Base Model selection",
        options=model_options,
        index=default_idx,
        help="gemini-2.5-flash is faster and cost-efficient. gemini-2.5-pro is recommended for deeper analytical reasoning."
    )
    st.session_state["gemini_model"] = selected_model
    # Update environment
    os.environ["GEMINI_MODEL"] = selected_model
    
    temperature = st.sidebar.slider(
        "Agent Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
        help="Lower values are more focused and analytical. Higher values are more creative."
    )
    st.session_state["agent_temperature"] = temperature

    st.sidebar.markdown("---")
    
    # System Status / Features Info
    st.sidebar.markdown("### 🛠️ Specialized Agents")
    st.sidebar.markdown(
        """
        - 🧭 **Orchestrator Agent**: Coordinates flow
        - 🧹 **Data Cleaning Agent**: Preprocessing
        - 🔍 **Understanding Agent**: Context & types
        - 📈 **Analysis Agent**: Metric aggregates
        - 🎨 **Visualization Agent**: Chart layout config
        - 💡 **Insight Agent**: Explains trends
        - 📄 **Report Agent**: Summary & PDF layout
        - 💬 **Chat Agent**: Conversational QA
        """
    )
    
    st.sidebar.markdown(
        """
        <div style="font-size: 0.8rem; text-align: center; color: #9CA3AF; margin-top: 30px;">
            DataInsightAI v1.0.0<br>
            Kaggle AI Agents Capstone
        </div>
        """,
        unsafe_allow_html=True
    )
