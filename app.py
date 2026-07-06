"""Main Streamlit entry point for the DataInsightAI dashboard application."""

import streamlit as st
import pandas as pd
import os
import logging
from dotenv import load_dotenv

# Page Components imports
from app.components.home_page import render_home
from app.components.upload_page import render_upload
from app.components.agent_placeholders import (
    render_cleaning_placeholder,
    render_analysis_placeholder,
    render_visualization_placeholder,
    render_insights_placeholder,
    render_chat_placeholder,
    render_report_placeholder
)

# Load environment configurations
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("DataInsightAI.App")

# Configure Streamlit page options (premium layout)
st.set_page_config(
    page_title="DataInsightAI - Intelligent BI Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design Aesthetics
st.markdown(
    """
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    
    <style>
        /* Base styles overrides */
        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
            color: #1F2937;
        }
        
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif;
            font-weight: 600;
        }
        
        /* Main title styling */
        .main-title {
            background: linear-gradient(90deg, #1E3A8A, #3B82F6, #10B981);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            font-size: 2.8rem;
            margin-bottom: 5px;
        }
        
        .main-subtitle {
            color: #4B5563;
            font-size: 1.1rem;
            margin-bottom: 25px;
        }
        
        /* Glass card styling */
        .glass-card {
            background: rgba(255, 255, 255, 0.8);
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #E5E7EB;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
            margin-bottom: 20px;
        }
        
        /* Agent badges styles */
        .agent-badge {
            background-color: #E0E7FF;
            color: #4F46E5;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 0.8rem;
            font-weight: 600;
            display: inline-block;
            margin-bottom: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


def initialize_state():
    """Initializes states required for tracking dataset variables across pages."""
    if "df" not in st.session_state:
        st.session_state["df"] = None
    if "filename" not in st.session_state:
        st.session_state["filename"] = ""


def render_sidebar() -> str:
    """Renders the sidebar brand info and navigation radio selectors.

    Returns:
        The label of the selected navigation route.
    """
    st.sidebar.markdown(
        """
        <div style="text-align: center; margin-bottom: 25px;">
            <h2 style="color: #1E3A8A; font-family: 'Outfit', sans-serif; margin-bottom: 0;">DataInsightAI 📊</h2>
            <p style="color: #6B7280; font-size: 0.85rem; margin-top: 5px; text-transform: uppercase; letter-spacing: 0.05em;">Multi-Agent AI Platform</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.sidebar.markdown("### 🧭 Dashboard Navigation")
    
    pages = [
        "🏠 Home Overview",
        "📂 Upload & Preview",
        "🧹 Data Cleaning Agent",
        "📊 Analysis Agent",
        "🎨 Visualization Agent",
        "💡 Business Insights Agent",
        "💬 Chat with Data",
        "📄 Report Generation"
    ]
    
    selected_page = st.sidebar.radio(
        "Select Active Page View",
        options=pages,
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    
    # Render active file status
    if st.session_state["df"] is not None:
        rows, cols = st.session_state["df"].shape
        st.sidebar.markdown("### 📁 Active Dataset")
        st.sidebar.success(f"**Name:** {st.session_state['filename']}\n\n**Shape:** {rows} x {cols}")
    else:
        st.sidebar.markdown("### 📁 Active Dataset")
        st.sidebar.info("No dataset active. Go to 'Upload & Preview' to load one.")
        
    st.sidebar.markdown(
        """
        <div style="font-size: 0.8rem; text-align: center; color: #9CA3AF; margin-top: 50px;">
            DataInsightAI v1.0.0 (Phase 1)<br>
            Kaggle AI Agents Capstone
        </div>
        """,
        unsafe_allow_html=True
    )
    
    return selected_page


def main():
    """Main dashboard coordinator."""
    initialize_state()
    active_page = render_sidebar()
    
    # Route execution to proper components
    if active_page == "🏠 Home Overview":
        render_home()
    elif active_page == "📂 Upload & Preview":
        render_upload()
    elif active_page == "🧹 Data Cleaning Agent":
        render_cleaning_placeholder()
    elif active_page == "📊 Analysis Agent":
        render_analysis_placeholder()
    elif active_page == "🎨 Visualization Agent":
        render_visualization_placeholder()
    elif active_page == "💡 Business Insights Agent":
        render_insights_placeholder()
    elif active_page == "💬 Chat with Data":
        render_chat_placeholder()
    elif active_page == "📄 Report Generation":
        render_report_placeholder()


if __name__ == "__main__":
    main()
