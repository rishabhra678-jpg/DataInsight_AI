"""Main entry point for the DataInsightAI Streamlit Dashboard (Data Cleaning Agent integration)."""

import streamlit as st
import pandas as pd
import os
import io
import logging
from dotenv import load_dotenv

# Tools imports
from tools.data_processor import read_data, validate_dataframe

# Agent imports
from agents.data_cleaning import clean_dataset

# Load environment configs
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("DataInsightAI.Main")

# Configure Streamlit page options (premium layout)
st.set_page_config(
    page_title="DataInsightAI - Automated Data Cleaning",
    page_icon="🧹",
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
        
        /* Card styling */
        .glass-card {
            background: rgba(255, 255, 255, 0.8);
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #E5E7EB;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
            margin-bottom: 20px;
        }
        
        /* File uploader enhancements */
        [data-testid="stFileUploader"] {
            border: 2px dashed #3B82F6;
            padding: 15px;
            border-radius: 12px;
            background: #F8FAFC;
        }
    </style>
    """,
    unsafe_allow_html=True
)

def create_sample_dataset() -> pd.DataFrame:
    """Generates a dirty sample Sales dataset to showcase cleaning."""
    dates = pd.date_range(start="2025-01-01", periods=50, freq="D").strftime("%Y-%m-%d").tolist()
    data = []
    regions = ["North", "East", "West", "South"]
    for i in range(50):
        data.append({
            "Transaction_Date": dates[i],
            "Product_Category": "Electronics" if i % 2 == 0 else "Office Supplies",
            "Quantity": int(1 + (i % 5)),
            "Sales_Revenue": float(100.0 + (i % 7) * 45.0),
            "Region": regions[i % len(regions)],
            "Satisfaction_Score": float(3.5 + (i % 16) * 0.1)
        })
    df = pd.DataFrame(data)
    
    # Inject anomalies
    # 1. Duplicates
    dup_rows = df.iloc[5:8]
    df = pd.concat([df, dup_rows], ignore_index=True)
    # 2. Missing value
    df.loc[12, "Satisfaction_Score"] = None
    df.loc[25, "Sales_Revenue"] = None
    # 3. Object Date string formats
    df.loc[1, "Transaction_Date"] = "2025/01/02"
    
    return df

def render_sidebar_info():
    """Renders basic sidebar status panel."""
    st.sidebar.markdown(
        """
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="color: #1E3A8A; font-family: 'Outfit', sans-serif; margin-bottom: 0;">DataInsightAI 📊</h2>
            <p style="color: #6B7280; font-size: 0.9rem; margin-top: 5px;">Data Cleaning Agent Active</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.sidebar.markdown("### 📋 System Status")
    st.sidebar.info("✔ Data Cleaning Agent Loaded\n\n✔ Imputation Rules Online\n\n✔ Deduplication Active")
    
    # Show environment check
    if os.getenv("GEMINI_API_KEY"):
        st.sidebar.success("🔑 Gemini API Key Injected (AI recommendations active)")
    else:
        st.sidebar.warning("⚠️ No Gemini API Key found (falling back to rule-based cleaning)")
        
    st.sidebar.markdown(
        """
        <div style="font-size: 0.8rem; text-align: center; color: #9CA3AF; margin-top: 150px;">
            DataInsightAI v1.0.0 (Cleaning)<br>
            Kaggle AI Agents Capstone
        </div>
        """,
        unsafe_allow_html=True
    )

def main():
    """Main execution layout."""
    render_sidebar_info()
    
    st.markdown('<h1 class="main-title">DataInsightAI 🧹</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Automate duplicate removals, fill missing entries, and fix column datatypes using the specialized Data Cleaning Agent.</p>', unsafe_allow_html=True)
    
    # Session state mappings
    if "df_raw" not in st.session_state:
        st.session_state["df_raw"] = None
    if "df_clean" not in st.session_state:
        st.session_state["df_clean"] = None
    if "metadata" not in st.session_state:
        st.session_state["metadata"] = None
    if "active_filename" not in st.session_state:
        st.session_state["active_filename"] = ""

    # Upload card
    st.markdown(
        """
        <div class="glass-card">
            <h3>📂 Dataset Upload & Preprocessing</h3>
            <p>Upload a CSV/Excel file or load our dirty sample dataset. The Cleaning Agent analyzes variables, removes duplicate entries, imputes null elements, and generates a formatted cleaning log.</p>
        </div>
        """, 
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file", 
        type=["csv", "xlsx", "xls"],
        help="Upload raw business spreadsheets."
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        load_sample = st.button("📊 Load Dirty Sample Data", type="secondary", use_container_width=True)

    df_raw = None
    filename = ""

    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df_raw = pd.read_csv(uploaded_file)
            else:
                df_raw = pd.read_excel(uploaded_file)
                
            is_valid, msg = validate_dataframe(df_raw)
            if not is_valid:
                st.error(f"❌ Validation Failed: {msg}")
                df_raw = None
            else:
                filename = uploaded_file.name
        except Exception as e:
            st.error(f"❌ Failed to parse uploaded file: {str(e)}")

    elif load_sample:
        df_raw = create_sample_dataset()
        filename = "dirty_sales_sample.csv"

    # Trigger cleaning pipeline if dataframe is active and needs cleaning
    if df_raw is not None and (st.session_state["active_filename"] != filename):
        with st.spinner("🧹 Invoking Data Cleaning Agent and executing actions..."):
            try:
                # Run the Data Cleaning Agent wrapper
                df_clean, metadata = clean_dataset(df_raw)
                
                # Store in session state
                st.session_state["df_raw"] = df_raw
                st.session_state["df_clean"] = df_clean
                st.session_state["metadata"] = metadata
                st.session_state["active_filename"] = filename
                st.success("🎉 Data cleaning successfully completed!")
            except Exception as clean_ex:
                st.error(f"❌ Error during data cleaning: {str(clean_ex)}")

    # Renders stats and tables if session state contains clean data
    if st.session_state["df_clean"] is not None:
        df_raw_active = st.session_state["df_raw"]
        df_clean_active = st.session_state["df_clean"]
        meta = st.session_state["metadata"]
        
        st.markdown("---")
        st.info(f"📁 Active Dataset: **{st.session_state['active_filename']}** | Method: **{meta.get('cleaning_method')}**")
        
        # 1. Stats Comparison Panels
        st.markdown("### 📈 Quality Comparison")
        
        raw_stats = meta.get("raw_stats", {})
        clean_stats = meta.get("cleaned_stats", {})
        
        col_raw, col_clean = st.columns(2)
        with col_raw:
            st.markdown(
                f"""
                <div style="background-color: #FEF2F2; border: 1px solid #FCA5A5; padding: 15px; border-radius: 8px;">
                    <h5 style="color: #991B1B; margin: 0 0 10px 0;">Original Raw Dataset</h5>
                    <p style="margin: 3px 0; font-size: 0.9rem;"><b>Total Rows:</b> {raw_stats.get('rows')}</p>
                    <p style="margin: 3px 0; font-size: 0.9rem;"><b>Total Columns:</b> {raw_stats.get('columns')}</p>
                    <p style="margin: 3px 0; font-size: 0.9rem;"><b>Duplicate Rows:</b> {raw_stats.get('duplicate_rows')}</p>
                    <p style="margin: 3px 0; font-size: 0.9rem;"><b>Memory Size:</b> {raw_stats.get('memory_usage')}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        with col_clean:
            st.markdown(
                f"""
                <div style="background-color: #ECFDF5; border: 1px solid #6EE7B7; padding: 15px; border-radius: 8px;">
                    <h5 style="color: #065F46; margin: 0 0 10px 0;">Cleaned & Sanitized Dataset</h5>
                    <p style="margin: 3px 0; font-size: 0.9rem;"><b>Total Rows:</b> {clean_stats.get('rows')}</p>
                    <p style="margin: 3px 0; font-size: 0.9rem;"><b>Total Columns:</b> {clean_stats.get('columns')}</p>
                    <p style="margin: 3px 0; font-size: 0.9rem;"><b>Duplicate Rows:</b> {clean_stats.get('duplicate_rows')}</p>
                    <p style="margin: 3px 0; font-size: 0.9rem;"><b>Memory Size:</b> {clean_stats.get('memory_usage')}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        st.markdown(" ")
        
        # Tabs for Previews and Log Reports
        tab_preview, tab_logs, tab_types = st.tabs(["📄 Cleaned Table Preview", "🧹 Cleaning Report Log", "🔎 Detected Column Types"])
        
        with tab_preview:
            st.markdown("#### Cleaned Table View (First 100 rows)")
            st.dataframe(df_clean_active.head(100), use_container_width=True)
            
            # Download cleaned file trigger
            csv_buffer = io.StringIO()
            df_clean_active.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue()
            
            st.download_button(
                label="📥 Download Cleaned Dataset as CSV",
                data=csv_data,
                file_name=f"cleaned_{st.session_state['active_filename']}",
                mime="text/csv",
                use_container_width=True
            )
            
        with tab_logs:
            st.markdown("#### Step-by-Step Data Cleaning Report")
            report_lines = meta.get("cleaning_report", [])
            if report_lines:
                for line in report_lines:
                    st.markdown(f"✅ `{line}`")
            else:
                st.info("No cleaning changes were applied.")
                
        with tab_types:
            st.markdown("#### Structural Data Types Inventory")
            columns_info = clean_stats.get("columns_info", {})
            if columns_info:
                inventory = []
                for col, info in columns_info.items():
                    inventory.append({
                        "Column Name": col,
                        "Data Type": info.get("type"),
                        "Null Count": info.get("missing_count"),
                        "Null Percentage (%)": info.get("missing_percentage"),
                        "Unique Values": info.get("unique_count"),
                        "Sample values": ", ".join(info.get("sample_values", []))
                    })
                st.table(pd.DataFrame(inventory))
            else:
                st.info("No column info parsed.")

if __name__ == "__main__":
    main()
