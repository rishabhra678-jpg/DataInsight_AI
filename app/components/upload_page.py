"""Upload and preview page component for DataInsightAI (Phase 1)."""

import streamlit as st
import pandas as pd
import logging
from tools.data_processor import read_data, validate_dataframe, get_basic_stats
from agents.understanding import DatasetUnderstandingAgent

logger = logging.getLogger("DataInsightAI.UploadPage")

def create_sample_dataset() -> pd.DataFrame:
    """Generates a sample Sales dataset to populate stats and preview."""
    dates = pd.date_range(start="2025-01-01", periods=50, freq="D").strftime("%Y-%m-%d").tolist()
    data = []
    regions = ["North", "East", "West", "South"]
    for i in range(50):
        data.append({
            "Transaction_ID": f"TXN-{1000 + i}",
            "Date": dates[i],
            "Category": "Electronics" if i % 2 == 0 else "Furniture",
            "Units_Sold": int(1 + (i % 6)),
            "Revenue": float(120.0 + (i % 5) * 80.0),
            "Region": regions[i % len(regions)],
            "Satisfied": True if i % 3 != 0 else False
        })
    df = pd.DataFrame(data)
    
    # Inject some duplicates and missing values for realism
    dup_row = df.iloc[5:6]
    df = pd.concat([df, dup_row], ignore_index=True)
    df.loc[12, "Revenue"] = None
    
    return df


def render_upload():
    """Renders the file upload widget, validation logs, and statistics tables."""
    st.markdown('<h1 class="main-title">📂 Upload & Preview</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Load CSV/Excel files to validate, preview structures, and check dimensions.</p>', unsafe_allow_html=True)
    
    st.markdown(
        """
        <div class="glass-card">
            <h3>Dataset Upload Panel</h3>
            <p>Upload a file to get started. The system validates formatting and parses columns.</p>
        </div>
        """, 
        unsafe_allow_html=True
    )
    
    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Supports .csv, .xlsx, .xls spreadsheet tables."
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        load_sample = st.button("📊 Load Sample Data Table", type="secondary", use_container_width=True)
        
    df_raw = None
    filename = ""
    
    if uploaded_file is not None:
        try:
            # 1. Validate file extension
            allowed_extensions = (".csv", ".xlsx", ".xls")
            if not uploaded_file.name.lower().endswith(allowed_extensions):
                st.error("❌ Invalid file type. Only CSV and Excel (.xlsx, .xls) files are supported.")
                st.session_state["df"] = None
                return

            # 2. Validate file size (e.g. max 50MB)
            MAX_FILE_SIZE_MB = 50.0
            file_size_mb = uploaded_file.size / (1024 * 1024)
            if file_size_mb > MAX_FILE_SIZE_MB:
                st.error(f"❌ File size exceeds the {MAX_FILE_SIZE_MB}MB limit (Uploaded size: {file_size_mb:.2f}MB).")
                st.session_state["df"] = None
                return

            # 3. Parse data
            if uploaded_file.name.endswith(".csv"):
                df_raw = pd.read_csv(uploaded_file)
            else:
                df_raw = pd.read_excel(uploaded_file)
                
            # Validate structure
            is_valid, msg = validate_dataframe(df_raw)
            if is_valid:
                st.session_state["df"] = df_raw
                st.session_state["filename"] = uploaded_file.name

                st.success(f"🎉 '{uploaded_file.name}' successfully parsed and validated!")
            else:
                st.session_state["df"] = None
                st.session_state["filename"] = ""
                st.error(f"❌ Validation Failed: {msg}")
        except Exception as e:
            st.session_state["df"] = None
            st.session_state["filename"] = ""
            st.error(f"❌ Parsing Error: Failed to read dataset. Details: {str(e)}")
            
    elif load_sample:
        df_raw = create_sample_dataset()
        st.session_state["df"] = df_raw
        st.session_state["filename"] = "sample_dataset.csv"
        st.success("🎉 Loaded mock Sales sample dataset successfully!")
        
    # Render preview metrics and columns
    df_active = st.session_state["df"]
    if df_active is not None:
        st.markdown("---")
        
        # Invoke Dataset Understanding Agent
        if "understanding_results" not in st.session_state or st.session_state.get("understanding_filename") != st.session_state["filename"]:
            with st.spinner("🔍 Scanning dataset variables and inferring business domain context..."):
                agent = DatasetUnderstandingAgent()
                st.session_state["understanding_results"] = agent.run(df_active)
                st.session_state["understanding_filename"] = st.session_state["filename"]
                
        results = st.session_state["understanding_results"]
        json_data = results["json_data"]
        
        # Display Domain Executive Banner Card
        domain = json_data.get("inferred_domain", "General Analytics")
        summary = json_data.get("natural_language_summary", "")
        dataset_title = json_data.get("dataset_name", "Dataset Profile")
        
        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #EFF6FF, #DBEAFE); border-left: 6px solid #1E3A8A; padding: 18px; border-radius: 8px; margin-bottom: 20px;">
                <h4 style="margin: 0; color: #1E3A8A; font-family: 'Outfit', sans-serif; font-size: 1.25rem;">📄 {dataset_title} (Domain Inferred: {domain})</h4>
                <p style="margin: 8px 0 0 0; color: #1F2937; font-size: 0.95rem; line-height: 1.55;">{summary}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Display Suggested Analyses
        st.markdown("### 💡 Recommended Analytical Directions")
        for idx, analysis in enumerate(json_data.get("suggested_analyses", []), 1):
            st.markdown(f"**{idx}.** {analysis}")
            
        st.markdown(" ")
        
        # 1. Stats Calculation
        rows, cols = df_active.shape
        duplicate_rows = int(df_active.duplicated().sum())
        
        mem_bytes = df_active.memory_usage(deep=True).sum()
        if mem_bytes < 1024 * 1024:
            memory_usage = f"{mem_bytes / 1024:.2f} KB"
        else:
            memory_usage = f"{mem_bytes / (1024 * 1024):.2f} MB"
            
        # Display Dimensions in cards
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.markdown(
                f"""
                <div style="background-color: #EFF6FF; border: 1px solid #BFDBFE; padding: 15px; border-radius: 8px; text-align: center;">
                    <h5 style="color: #1E3A8A; margin: 0; font-size: 0.85rem; font-weight: 600; text-transform: uppercase;">Total Rows</h5>
                    <p style="margin: 8px 0 0 0; font-size: 1.8rem; font-weight: 700; color: #1E3A8A; font-family: 'Outfit', sans-serif;">{rows}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        with m_col2:
            st.markdown(
                f"""
                <div style="background-color: #ECFDF5; border: 1px solid #A7F3D0; padding: 15px; border-radius: 8px; text-align: center;">
                    <h5 style="color: #065F46; margin: 0; font-size: 0.85rem; font-weight: 600; text-transform: uppercase;">Total Columns</h5>
                    <p style="margin: 8px 0 0 0; font-size: 1.8rem; font-weight: 700; color: #065F46; font-family: 'Outfit', sans-serif;">{cols}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        with m_col3:
            st.markdown(
                f"""
                <div style="background-color: #FFFBEB; border: 1px solid #FDE68A; padding: 15px; border-radius: 8px; text-align: center;">
                    <h5 style="color: #B45309; margin: 0; font-size: 0.85rem; font-weight: 600; text-transform: uppercase;">Duplicate Rows</h5>
                    <p style="margin: 8px 0 0 0; font-size: 1.8rem; font-weight: 700; color: #B45309; font-family: 'Outfit', sans-serif;">{duplicate_rows}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        with m_col4:
            st.markdown(
                f"""
                <div style="background-color: #F9FAFB; border: 1px solid #E5E7EB; padding: 15px; border-radius: 8px; text-align: center;">
                    <h5 style="color: #374151; margin: 0; font-size: 0.85rem; font-weight: 600; text-transform: uppercase;">Memory Footprint</h5>
                    <p style="margin: 8px 0 0 0; font-size: 1.8rem; font-weight: 700; color: #374151; font-family: 'Outfit', sans-serif;">{memory_usage}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
        st.markdown(" ")
        
        tab_table, tab_info = st.tabs(["📄 Dataset Table View", "🔎 Column Types & Statistics"])
        
        with tab_table:
            st.markdown("### Interactive Dataset Preview")
            st.dataframe(df_active.head(10), use_container_width=True)
            st.caption(f"Showing the first 10 rows of {rows} total records.")
            
        with tab_info:
            st.markdown("### Detected Column Inventory & Type Check")
            st.markdown("The system scanned and classified the following structural parameters per column:")
            
            column_analysis = []
            for col in df_active.columns:
                dtype = str(df_active[col].dtype)
                null_count = int(df_active[col].isnull().sum())
                non_null_count = rows - null_count
                unique_count = int(df_active[col].nunique(dropna=True))
                sample = df_active[col].dropna().head(1).tolist()
                sample_val = str(sample[0]) if sample else "N/A"
                
                # Fetch details from understanding agent
                col_meta = json_data.get("metadata_summary", {}).get(col, {})
                ai_type = col_meta.get("detected_type", "Categorical")
                ai_desc = col_meta.get("description", "Column attribute.")
                
                column_analysis.append({
                    "Column Name": col,
                    "Data Type (Pandas)": dtype,
                    "Classified Type (AI)": ai_type,
                    "Non-Null Count": non_null_count,
                    "Null Count": null_count,
                    "Unique Values": unique_count,
                    "Role Description": ai_desc
                })
                
            st.table(pd.DataFrame(column_analysis))
            
    else:
        st.info("Please upload a file or click 'Load Sample Data Table' to view dataset structure.")
