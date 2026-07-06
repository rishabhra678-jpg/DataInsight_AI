"""Data preview and structure inventory component for DataInsightAI (Phase 1)."""

import streamlit as st
import pandas as pd

def render_preview(df: pd.DataFrame):
    """Renders Phase 1 dataset preview, dimensions, and column data types.

    Args:
        df: The uploaded pandas DataFrame.
    """
    st.markdown("## 📊 Dataset Structure & Inventory")
    
    # Calculate basic dimensions
    rows, cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    
    # Memory estimation
    mem_bytes = df.memory_usage(deep=True).sum()
    if mem_bytes < 1024 * 1024:
        memory_usage = f"{mem_bytes / 1024:.2f} KB"
    else:
        memory_usage = f"{mem_bytes / (1024 * 1024):.2f} MB"

    # Display Dimensions in visual cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""
            <div style="background-color: #EFF6FF; border: 1px solid #BFDBFE; padding: 15px; border-radius: 8px; text-align: center; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">
                <h5 style="color: #1E3A8A; margin: 0; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">Total Rows</h5>
                <p style="margin: 8px 0 0 0; font-size: 2rem; font-weight: 700; color: #1E3A8A; font-family: 'Outfit', sans-serif;">{rows}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col2:
        st.markdown(
            f"""
            <div style="background-color: #ECFDF5; border: 1px solid #A7F3D0; padding: 15px; border-radius: 8px; text-align: center; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">
                <h5 style="color: #065F46; margin: 0; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">Total Columns</h5>
                <p style="margin: 8px 0 0 0; font-size: 2rem; font-weight: 700; color: #065F46; font-family: 'Outfit', sans-serif;">{cols}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col3:
        st.markdown(
            f"""
            <div style="background-color: #FFFBEB; border: 1px solid #FDE68A; padding: 15px; border-radius: 8px; text-align: center; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">
                <h5 style="color: #B45309; margin: 0; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">Duplicate Rows</h5>
                <p style="margin: 8px 0 0 0; font-size: 2rem; font-weight: 700; color: #B45309; font-family: 'Outfit', sans-serif;">{duplicate_rows}</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with col4:
        st.markdown(
            f"""
            <div style="background-color: #F9FAFB; border: 1px solid #E5E7EB; padding: 15px; border-radius: 8px; text-align: center; box-shadow: 0 1px 2px rgba(0,0,0,0.05);">
                <h5 style="color: #374151; margin: 0; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">Memory Footprint</h5>
                <p style="margin: 8px 0 0 0; font-size: 2rem; font-weight: 700; color: #374151; font-family: 'Outfit', sans-serif;">{memory_usage}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(" ")
    
    # Preview Table & Column Inventory Tabs
    tab_data, tab_columns = st.tabs(["📄 Dataset Table View", "🔎 Column Types & Statistics"])
    
    with tab_data:
        st.markdown("### Interactive Dataset Preview")
        st.dataframe(df.head(100), use_container_width=True)
        st.caption(f"Showing the first 100 rows of {rows} total records.")
        
    with tab_columns:
        st.markdown("### Detected Column Inventory & Type Check")
        st.markdown("The system resolved the following properties per column name:")
        
        column_analysis = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            null_count = int(df[col].isnull().sum())
            non_null_count = rows - null_count
            unique_count = int(df[col].nunique(dropna=True))
            sample = df[col].dropna().head(1).tolist()
            sample_val = str(sample[0]) if sample else "N/A"
            
            column_analysis.append({
                "Column Name": col,
                "Data Type": dtype,
                "Non-Null Count": non_null_count,
                "Null Count": null_count,
                "Unique Values": unique_count,
                "Sample Entry": sample_val
            })
            
        st.table(pd.DataFrame(column_analysis))
