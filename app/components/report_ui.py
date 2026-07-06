"""Insights and PDF download component for the DataInsightAI Streamlit dashboard."""

import os
import streamlit as st
import logging
from typing import Any, List
from tools.pdf_generator import generate_pdf_report

logger = logging.getLogger("DataInsightAI.ReportUI")

def render_report_ui(state: Any, chart_image_paths: List[str]):
    """Renders the business insights lists and PDF report compiler control.

    Args:
        state: Active OrchestratorState.
        chart_image_paths: List of file paths to generated static charts.
    """
    st.markdown("## 💡 Business Insights & Actionable Strategies")
    
    # 1. Display Insights
    if state.insights and state.insights.insights:
        for idx, insight in enumerate(state.insights.insights, 1):
            st.markdown(
                f"""
                <div style="background-color: #F9FAFB; border-left: 5px solid #3B82F6; padding: 15px; border-radius: 6px; margin-bottom: 15px; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
                    <h4 style="margin: 0; color: #1E3A8A; font-size: 1.1rem;">{idx}. {insight.title}</h4>
                    <p style="margin: 8px 0 0 0; color: #374151; font-size: 0.95rem; line-height: 1.5;">{insight.content}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info("No business insights generated yet.")
        
    st.markdown(" ")
    st.markdown("---")
    st.markdown("### 📄 Professional Business PDF Report")
    st.markdown(
        """
        Compile and download a print-ready executive PDF report summarizing the dataset parameters, 
        preprocessing operations, descriptive KPIs, distribution charts, and AI strategic recommendations.
        """
    )
    
    # Set default output file path
    pdf_filename = f"DataInsightAI_Report_{state.metadata.dataset_name if state.metadata else 'Analysis'}.pdf"
    pdf_path = os.path.join("reports", pdf_filename)
    
    # PDF Compilation Button
    if st.button("🔧 Compile Executive PDF Report", type="primary"):
        with st.spinner("Compiling PDF report and formatting ReportLab canvas..."):
            try:
                # Prepare insights for PDF Generator (convert Pydantic models to dicts)
                insights_dict_list = [
                    {"title": ins.title, "content": ins.content} 
                    for ins in state.insights.insights
                ] if state.insights else []
                
                # Fetch composition prose
                title_prose = state.report_composition.report_title if state.report_composition else f"Data Analysis Report: {state.dataset_name}"
                
                # Generate PDF using tools/pdf_generator
                compiled_path = generate_pdf_report(
                    output_path=pdf_path,
                    title=title_prose,
                    dataset_name=state.dataset_name,
                    metadata_summary=state.clean_stats,
                    cleaning_summary=state.cleaning_logs,
                    kpis=state.computed_kpis,
                    insights=insights_dict_list,
                    chart_image_paths=chart_image_paths
                )
                
                state.pdf_report_path = compiled_path
                st.success("🎉 PDF Report compiled successfully!")
                
            except Exception as e:
                logger.error(f"Failed to generate PDF: {e}")
                st.error(f"Failed to compile PDF: {str(e)}")
                
    # If PDF has been successfully generated, show download button
    if state.pdf_report_path and os.path.exists(state.pdf_report_path):
        try:
            with open(state.pdf_report_path, "rb") as f:
                pdf_data = f.read()
                
            st.download_button(
                label="📥 Download PDF Report",
                data=pdf_data,
                file_name=pdf_filename,
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as read_ex:
            st.error(f"Error reading generated PDF file: {str(read_ex)}")
