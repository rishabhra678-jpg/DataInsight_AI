"""Home page component for DataInsightAI dashboard (Phase 1)."""

import streamlit as st

def render_home():
    """Renders the Home page overview containing project descriptions and agent roles."""
    st.markdown('<h1 class="main-title">DataInsightAI 📊</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Intelligent multi-agent business intelligence system for automated data analysis, visualization, and decision support.</p>', unsafe_allow_html=True)
    
    st.markdown(
        """
        <div class="glass-card" style="background: linear-gradient(135deg, #EFF6FF, #DBEAFE); border-left: 6px solid #1E3A8A;">
            <h3 style="color: #1E3A8A; margin-top: 0;">🚀 System Overview</h3>
            <p style="font-size: 1.05rem; line-height: 1.6; color: #1F2937;">
                DataInsightAI automates the entire analytical lifecycle of raw business datasets using a network of specialized 
                collaborating AI Agents. Instead of a single monolithic model, our system divides work among cognitive specialists 
                that sanitize anomalies, build statistical metrics, recommend visual structures, extract business actions, 
                and compile reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("### 🤖 Collaborative AI Agent Network")
    st.markdown("DataInsightAI leverages 8 cooperative components:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(
            """
            <div class="glass-card">
                <span class="agent-badge">🧭 Coordinator</span>
                <h4 style="margin: 0 0 8px 0; color: #1E3A8A;">1. Orchestrator Agent</h4>
                <p style="margin: 0; font-size: 0.9rem; color: #4B5563; line-height: 1.4;">
                    Coordinates the execution sequence, manages the pipeline execution state, passes information between agents, 
                    and retains the global shared context.
                </p>
            </div>
            
            <div class="glass-card">
                <span class="agent-badge">🧹 Preprocessing</span>
                <h4 style="margin: 0 0 8px 0; color: #1E3A8A;">2. Data Cleaning Agent</h4>
                <p style="margin: 0; font-size: 0.9rem; color: #4B5563; line-height: 1.4;">
                    Scans columns for null values, deletes duplicates, handles incorrect schemas, and logs a comprehensive data cleaning report.
                </p>
            </div>
            
            <div class="glass-card">
                <span class="agent-badge">🔍 Metadata Inferences</span>
                <h4 style="margin: 0 0 8px 0; color: #1E3A8A;">3. Dataset Understanding Agent</h4>
                <p style="margin: 0; font-size: 0.9rem; color: #4B5563; line-height: 1.4;">
                    Builds semantic descriptions, identifies column categories, infers the target industry domain, and suggests direction for analysis.
                </p>
            </div>
            
            <div class="glass-card">
                <span class="agent-badge">📊 Calculation Engine</span>
                <h4 style="margin: 0 0 8px 0; color: #1E3A8A;">4. Analysis Agent</h4>
                <p style="margin: 0; font-size: 0.9rem; color: #4B5563; line-height: 1.4;">
                    Formulates aggregates, filters column indicators, handles descriptive statistical metrics, and identifies key correlations and KPIs.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    with col2:
        st.markdown(
            """
            <div class="glass-card">
                <span class="agent-badge">🎨 Graph Recommender</span>
                <h4 style="margin: 0 0 8px 0; color: #1E3A8A;">5. Visualization Agent</h4>
                <p style="margin: 0; font-size: 0.9rem; color: #4B5563; line-height: 1.4;">
                    Recommends suitable charts (bar, line, scatter, box) based on datatype schemas, coordinates Plotly layouts, and saves figures.
                </p>
            </div>
            
            <div class="glass-card">
                <span class="agent-badge">💡 Strategic Decisions</span>
                <h4 style="margin: 0 0 8px 0; color: #1E3A8A;">6. Business Insights Agent</h4>
                <p style="margin: 0; font-size: 0.9rem; color: #4B5563; line-height: 1.4;">
                    Translates numerical metrics and aggregates into business prose, highlights anomalies, and recommends strategic action items.
                </p>
            </div>
            
            <div class="glass-card">
                <span class="agent-badge">💬 Natural Dialogue</span>
                <h4 style="margin: 0 0 8px 0; color: #1E3A8A;">7. Chat Agent</h4>
                <p style="margin: 0; font-size: 0.9rem; color: #4B5563; line-height: 1.4;">
                    Provides a conversational assistant loop allowing users to query, slice, and filter datasets using free-form natural language text.
                </p>
            </div>
            
            <div class="glass-card">
                <span class="agent-badge">📄 Document Compiler</span>
                <h4 style="margin: 0 0 8px 0; color: #1E3A8A;">8. Report Agent</h4>
                <p style="margin: 0; font-size: 0.9rem; color: #4B5563; line-height: 1.4;">
                    Synthesizes executive briefs, compiles tables/figures, and constructs professional, printable ReportLab PDF reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
