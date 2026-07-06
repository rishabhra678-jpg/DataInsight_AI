"""Agent UI page coordinator implementing the specialized agent run() interfaces for DataInsightAI."""

import streamlit as st
import pandas as pd
import plotly.express as px

# Import AI Agent interfaces
from agents.data_cleaning import DataCleaningAgent
from agents.analysis import AnalysisAgent
from agents.visualization import VisualizationAgent
from agents.insight import InsightAgent
from agents.chat import ChatAgent
from agents.report import ReportAgent

def check_active_dataset() -> bool:
    """Helper to check if a dataset is loaded.

    Returns:
        True if st.session_state contains a valid DataFrame, False otherwise.
    """
    if st.session_state.get("df") is None:
        st.warning("⚠️ No active dataset. Please upload a dataset in 'Upload & Preview' page to view agent features.")
        return False
    return True


def render_cleaning_placeholder():
    """Renders Data Cleaning Agent dashboard, invoking DataCleaningAgent interface."""
    st.markdown('<h1 class="main-title">🧹 Data Cleaning Agent</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Automate duplicate removals, null imputations, and datatype coercion checkups.</p>', unsafe_allow_html=True)
    
    if not check_active_dataset():
        return
        
    df = st.session_state["df"]
    
    st.markdown(
        """
        <div class="glass-card">
            <span class="agent-badge">🧹 Preprocessing Specialist</span>
            <h3>Data Cleaning Routine Overview</h3>
            <p>The Data Cleaning agent scans dataset fields, detects duplicates, identifies null cells, and executes cleaning operations.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("### 🛠️ Data Cleaning Agent Execution")
    st.markdown("Execute the agent's cleaning routine on the loaded DataFrame:")
    
    run_clean = st.button("🧹 Run Data Cleaning Agent", type="primary")
    
    if run_clean:
        with st.spinner("Invoking DataCleaningAgent.run()..."):
            # Instantiate agent and call run interface
            agent = DataCleaningAgent()
            cleaned_df, metadata = agent.run(df)
            
            st.success("🎉 Data cleaning successfully executed via DataCleaningAgent interface!")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 📝 Cleaning Log Report")
                for log in metadata.get("cleaning_report", []):
                    st.markdown(f"✅ `{log}`")
            with col2:
                st.markdown("#### 📈 Execution Metrics")
                st.metric("Duplicates Dropped", metadata.get("duplicates_removed", 0))
                st.metric("Cleaned Method Used", metadata.get("cleaning_method", "N/A"))
                
            st.markdown("#### Cleaned Table Preview")
            st.dataframe(cleaned_df.head(10), use_container_width=True)
    else:
        st.info("Click 'Run Data Cleaning Agent' to execute the agent pipeline and view cleaning log reports.")


def render_analysis_placeholder():
    """Renders Analysis Agent dashboard, invoking AnalysisAgent interface."""
    st.markdown('<h1 class="main-title">📊 Analysis Agent</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Calculate descriptive summaries, KPI aggregations, data correlations, and anomalies.</p>', unsafe_allow_html=True)
    
    if not check_active_dataset():
        return
        
    df = st.session_state["df"]
    
    st.markdown(
        """
        <div class="glass-card">
            <span class="agent-badge">📊 Metrics Specialist</span>
            <h3>Statistical Analysis Engine</h3>
            <p>The Analysis Agent calculates descriptive statistics, aggregates target KPIs, maps correlation pairs, and runs anomaly checks.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Run Agent
    agent = AnalysisAgent()
    results = agent.run(df, {})
    
    tab_kpis, tab_descriptive, tab_correlations, tab_anomalies = st.tabs([
        "🏆 Key KPIs", 
        "📝 Descriptive Statistics", 
        "🔗 Correlation Pairs", 
        "⚠️ Outliers & Anomalies"
    ])
    
    with tab_kpis:
        st.markdown("### 🏆 Top Business KPIs")
        kpis_list = results.get("kpis", [])
        if kpis_list:
            cols_num = min(len(kpis_list), 4)
            cols = st.columns(cols_num)
            for idx, kpi in enumerate(kpis_list[:4]):
                with cols[idx]:
                    st.metric(label=kpi["kpi_name"], value=f"{kpi['value']:,.2f}")
                    st.caption(kpi["description"])
        else:
            st.info("No business KPIs could be extracted from columns.")
            
    with tab_descriptive:
        st.markdown("### 📝 Descriptive Statistics Overview")
        desc_stats = results.get("descriptive_statistics", {})
        if desc_stats:
            stats_table = []
            for col, stats in desc_stats.items():
                if stats.get("type") == "numeric":
                    stats_table.append({
                        "Column": col,
                        "Type": "Numerical",
                        "Count": stats.get("count"),
                        "Mean": f"{stats.get('mean'):,.2f}",
                        "Median": f"{stats.get('median'):,.2f}",
                        "Std Dev": f"{stats.get('std'):,.2f}",
                        "Min": f"{stats.get('min'):,.2f}",
                        "Max": f"{stats.get('max'):,.2f}",
                    })
                else:
                    stats_table.append({
                        "Column": col,
                        "Type": "Categorical",
                        "Count": stats.get("count"),
                        "Mean": "N/A",
                        "Median": "N/A",
                        "Std Dev": "N/A",
                        "Min": "N/A",
                        "Max": "N/A",
                    })
            st.dataframe(pd.DataFrame(stats_table), use_container_width=True)
        else:
            st.info("No statistics found.")

    with tab_correlations:
        st.markdown("### 🔗 Correlation Matrix Pairs")
        st.markdown("Displays pairs of numerical columns with moderate-to-high correlations (|r| >= 0.4):")
        corr_pairs = results.get("correlation_pairs", [])
        if corr_pairs:
            corr_table = []
            for pair in corr_pairs:
                corr_table.append({
                    "Column A": pair["column_1"],
                    "Column B": pair["column_2"],
                    "Correlation Coefficient": f"{pair['correlation_coefficient']:.3f}"
                })
            st.dataframe(pd.DataFrame(corr_table), use_container_width=True)
        else:
            st.info("No high-value correlation pairs detected in the dataset.")
            
    with tab_anomalies:
        st.markdown("### ⚠️ Statistical Anomalies (Z-Score > 3.0)")
        anoms = results.get("anomalies_detected", {})
        outliers = results.get("outliers_found", {})
        
        has_anomalies = False
        if anoms:
            for col, list_anoms in anoms.items():
                if list_anoms:
                    has_anomalies = True
                    st.markdown(f"#### Column: **{col}**")
                    anom_table = []
                    for an in list_anoms:
                        anom_table.append({
                            "Row Index": an["row_index"],
                            "Value": f"{an['value']:.2f}",
                            "Z-Score": f"{an['z_score']:.2f}",
                            "Deviation (Sigmas)": f"{an['deviation_sigma']:.1f}σ"
                        })
                    st.dataframe(pd.DataFrame(anom_table), use_container_width=True)
                    
        if not has_anomalies:
            st.success("✅ No extreme anomalies (Z-Score > 3.0) detected in the numerical columns.")
            
        if outliers:
            st.markdown("#### Outliers Summary (IQR Method)")
            outliers_table = []
            for col, indices in outliers.items():
                outliers_table.append({
                    "Column Name": col,
                    "Outlier Row Count": len(indices),
                    "Row Indices": str(indices[:10]) + ("..." if len(indices) > 10 else "")
                })
            st.table(pd.DataFrame(outliers_table))


def render_visualization_placeholder():
    """Renders Visualization Agent dashboard, invoking VisualizationAgent interface."""
    st.markdown('<h1 class="main-title">🎨 Visualization Agent</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Propose and render elegant, interactive Plotly data distributions and comparison charts.</p>', unsafe_allow_html=True)
    
    if not check_active_dataset():
        return
        
    df = st.session_state["df"]
    
    st.markdown(
        """
        <div class="glass-card">
            <span class="agent-badge">🎨 Graph Recommender</span>
            <h3>Visual Recommender Overview</h3>
            <p>The Visualization Agent scans variable schemas to recommend and plot appropriate interactive visual graphs.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Instantiate agent and run
    agent = VisualizationAgent()
    proposals = agent.run(df, {})
    
    if proposals:
        st.markdown("### 📊 Propose and Render Interactive Charts")
        st.markdown("The Visualization Agent recommended the following charts based on column profiles:")
        
        # Select chart to render
        chart_options = [f"{p['title']} ({p['chart_type'].replace('_', ' ').title()})" for p in proposals]
        selected_index = st.selectbox("Select Recommended Chart to Plot", range(len(chart_options)), format_func=lambda i: chart_options[i])
        
        selected_proposal = proposals[selected_index]
        chart_type = selected_proposal["chart_type"]
        title = selected_proposal["title"]
        desc = selected_proposal["description"]
        
        st.info(f"💡 **Recommender rationale:** {desc}")
        
        try:
            # Render based on type
            if chart_type == "bar":
                x = selected_proposal["x_col"]
                y = selected_proposal["y_col"]
                plot_df = df.groupby(x)[y].mean().reset_index().head(20)
                fig = px.bar(plot_df, x=x, y=y, title=title, template="plotly_white", color=x)
                
            elif chart_type == "line":
                x = selected_proposal["x_col"]
                y = selected_proposal["y_col"]
                plot_df = df.groupby(x)[y].mean().reset_index()
                fig = px.line(plot_df, x=x, y=y, title=title, template="plotly_white")
                
            elif chart_type == "scatter":
                x = selected_proposal["x_col"]
                y = selected_proposal["y_col"]
                color_col = selected_proposal.get("color_col")
                fig = px.scatter(df, x=x, y=y, title=title, template="plotly_white", color=color_col if color_col in df.columns else None)
                
            elif chart_type == "pie":
                names = selected_proposal["names_col"]
                values = selected_proposal.get("values_col")
                if values and values in df.columns:
                    plot_df = df.groupby(names)[values].sum().reset_index()
                    plot_df.columns = [names, values]
                    fig = px.pie(plot_df, names=names, values=values, title=title, template="plotly_white")
                else:
                    plot_df = df[names].value_counts().reset_index()
                    plot_df.columns = [names, "count"]
                    fig = px.pie(plot_df, names=names, values="count", title=title, template="plotly_white")
                
            elif chart_type == "histogram":
                x = selected_proposal["x_col"]
                fig = px.histogram(df, x=x, title=title, template="plotly_white", marginal="box")
                
            elif chart_type == "box":
                y = selected_proposal["y_col"]
                x = selected_proposal.get("x_col")
                fig = px.box(df, x=x if x in df.columns else None, y=y, title=title, template="plotly_white", color=x if (x and x in df.columns) else None)
                
            elif chart_type == "correlation_matrix":
                cols = selected_proposal["columns"]
                corr_mat = df[cols].corr()
                fig = px.imshow(corr_mat, text_auto=True, title=title, color_continuous_scale="RdBu_r")
                
            else:
                st.warning("Chart type not recognized. Rendering generic line plot.")
                fig = px.line(df.head(100))
                
            fig.update_layout(font_family="Outfit, sans-serif", title_font_color="#1E3A8A")
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Failed to plot selected chart: {str(e)}")
            st.info("Falling back to standard pandas plot.")
            st.line_chart(df.select_dtypes(include="number").head(50))
    else:
        st.info("No charts could be recommended from columns shape.")


def render_insights_placeholder():
    """Renders Business Insights Agent dashboard, invoking InsightAgent interface."""
    st.markdown('<h1 class="main-title">💡 Business Insights Agent</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Extract deep qualitative findings, explain trends, and outline strategic business recommendations.</p>', unsafe_allow_html=True)
    
    if not check_active_dataset():
        return
        
    df = st.session_state["df"]
    
    st.markdown(
        """
        <div class="glass-card">
            <span class="agent-badge">💡 Strategic Decisions</span>
            <h3>Business Recommendations Overview</h3>
            <p>The Business Insight Agent translates raw aggregates and Z-score anomalies into strategic decisions, highlighting risks and growth opportunities.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # 1. Run AnalysisAgent to get metrics state
    with st.spinner("Analyzing statistics..."):
        analysis_agent = AnalysisAgent()
        analysis_results = analysis_agent.run(df, {})
        
    # 2. Run InsightAgent with the analysis results
    with st.spinner("Compiling strategic business insights..."):
        insight_agent = InsightAgent()
        insights = insight_agent.run(df, analysis_results)
        
    if insights:
        st.markdown("### 📄 Business Insights & Strategic Action Items")
        st.markdown("Based on standard deviations, correlations, and KPI values, the agent compiled the following findings:")
        
        col1, col2 = st.columns(2)
        for idx, item in enumerate(insights):
            col_target = col1 if idx % 2 == 0 else col2
            
            ins_type = item.get("type", "Opportunity")
            if ins_type == "Executive Summary":
                bg = "#F9FAFB"
                border = "#6B7280"
                color = "#374151"
            elif ins_type == "Trend/Anomaly Explanation":
                bg = "#FFFBEB"
                border = "#F59E0B"
                color = "#B45309"
            elif ins_type == "Business Risk":
                bg = "#FEF2F2"
                border = "#EF4444"
                color = "#991B1B"
            elif ins_type == "Opportunity":
                bg = "#ECFDF5"
                border = "#10B981"
                color = "#065F46"
            else:  # Actionable Recommendation
                bg = "#EFF6FF"
                border = "#3B82F6"
                color = "#1E3A8A"
                
            with col_target:
                st.markdown(
                    f"""
                    <div style="background-color: {bg}; border-left: 5px solid {border}; padding: 15px; border-radius: 6px; margin-bottom: 15px; min-height: 150px;">
                        <h4 style="margin: 0; color: {color}; font-size: 1rem; font-family: 'Outfit', sans-serif;">{item.get('title')}</h4>
                        <span style="font-size: 0.70rem; color: #6B7280; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;">{ins_type}</span>
                        <p style="margin: 8px 0 0 0; font-size: 0.85rem; color: #374151; line-height: 1.45;">
                            {item.get('content')}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
    else:
        st.info("No insights compiled by the agent.")


def render_chat_placeholder():
    """Renders Chat with Data dashboard, invoking ChatAgent interface."""
    st.markdown('<h1 class="main-title">💬 Chat with Data</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Ask natural language questions about columns, records, or summaries.</p>', unsafe_allow_html=True)
    
    if not check_active_dataset():
        return
        
    df = st.session_state["df"]
    
    st.markdown(
        """
        <div class="glass-card">
            <span class="agent-badge">💬 Dialogue QA</span>
            <h3>Interactive Natural Language Interface</h3>
            <p>Query details directly about the dataset. Type a question below to trigger the ChatAgent.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Initialize message log
    if "mock_chat_history" not in st.session_state:
        st.session_state["mock_chat_history"] = [
            {"role": "assistant", "content": "Hello! I am the ChatAgent. Ask me anything about the columns or data counts."}
        ]
        
    # Clear history button
    col_chat, col_clear = st.columns([6, 1.5])
    with col_clear:
        if st.button("🧹 Clear Chat", type="secondary", use_container_width=True):
            st.session_state["mock_chat_history"] = [
                {"role": "assistant", "content": "Hello! I am the ChatAgent. Ask me anything about the columns or data counts."}
            ]
            st.rerun()
            
    st.markdown("---")
        
    # Render logs
    for msg in st.session_state["mock_chat_history"]:
        st.chat_message(msg["role"]).markdown(msg["content"])
        
    # User Input
    user_query = st.chat_input("Type your question here (e.g. 'How many rows are in the table?')")
    if user_query:
        # Append user message
        st.session_state["mock_chat_history"].append({"role": "user", "content": user_query})
        
        # Clean history context to pass to agent
        clean_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state["mock_chat_history"][:-1]
        ]
        
        # Instantiate ChatAgent and get reply
        agent = ChatAgent()
        reply = agent.run(user_query, df, clean_history)
        
        # Append assistant reply
        st.session_state["mock_chat_history"].append({"role": "assistant", "content": reply})
        st.rerun()


def render_report_placeholder():
    """Renders Report Exporter dashboard, invoking ReportAgent interface."""
    st.markdown('<h1 class="main-title">📄 Report Generation</h1>', unsafe_allow_html=True)
    st.markdown('<p class="main-subtitle">Compile and download a professional, print-ready ReportLab PDF report.</p>', unsafe_allow_html=True)
    
    if not check_active_dataset():
        return
        
    df = st.session_state["df"]
    
    st.markdown(
        """
        <div class="glass-card">
            <span class="agent-badge">📄 Document Exporter</span>
            <h3>Executive Business Report Exporter</h3>
            <p>Compile cleansing summaries, KPIs, and business recommendations into printable PDF reports using ReportLab.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    st.markdown("### 📄 PDF Report Compilation")
    st.markdown("Compile a print-ready PDF executive summary based on the active dataset's variables:")
    
    compile_btn = st.button("🔧 Compile Executive PDF Report", type="primary")
    
    if compile_btn:
        # 1. Run DataCleaningAgent to get cleaning log details
        with st.spinner("1. Triggering Data Cleaning Agent..."):
            cleaning_agent = DataCleaningAgent()
            cleaned_df, cleaning_meta = cleaning_agent.run(df)
            
        # 2. Run AnalysisAgent to get metrics aggregates
        with st.spinner("2. Triggering Analysis Agent..."):
            analysis_agent = AnalysisAgent()
            analysis_results = analysis_agent.run(cleaned_df, {})
            
        # 3. Run InsightAgent with the aggregates
        with st.spinner("3. Triggering Insight Agent..."):
            insight_agent = InsightAgent()
            insights = insight_agent.run(cleaned_df, analysis_results)
            
        # 4. Compile PDF Document via ReportAgent
        with st.spinner("4. Compiling document headers, layout tables, vector charts, and warnings..."):
            report_agent = ReportAgent()
            pdf_path = report_agent.run(cleaned_df, cleaning_meta, analysis_results, insights)
            
            try:
                with open(pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                    
                st.success("🎉 PDF Executive Report compiled successfully!")
                
                st.download_button(
                    label="📥 Download Executive PDF Report",
                    data=pdf_bytes,
                    file_name="executive_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True
                )
                st.caption(f"Compiled document size: {len(pdf_bytes) / 1024:.2f} KB | Registered path: `{pdf_path}`")
            except Exception as e:
                st.error(f"Failed to read compiled report file. Details: {e}")
