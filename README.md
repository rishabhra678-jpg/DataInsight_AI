# DataInsight_AI
An intelligent multi-agent AI system for automated data analysis, visualization, and business decision support from CSV and Excel datasets.
<div align="center">
  <!-- PLACEHOLDER: ![DataInsightAI Banner](docs/banner.png)
  <img src="docs/banner.png" alt="DataInsightAI Banner" width="100%">
  
  <h1>📊 DataInsightAI</h1>
  <p><strong>An autonomous AI Business Analyst that transforms raw datasets into actionable insights.</strong></p>

  <!-- Badges -->
  <a href="https://streamlit.io"><img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white" alt="Streamlit"></a>
  <a href="https://pandas.pydata.org/"><img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"></a>
  <a href="https://deepmind.google/technologies/gemini/"><img src="https://img.shields.io/badge/Gemini_API-8E75B2?style=for-the-badge&logo=googlebard&logoColor=white" alt="Gemini"></a>
  <br>
  <em>Built for the Kaggle AI Agents: Intensive Vibe Coding Capstone</em>
</div>

<br>

## 📋 Overview

**DataInsightAI** bridges the gap between raw data and business strategy. By uploading a standard CSV or Excel file, this autonomous agent handles the heavy lifting of data cleaning, exploratory data analysis (EDA), and natural language Q&A. Powered by Google's Gemini API, it not only visualizes trends but explains *why* they matter to a business.

## ✨ Features

- **Automated Data Processing:** Instantly handles missing values, standardizes formats, and cleans messy datasets upon upload.
- **Interactive EDA Dashboard:** Dynamic, drill-down visualizations powered by Plotly.
- **AI-Powered Insights:** Passes statistical summaries to Gemini to generate plain-English business strategies.
- **Natural Language Q&A:** Chat directly with your data. Ask questions like, *"What caused the sales dip in Q3?"* and get data-backed answers.
- **One-Click Export:** Generate comprehensive, boardroom-ready PDF reports via ReportLab.

## 🏗️ System Workflow

The following architecture demonstrates how data flows from user input to the final generated insights:

```mermaid
graph TD
    %% Define Styles
    classDef input fill:#2b303b,stroke:#a3be8c,stroke-width:2px,color:#fff;
    classDef process fill:#343d46,stroke:#ebcb8b,stroke-width:2px,color:#fff;
    classDef ai fill:#4f5b66,stroke:#b48ead,stroke-width:2px,color:#fff;
    classDef output fill:#2b303b,stroke:#8fa1b3,stroke-width:2px,color:#fff;

    A[📄 Raw CSV/Excel Upload]:::input --> B(🧹 Pandas Cleaning Engine):::process
    
    B --> C{Data Splitter}:::process
    
    C -->|Statistical Summaries| D[🧠 Gemini API Agent]:::ai
    C -->|Structured Data| E[📈 Plotly Visualization Engine]:::process
    
    D -->|Contextual Insights| F(💬 Chat Interface Q&A):::output
    D -->|Business Logic| G[📊 Streamlit Dashboard]:::output
    E --> G
    
    G --> H[📑 Automated PDF Report]:::output
