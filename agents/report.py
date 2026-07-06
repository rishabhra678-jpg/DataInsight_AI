"""Report Agent implementation for DataInsightAI.

Compiles executive business PDF reports using ReportLab Flowables, including Cover metadata,
statistics tables, clean logging summaries, vector charts, and strategic decisions cards.
"""

import os
import logging
import pandas as pd
from typing import Dict, Any, List
from datetime import datetime

# ReportLab core modules
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import letter
from reportlab.lib.colors import HexColor

# ReportLab vector shape modules
from reportlab.graphics.shapes import Drawing, String, Rect
from reportlab.graphics.charts.barcharts import VerticalBarChart

from agents.base_agent import BaseAgent

logger = logging.getLogger("DataInsightAI.ReportAgent")

class ReportAgent(BaseAgent):
    """Specialized AI Agent that compiles publication-quality business PDF reports."""

    def __init__(self) -> None:
        """Initialize the Report Agent."""
        super().__init__()

    def _create_bar_chart(self, df: pd.DataFrame) -> Drawing:
        """Draws a clean, inline vector bar chart for the first numerical variable."""
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not numeric_cols:
            d = Drawing(450, 50)
            d.add(String(225, 20, "No numeric variables available for bar chart visual.", textAnchor='middle', fontName='Helvetica-Oblique', fontSize=9))
            return d
            
        col = numeric_cols[0]
        # Get head 5 values safely, filling missing
        y_values = df[col].head(5).fillna(0).tolist()
        x_labels = [f"Rec {i+1}" for i in range(len(y_values))]
        
        d = Drawing(450, 180)
        chart = VerticalBarChart()
        chart.x = 45
        chart.y = 25
        chart.height = 120
        chart.width = 380
        chart.data = [y_values]
        chart.categoryAxis.categoryNames = x_labels
        chart.categoryAxis.labels.boxAnchor = 'ne'
        chart.categoryAxis.labels.dx = 8
        chart.categoryAxis.labels.dy = -2
        chart.categoryAxis.labels.fontName = 'Helvetica'
        chart.categoryAxis.labels.fontSize = 8
        chart.bars[0].fillColor = HexColor("#1E3A8A")
        
        # Scale chart boundaries safely
        val_max = max(y_values) if y_values else 0
        if val_max > 0:
            chart.valueAxis.valueMin = 0
            chart.valueAxis.valueMax = val_max * 1.15
            chart.valueAxis.valueStep = val_max / 4.0
        else:
            chart.valueAxis.valueMin = 0
            chart.valueAxis.valueMax = 100
            chart.valueAxis.valueStep = 25
            
        d.add(chart)
        # Add Title label to vector canvas
        d.add(String(225, 160, f"Spread Analysis: First 5 Records of '{col}'", textAnchor='middle', fontName='Helvetica-Bold', fontSize=10, fillColor=HexColor("#1E3A8A")))
        return d

    def run(
        self, 
        df: pd.DataFrame, 
        cleaning_report: Dict[str, Any], 
        analysis_results: Dict[str, Any], 
        insights: List[Dict[str, Any]]
    ) -> str:
        """Generates a professional executive PDF report containing charts, KPIs, and decisions.

        Args:
            df: Cleaned pandas DataFrame.
            cleaning_report: Data cleaning report logs metadata.
            analysis_results: KPI aggregates and correlations.
            insights: Actionable strategic business insights.

        Returns:
            str: Absolute or relative path to the compiled PDF file.
        """
        self.logger.info("Starting executive PDF report compilation...")
        
        # 1. Setup output folders and document properties
        pdf_dir = "reports"
        os.makedirs(pdf_dir, exist_ok=True)
        pdf_path = os.path.join(pdf_dir, "executive_report.pdf")
        
        # Page size margins (0.75 in = 54 points)
        doc = SimpleDocTemplate(
            pdf_path, 
            pagesize=letter,
            rightMargin=54, 
            leftMargin=54, 
            topMargin=54, 
            bottomMargin=54
        )
        
        # 2. Configure Typography Stylesheet
        styles = getSampleStyleSheet()
        
        # Colors
        c_primary = HexColor("#1E3A8A")   # Navy Blue
        c_secondary = HexColor("#3B82F6") # Soft Blue
        c_text = HexColor("#1F2937")      # Charcoal Grey
        
        # Custom Paragraph styles
        title_style = ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            textColor=c_primary,
            alignment=1, # Center
            spaceAfter=15
        )
        
        subtitle_style = ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=16,
            textColor=HexColor("#4B5563"),
            alignment=1,
            spaceAfter=30
        )
        
        section_style = ParagraphStyle(
            name="ReportSection",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=c_primary,
            spaceBefore=18,
            spaceAfter=10,
            keepWithNext=True
        )
        
        body_style = ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=c_text,
            spaceAfter=8
        )
        
        bullet_style = ParagraphStyle(
            name="ReportBullet",
            parent=styles["Bullet"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=c_text,
            leftIndent=15,
            firstLineIndent=-10,
            spaceAfter=4
        )
        
        # Alert box text styles
        alert_title_style = ParagraphStyle(
            name="AlertTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=14,
            textColor=c_primary,
            spaceAfter=3
        )
        
        alert_body_style = ParagraphStyle(
            name="AlertBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=c_text
        )

        flowables: List[Any] = []
        
        # 3. Add Cover / Header Title Section
        flowables.append(Spacer(1, 15))
        flowables.append(Paragraph("DataInsightAI Executive Analytics Report", title_style))
        flowables.append(Paragraph(
            f"Automated Data Profiling, Cleaning, and Strategic Decisions Summary<br/>"
            f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 
            subtitle_style
        ))
        
        # Visual divider line
        divider_data = [[""]]
        divider_table = Table(divider_data, colWidths=[504], rowHeights=[2])
        divider_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), c_secondary),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
            ('TOPPADDING', (0, 0), (-1, -1), 0)
        ]))
        flowables.append(divider_table)
        flowables.append(Spacer(1, 15))
        
        # 4. Section 1: Dataset Overview Table
        flowables.append(Paragraph("1. Dataset Dimensions & Stats", section_style))
        flowables.append(Paragraph(
            "Below are the primary dimensions and properties scanned from the dataset on loading:",
            body_style
        ))
        
        rows = len(df)
        cols = len(df.columns)
        duplicates = cleaning_report.get("duplicates_removed", 0)
        mem_bytes = df.memory_usage(deep=True).sum()
        memory_usage = f"{mem_bytes / (1024*1024):.2f} MB" if mem_bytes >= 1024*1024 else f"{mem_bytes / 1024:.2f} KB"
        
        overview_data = [
            [Paragraph("<b>Parameter</b>", body_style), Paragraph("<b>Metric Value</b>", body_style)],
            [Paragraph("Total Row Records Count", body_style), Paragraph(str(rows), body_style)],
            [Paragraph("Total Column Fields Count", body_style), Paragraph(str(cols), body_style)],
            [Paragraph("Duplicate Records Identified", body_style), Paragraph(str(duplicates), body_style)],
            [Paragraph("Memory Allocations", body_style), Paragraph(memory_usage, body_style)]
        ]
        
        overview_table = Table(overview_data, colWidths=[252, 252])
        overview_table.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 0.5, HexColor("#E5E7EB")),
            ('BACKGROUND', (0, 0), (1, 0), HexColor("#EFF6FF")),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ]))
        flowables.append(overview_table)
        flowables.append(Spacer(1, 12))
        
        # 5. Section 2: Data Cleaning Summary
        flowables.append(Paragraph("2. Sanitization & Cleaning Logs", section_style))
        cleaning_logs = cleaning_report.get("cleaning_report", [])
        if cleaning_logs:
            flowables.append(Paragraph("The cleaning agent executed the following rules programmatically:", body_style))
            for log in cleaning_logs:
                flowables.append(Paragraph(f"&bull; {log}", bullet_style))
        else:
            flowables.append(Paragraph("No missing cells or duplicate fields required imputation adjustments.", body_style))
        flowables.append(Spacer(1, 12))
        
        # 6. Section 3: Descriptive Statistics Table
        flowables.append(Paragraph("3. Statistical Summaries", section_style))
        stats_dict = analysis_results.get("descriptive_statistics", {})
        if stats_dict:
            flowables.append(Paragraph("Numerical aggregates computed by the Analysis Agent:", body_style))
            stats_headers = [
                Paragraph("<b>Column</b>", body_style),
                Paragraph("<b>Mean</b>", body_style),
                Paragraph("<b>Median</b>", body_style),
                Paragraph("<b>Std Dev</b>", body_style),
                Paragraph("<b>Min / Max</b>", body_style)
            ]
            stats_rows = [stats_headers]
            for col, item in stats_dict.items():
                if item.get("type") == "numeric":
                    stats_rows.append([
                        Paragraph(f"<b>{col}</b>", body_style),
                        Paragraph(f"{item.get('mean'):.2f}", body_style),
                        Paragraph(f"{item.get('median'):.2f}", body_style),
                        Paragraph(f"{item.get('std'):.2f}", body_style),
                        Paragraph(f"{item.get('min'):.1f} / {item.get('max'):.1f}", body_style)
                    ])
            if len(stats_rows) > 1:
                stats_table = Table(stats_rows, colWidths=[120, 96, 96, 96, 96])
                stats_table.setStyle(TableStyle([
                    ('LINEBELOW', (0, 0), (-1, 0), 1.5, c_primary),
                    ('LINEBELOW', (0, 1), (-1, -1), 0.5, HexColor("#E5E7EB")),
                    ('TOPPADDING', (0, 0), (-1, -1), 6),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ]))
                flowables.append(stats_table)
            else:
                flowables.append(Paragraph("No numeric variables to summarize aggregates.", body_style))
        else:
            flowables.append(Paragraph("No aggregates compiled.", body_style))
        flowables.append(Spacer(1, 15))
        
        # 7. Section 4: Charts Block (Vector Drawing)
        flowables.append(Paragraph("4. Key Variable Spread Distribution", section_style))
        chart_drawing = self._create_bar_chart(df)
        flowables.append(KeepTogether([chart_drawing, Spacer(1, 15)]))
        
        # 8. Section 5: Strategic Business Decisions Callouts
        flowables.append(Paragraph("5. Business Insights & Actionable Decisions", section_style))
        if insights:
            flowables.append(Paragraph(
                "Strategic insights and warnings translated from the aggregates for executive decisions:",
                body_style
            ))
            for item in insights:
                ins_type = item.get("type", "Opportunity")
                
                # Determine colors matching the stream visual alerts
                if ins_type == "Business Risk":
                    bg = HexColor("#FEF2F2")
                    border = HexColor("#EF4444")
                elif ins_type == "Opportunity":
                    bg = HexColor("#ECFDF5")
                    border = HexColor("#10B981")
                elif ins_type == "Trend/Anomaly Explanation":
                    bg = HexColor("#FFFBEB")
                    border = HexColor("#F59E0B")
                else:  # Recommendation / Summary
                    bg = HexColor("#EFF6FF")
                    border = HexColor("#3B82F6")
                
                # Render content paragraph
                cell_title = f"{item.get('title')} ({ins_type.upper()})"
                cell_content = f"{item.get('content')}"
                
                # Callout block table layout (Bootstrap look)
                callout_data = [[
                    Paragraph(f"<b>{cell_title}</b><br/>{cell_content}", alert_body_style)
                ]]
                callout_table = Table(callout_data, colWidths=[504])
                callout_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, -1), bg),
                    ('LINEBEFORE', (0, 0), (0, -1), 4, border),
                    ('TOPPADDING', (0, 0), (-1, -1), 8),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
                    ('LEFTPADDING', (0, 0), (-1, -1), 12),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 12),
                ]))
                
                flowables.append(KeepTogether([callout_table, Spacer(1, 8)]))
        else:
            flowables.append(Paragraph("No business recommendations compiled.", body_style))
            
        # Build Document
        self.logger.info(f"Building document to path: {pdf_path}")
        doc.build(flowables)
        
        self.logger.info("PDF document built successfully.")
        return pdf_path
