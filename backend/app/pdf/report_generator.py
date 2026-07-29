"""Generates a downloadable PDF diagnosis report using reportlab."""
import io
import os
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, ListFlowable, ListItem, HRFlowable,
)

BRAND_GREEN = colors.HexColor("#1B4332")
BRAND_ACCENT = colors.HexColor("#B5651D")
BRAND_MUTED = colors.HexColor("#5B6B5F")


def _severity_color(severity: str):
    return {
        "Healthy": colors.HexColor("#2F855A"),
        "Low": colors.HexColor("#38A169"),
        "Moderate": colors.HexColor("#DD6B20"),
        "High": colors.HexColor("#C53030"),
    }.get(severity, BRAND_MUTED)


def build_diagnosis_pdf(
    *,
    user_name: str,
    crop: str,
    disease: str,
    confidence: float,
    severity: str,
    symptoms: list[str],
    causes: list[str],
    treatment: list[str],
    prevention: list[str],
    created_at: str,
    image_path: Optional[str] = None,
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=18 * mm, bottomMargin=18 * mm, leftMargin=18 * mm, rightMargin=18 * mm,
        title=f"AgriVision AI Report - {disease}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleBrand", parent=styles["Title"], textColor=BRAND_GREEN, fontSize=22, spaceAfter=2)
    subtitle_style = ParagraphStyle("Subtitle", parent=styles["Normal"], textColor=BRAND_MUTED, fontSize=10, spaceAfter=14)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=BRAND_GREEN, spaceBefore=14, spaceAfter=6, fontSize=13)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10.5, leading=15)
    label = ParagraphStyle("Label", parent=styles["Normal"], fontSize=9, textColor=BRAND_MUTED)

    story = []
    story.append(Paragraph("AgriVision AI", title_style))
    story.append(Paragraph("AI-Powered Plant Disease Diagnosis Report", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E2E8DD")))
    story.append(Spacer(1, 10))

    meta_rows = [
        ["Prepared for", user_name, "Date", created_at],
        ["Crop", crop, "Detected condition", disease],
    ]
    meta_table = Table(meta_rows, colWidths=[35 * mm, 55 * mm, 35 * mm, 55 * mm])
    meta_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TEXTCOLOR", (0, 0), (0, -1), BRAND_MUTED),
        ("TEXTCOLOR", (2, 0), (2, -1), BRAND_MUTED),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
        ("FONTNAME", (3, 0), (3, -1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#EDEFEA")),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 6))

    if image_path and os.path.exists(image_path):
        try:
            story.append(Spacer(1, 6))
            story.append(RLImage(image_path, width=70 * mm, height=70 * mm, kind="proportional"))
        except Exception:
            pass

    conf_pct = f"{confidence * 100:.1f}%"
    sev_color = _severity_color(severity)
    stat_table = Table(
        [["Confidence Score", "Severity Level"], [conf_pct, severity]],
        colWidths=[85 * mm, 85 * mm],
    )
    stat_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("TEXTCOLOR", (0, 0), (-1, 0), BRAND_MUTED),
        ("FONTSIZE", (0, 1), (-1, 1), 16),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 1), (0, 1), BRAND_GREEN),
        ("TEXTCOLOR", (1, 1), (1, 1), sev_color),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 1), (-1, 1), 2),
    ]))
    story.append(Spacer(1, 8))
    story.append(stat_table)

    def bullet_section(title: str, items: list[str]):
        story.append(Paragraph(title, h2))
        story.append(ListFlowable(
            [ListItem(Paragraph(item, body), leftIndent=6) for item in items],
            bulletType="bullet", start="circle", leftIndent=14,
        ))

    bullet_section("Symptoms", symptoms)
    bullet_section("Likely Causes", causes)
    bullet_section("Recommended Treatment", treatment)
    bullet_section("Prevention Tips", prevention)

    story.append(Spacer(1, 18))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#E2E8DD")))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "This report was generated automatically by AgriVision AI's machine learning model. "
        "It is intended as a decision-support aid and does not replace professional agronomic "
        "advice. For severe or spreading conditions, consult your local agricultural extension office.",
        label,
    ))

    doc.build(story)
    return buffer.getvalue()
