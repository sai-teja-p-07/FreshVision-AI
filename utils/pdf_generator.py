"""ReportLab PDF inspection report generator for FreshVision AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import Config


def _scaled_image(image_path: Path, max_w: float, max_h: float) -> RLImage:
    """Load an image scaled proportionally within max_w x max_h."""
    img = RLImage(str(image_path))
    iw, ih = float(img.imageWidth), float(img.imageHeight)
    scale = min(max_w / max(iw, 1.0), max_h / max(ih, 1.0))
    img.drawWidth = iw * scale
    img.drawHeight = ih * scale
    return img


def generate_pdf_report(
    inspection: Dict[str, Any],
    output_dir: Path | None = None,
) -> Path:
    """Create a formatted PDF inspection report and return the generated file path."""
    target_dir = Path(output_dir) if output_dir else Config.REPORTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_id = "".join(
        ch for ch in str(inspection["inspection_id"]) if ch.isalnum() or ch in ("-", "_")
    )
    pdf_path = target_dir / f"FreshVision_Report_{safe_id}.pdf"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FreshVisionTitle",
        parent=styles["Title"],
        fontSize=21,
        leading=25,
        textColor=colors.HexColor("#14532D"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "FreshVisionSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#15803D"),
        spaceAfter=14,
    )
    section_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading2"],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#14532D"),
        spaceBefore=12,
        spaceAfter=8,
    )
    normal = styles["Normal"]

    status_text = inspection["freshness_status"]
    status_color = (
        colors.HexColor("#15803D") if status_text == "Fresh" else colors.HexColor("#B91C1C")
    )

    story = [
        Paragraph("FreshVision AI", title_style),
        Paragraph(
            "Intelligent Food Freshness Detection and Quality Inspection Report",
            subtitle_style,
        ),
    ]

    details = [
        ["Inspection ID", inspection["inspection_id"]],
        ["Image Filename", inspection["image_filename"]],
        ["Produce Category", inspection["produce_category"]],
        ["Produce Confidence", f"{float(inspection['produce_confidence']):.2f}%"],
        ["Freshness Result", status_text],
        ["Freshness Confidence", f"{float(inspection['confidence_score']):.2f}%"],
        ["Inspection Date", inspection["inspection_date"]],
        ["Inspection Time", inspection["inspection_time"]],
    ]

    table = Table(details, colWidths=[5.4 * cm, 11.2 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0FDF4")),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#14532D")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("TEXTCOLOR", (1, 4), (1, 4), status_color),
                ("FONTNAME", (1, 4), (1, 4), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BBF7D0")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 14))
    story.append(Paragraph("Visual Inspection & Grad-CAM Explanation", section_style))

    orig_path = Path(inspection.get("stored_image_path") or "")
    gradcam_path = Path(inspection.get("gradcam_image_path") or "")

    orig_cell = (
        _scaled_image(orig_path, 7.6 * cm, 6.4 * cm)
        if orig_path.is_file()
        else Paragraph("Original image not found.", normal)
    )
    gradcam_cell = (
        _scaled_image(gradcam_path, 7.6 * cm, 6.4 * cm)
        if gradcam_path.is_file()
        else Paragraph("Grad-CAM image not available.", normal)
    )

    img_table = Table(
        [
            [
                Paragraph("<b>Uploaded Produce Image</b>", normal),
                Paragraph("<b>Grad-CAM Heatmap Overlay</b>", normal),
            ],
            [orig_cell, gradcam_cell],
        ],
        colWidths=[8.3 * cm, 8.3 * cm],
    )
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCFCE7")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#86EFAC")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#BBF7D0")),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(img_table)
    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Grad-CAM highlights regions of the produce image that contributed most strongly "
            "to the EfficientNet-B0 freshness classification (red/warm = high attention, blue/cool = low attention).",
            ParagraphStyle("Note", parent=normal, fontSize=8.5, textColor=colors.HexColor("#475569")),
        )
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"FreshVision AI Report - {inspection['inspection_id']}",
    )
    doc.build(story)
    return pdf_path
