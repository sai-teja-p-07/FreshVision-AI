"""Pandas CSV inspection report generator for FreshVision AI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from config import Config

CSV_COLUMNS = [
    "Inspection ID",
    "Image Filename",
    "Produce Category",
    "Freshness Status",
    "Confidence Score (%)",
    "Inspection Date",
    "Inspection Time",
]


def generate_csv_report(
    inspections: List[Dict[str, Any]],
    output_dir: Optional[Path] = None,
) -> Path:
    """Write inspection records to a CSV file using Pandas and return its path."""
    target_dir = Path(output_dir) if output_dir else Config.REPORTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "Inspection ID": item["inspection_id"],
            "Image Filename": item["image_filename"],
            "Produce Category": item["produce_category"],
            "Freshness Status": item["freshness_status"],
            "Confidence Score (%)": round(float(item["confidence_score"]), 2),
            "Inspection Date": item["inspection_date"],
            "Inspection Time": item["inspection_time"],
        }
        for item in inspections
    ]

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = target_dir / f"FreshVision_Inspections_{stamp}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path
