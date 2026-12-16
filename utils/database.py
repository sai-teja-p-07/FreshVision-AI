"""SQLite database operations for FreshVision AI."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from config import Config


@contextmanager
def get_db_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Yield an initialized SQLite connection with row access by column name."""
    target = Path(db_path) if db_path else Config.DATABASE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create or migrate the inspections table and indexes."""
    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                inspection_id TEXT PRIMARY KEY,
                image_filename TEXT NOT NULL,
                stored_image_path TEXT NOT NULL,
                gradcam_image_path TEXT,
                produce_category TEXT NOT NULL,
                produce_confidence REAL NOT NULL,
                freshness_status TEXT NOT NULL CHECK(freshness_status IN ('Fresh', 'Rotten')),
                confidence_score REAL NOT NULL,
                fresh_probability REAL NOT NULL DEFAULT 0.0,
                rotten_probability REAL NOT NULL DEFAULT 0.0,
                device_used TEXT NOT NULL DEFAULT 'cpu',
                inspection_date TEXT NOT NULL,
                inspection_time TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(inspections)").fetchall()
        }
        for col_def in (
            ("fresh_probability", "REAL NOT NULL DEFAULT 0.0"),
            ("rotten_probability", "REAL NOT NULL DEFAULT 0.0"),
            ("device_used", "TEXT NOT NULL DEFAULT 'cpu'"),
        ):
            if col_def[0] not in existing_cols:
                conn.execute(f"ALTER TABLE inspections ADD COLUMN {col_def[0]} {col_def[1]}")

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_inspections_created ON inspections(created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_inspections_status ON inspections(freshness_status)"
        )


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    data = dict(row)
    stored_name = Path(data["stored_image_path"]).name if data.get("stored_image_path") else ""
    gradcam_name = Path(data["gradcam_image_path"]).name if data.get("gradcam_image_path") else ""
    data["image_url"] = f"/static/uploads/{stored_name}" if stored_name else ""
    data["gradcam_url"] = f"/static/uploads/{gradcam_name}" if gradcam_name else ""
    # Unified aliases for React API consumers
    data["id"] = data["inspection_id"]
    data["original_filename"] = data["image_filename"]
    data["product_name"] = data["produce_category"]
    data["product_confidence"] = data["produce_confidence"]
    if not data.get("fresh_probability") and not data.get("rotten_probability"):
        conf = float(data.get("confidence_score") or 0.0)
        if data.get("freshness_status") == "Fresh":
            data["fresh_probability"] = conf
            data["rotten_probability"] = round(max(0.0, 100.0 - conf), 2)
        else:
            data["rotten_probability"] = conf
            data["fresh_probability"] = round(max(0.0, 100.0 - conf), 2)
    return data


def save_inspection(record: Dict[str, Any], db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Persist a completed inspection record in SQLite."""
    now = datetime.now()
    inspection_date = record.get("inspection_date") or now.strftime("%Y-%m-%d")
    inspection_time = record.get("inspection_time") or now.strftime("%H:%M:%S")
    created_at = record.get("created_at") or now.isoformat(timespec="seconds")

    with get_db_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO inspections (
                inspection_id,
                image_filename,
                stored_image_path,
                gradcam_image_path,
                produce_category,
                produce_confidence,
                freshness_status,
                confidence_score,
                fresh_probability,
                rotten_probability,
                device_used,
                inspection_date,
                inspection_time,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["inspection_id"],
                record["image_filename"],
                record["stored_image_path"],
                record.get("gradcam_image_path"),
                record["produce_category"],
                float(record["produce_confidence"]),
                record["freshness_status"],
                float(record["confidence_score"]),
                float(record.get("fresh_probability", 0.0)),
                float(record.get("rotten_probability", 0.0)),
                record.get("device_used", "cpu"),
                inspection_date,
                inspection_time,
                created_at,
            ),
        )
    saved = get_inspection_by_id(record["inspection_id"], db_path=db_path)
    assert saved is not None
    return saved


def update_inspection_gradcam(
    inspection_id: str,
    gradcam_image_path: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Update Grad-CAM path for an existing inspection."""
    with get_db_connection(db_path) as conn:
        conn.execute(
            "UPDATE inspections SET gradcam_image_path = ? WHERE inspection_id = ?",
            (gradcam_image_path, inspection_id),
        )
    return get_inspection_by_id(inspection_id, db_path=db_path)


def get_inspection_by_id(
    inspection_id: str,
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Retrieve a single inspection record by inspection_id."""
    with get_db_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM inspections WHERE inspection_id = ?",
            (inspection_id,),
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_all_inspections(
    status_filter: Optional[str] = None,
    search_query: Optional[str] = None,
    limit: int = 500,
    offset: int = 0,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Return inspection records ordered newest-first with optional search/filter."""
    clauses: List[str] = []
    params: List[Any] = []

    if status_filter in ("Fresh", "Rotten"):
        clauses.append("freshness_status = ?")
        params.append(status_filter)

    if search_query and search_query.strip():
        like = f"%{search_query.strip()}%"
        clauses.append(
            "(inspection_id LIKE ? OR image_filename LIKE ? OR produce_category LIKE ?)"
        )
        params.extend([like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with get_db_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM inspections
            {where_sql}
            ORDER BY created_at DESC, rowid DESC
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def count_inspections(
    status_filter: Optional[str] = None,
    search_query: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> int:
    """Count matching inspection records."""
    clauses: List[str] = []
    params: List[Any] = []
    if status_filter in ("Fresh", "Rotten"):
        clauses.append("freshness_status = ?")
        params.append(status_filter)
    if search_query and search_query.strip():
        like = f"%{search_query.strip()}%"
        clauses.append("(inspection_id LIKE ? OR image_filename LIKE ? OR produce_category LIKE ?)")
        params.extend([like, like, like])
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_db_connection(db_path) as conn:
        row = conn.execute(f"SELECT COUNT(*) AS cnt FROM inspections {where_sql}", params).fetchone()
    return int(row["cnt"]) if row else 0


def get_dashboard_stats(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute real inspection counts, distributions, and recent rows for dashboards."""
    with get_db_connection(db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_inspections,
                COALESCE(SUM(CASE WHEN freshness_status = 'Fresh' THEN 1 ELSE 0 END), 0) AS fresh_count,
                COALESCE(SUM(CASE WHEN freshness_status = 'Rotten' THEN 1 ELSE 0 END), 0) AS rotten_count,
                COALESCE(AVG(confidence_score), 0.0) AS average_confidence
            FROM inspections
            """
        ).fetchone()

        produce_rows = conn.execute(
            """
            SELECT
                produce_category,
                SUM(CASE WHEN freshness_status = 'Fresh' THEN 1 ELSE 0 END) AS fresh_count,
                SUM(CASE WHEN freshness_status = 'Rotten' THEN 1 ELSE 0 END) AS rotten_count,
                COUNT(*) AS total_count
            FROM inspections
            GROUP BY produce_category
            ORDER BY total_count DESC, produce_category ASC
            """
        ).fetchall()

        daily_rows = conn.execute(
            """
            SELECT
                inspection_date,
                SUM(CASE WHEN freshness_status = 'Fresh' THEN 1 ELSE 0 END) AS fresh_count,
                SUM(CASE WHEN freshness_status = 'Rotten' THEN 1 ELSE 0 END) AS rotten_count
            FROM inspections
            GROUP BY inspection_date
            ORDER BY inspection_date ASC
            LIMIT 30
            """
        ).fetchall()

        recent_rows = conn.execute(
            """
            SELECT * FROM inspections
            ORDER BY created_at DESC, rowid DESC
            LIMIT 6
            """
        ).fetchall()

    total = int(summary["total_inspections"])
    fresh = int(summary["fresh_count"])
    rotten = int(summary["rotten_count"])
    avg_conf = round(float(summary["average_confidence"]), 2) if total else 0.0
    freshness_rate = round((fresh / total) * 100.0, 2) if total else 0.0
    rotten_rate = round((rotten / total) * 100.0, 2) if total else 0.0

    produce_list = [dict(r) for r in produce_rows]
    daily_list = [dict(r) for r in daily_rows]

    return {
        "total_inspections": total,
        "fresh_count": fresh,
        "rotten_count": rotten,
        "freshness_rate": freshness_rate,
        "fresh_percentage": freshness_rate,
        "rotten_percentage": rotten_rate,
        "average_confidence": avg_conf,
        "produce_breakdown": produce_list,
        "daily_trend": daily_list,
        "fresh_vs_rotten": [
            {"name": "Fresh", "value": fresh},
            {"name": "Rotten", "value": rotten},
        ],
        "daily_trends": [
            {
                "date": r["inspection_date"],
                "fresh": int(r["fresh_count"]),
                "rotten": int(r["rotten_count"]),
                "total": int(r["fresh_count"]) + int(r["rotten_count"]),
            }
            for r in daily_list
        ],
        "product_distribution": [
            {
                "product": r["produce_category"],
                "fresh": int(r["fresh_count"]),
                "rotten": int(r["rotten_count"]),
                "total": int(r["total_count"]),
            }
            for r in produce_list
        ],
        "recent_inspections": [_row_to_dict(r) for r in recent_rows],
    }


def delete_inspection(inspection_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Delete an inspection record and return its previous data if present."""
    existing = get_inspection_by_id(inspection_id, db_path=db_path)
    if not existing:
        return None
    with get_db_connection(db_path) as conn:
        conn.execute("DELETE FROM inspections WHERE inspection_id = ?", (inspection_id,))
    return existing
