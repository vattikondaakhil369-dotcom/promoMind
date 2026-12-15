"""Campaign lifecycle, creation, and approval workflow for PromoMind AI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import uuid

import pandas as pd

from services.database import DEFAULT_DB_PATH, execute_query, get_connection


VALID_STATUSES = ("Pending", "Approved", "Rejected")


def seed_initial_campaigns(
    recommendations_df: pd.DataFrame,
    historical_campaigns_df: pd.DataFrame | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Seed SQLite with top recommended campaigns as Pending (only if DB is empty)."""
    existing = execute_query(
        "SELECT COUNT(*) AS cnt FROM planned_campaigns", db_path=db_path, fetch=True
    )
    if existing and existing[0]["cnt"] > 0:
        return

    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection(db_path)
    try:
        if recommendations_df is not None and not recommendations_df.empty:
            for idx, row in recommendations_df.head(5).iterrows():
                cid = f"PLAN_{idx + 1:03d}"
                conn.execute(
                    """
                    INSERT OR IGNORE INTO planned_campaigns (
                        campaign_id, product_id, product_name, category,
                        customer_segment, location, promotion_type, discount_percentage,
                        estimated_demand, estimated_revenue, estimated_profit,
                        estimated_margin_pct, recommendation_score, risk_summary,
                        status, reviewer_notes, source, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        str(row["product_id"]),
                        str(row["product_name"]),
                        str(row["category"]),
                        str(row["target_segment"]),
                        str(row["recommended_location"]),
                        str(row["promotion_type"]),
                        float(row["suggested_discount_pct"]),
                        int(row["estimated_demand"]),
                        float(row["estimated_campaign_revenue"]),
                        float(row["estimated_campaign_profit"]),
                        float(row["estimated_profit_margin"]),
                        float(row["recommendation_score"]),
                        f"Inventory Risk: {row['inventory_risk']} | Status: {row['inventory_status']}",
                        "Pending",
                        "Auto-staged from AI Recommendation Engine",
                        "AI Recommended",
                        now_iso,
                        now_iso,
                    ),
                )
        conn.commit()
    finally:
        conn.close()


def create_campaign(
    campaign_data: dict[str, Any],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str:
    """Persist a new promotional campaign proposal and return its campaign_id."""
    cid = str(campaign_data.get("campaign_id") or f"PLAN_{uuid.uuid4().hex[:6].upper()}")
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    status = str(campaign_data.get("status", "Pending"))
    if status not in VALID_STATUSES:
        status = "Pending"

    execute_query(
        """
        INSERT OR REPLACE INTO planned_campaigns (
            campaign_id, product_id, product_name, category,
            customer_segment, location, promotion_type, discount_percentage,
            estimated_demand, estimated_revenue, estimated_profit,
            estimated_margin_pct, recommendation_score, risk_summary,
            status, reviewer_notes, source, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            cid,
            str(campaign_data["product_id"]),
            str(campaign_data["product_name"]),
            str(campaign_data.get("category", "General")),
            str(campaign_data["customer_segment"]),
            str(campaign_data.get("location", "All Locations")),
            str(campaign_data.get("promotion_type", "Personalized Segment Offer")),
            float(campaign_data["discount_percentage"]),
            int(campaign_data.get("estimated_demand", 0)),
            float(campaign_data.get("estimated_revenue", 0.0)),
            float(campaign_data.get("estimated_profit", 0.0)),
            float(campaign_data.get("estimated_margin_pct", 0.0)),
            float(campaign_data.get("recommendation_score", 0.0)),
            str(campaign_data.get("risk_summary", "")),
            status,
            str(campaign_data.get("reviewer_notes", "")),
            str(campaign_data.get("source", "Manual / Planner")),
            str(campaign_data.get("created_at", now_iso)),
            now_iso,
        ),
        db_path=db_path,
    )
    return cid


def update_campaign_status(
    campaign_id: str,
    status: str,
    reviewer_notes: str = "",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """Update a campaign's approval status ('Pending', 'Approved', 'Rejected')."""
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status '{status}'. Must be one of {VALID_STATUSES}.")
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    existing = execute_query(
        "SELECT campaign_id FROM planned_campaigns WHERE campaign_id = ?",
        (campaign_id,),
        db_path=db_path,
        fetch=True,
    )
    if not existing:
        return False

    execute_query(
        """
        UPDATE planned_campaigns
        SET status = ?, reviewer_notes = ?, updated_at = ?
        WHERE campaign_id = ?
        """,
        (status, reviewer_notes, now_iso, campaign_id),
        db_path=db_path,
    )
    return True


def get_campaigns(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Retrieve all planned/approved/rejected campaigns from SQLite."""
    rows = execute_query(
        "SELECT * FROM planned_campaigns ORDER BY updated_at DESC, campaign_id ASC",
        db_path=db_path,
        fetch=True,
    )
    if not rows:
        return pd.DataFrame(
            columns=[
                "campaign_id",
                "product_id",
                "product_name",
                "category",
                "customer_segment",
                "location",
                "promotion_type",
                "discount_percentage",
                "estimated_demand",
                "estimated_revenue",
                "estimated_profit",
                "estimated_margin_pct",
                "recommendation_score",
                "risk_summary",
                "status",
                "reviewer_notes",
                "source",
                "created_at",
                "updated_at",
            ]
        )
    return pd.DataFrame(rows)
