"""Dashboard KPI and analytical aggregation helpers for PromoMind AI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_dashboard_kpis(
    datasets: dict[str, pd.DataFrame],
    inv_classified: pd.DataFrame,
    recs_df: pd.DataFrame,
    campaigns_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute Module 1 overview KPIs strictly from loaded and calculated data."""
    customers = datasets["customers"]
    products = datasets["products"]
    transactions = datasets["transactions"]

    total_customers = int(customers["customer_id"].nunique()) if not customers.empty else 0
    total_products = int(products["product_id"].nunique()) if not products.empty else 0
    total_transactions = int(transactions["transaction_id"].nunique()) if not transactions.empty else 0

    valid_inv = inv_classified[inv_classified["available_stock"].notna()] if not inv_classified.empty else inv_classified
    total_inventory = int(valid_inv["available_stock"].sum()) if not valid_inv.empty else 0

    if not transactions.empty:
        tx = transactions.copy()
        if "line_revenue" not in tx.columns:
            tx["line_revenue"] = tx["quantity"] * tx["selling_price"]
        total_sales_revenue = float(tx["line_revenue"].sum())
        tx_cost = tx.merge(products[["product_id", "cost_price"]], on="product_id", how="left")
        tx_cost["line_cost"] = tx_cost["quantity"] * tx_cost["cost_price"].fillna(0.0)
        total_profit = float((tx_cost["line_revenue"] - tx_cost["line_cost"]).sum())
        avg_profit_margin = (total_profit / total_sales_revenue * 100.0) if total_sales_revenue > 0 else 0.0
    else:
        total_sales_revenue = 0.0
        avg_profit_margin = 0.0

    if not inv_classified.empty:
        low_stock_products = int(
            inv_classified["inventory_status"].isin(["Low Stock", "Critical Stock"]).sum()
        )
        overstocked_products = int((inv_classified["inventory_status"] == "Overstocked").sum())
        unresolved_inventory = int((inv_classified["inventory_status"] == "Missing / Unresolved").sum())
    else:
        low_stock_products = 0
        overstocked_products = 0
        unresolved_inventory = 0

    if not campaigns_df.empty and "status" in campaigns_df.columns:
        active_campaigns = int(campaigns_df["status"].isin(["Approved", "Active"]).sum())
    else:
        active_campaigns = int(len(campaigns_df)) if not campaigns_df.empty else 0

    recommended_promotions = int(len(recs_df)) if recs_df is not None and not recs_df.empty else 0

    return {
        "total_customers": total_customers,
        "total_products": total_products,
        "total_transactions": total_transactions,
        "total_inventory": total_inventory,
        "total_sales_revenue": round(total_sales_revenue, 2),
        "avg_profit_margin": round(avg_profit_margin, 2),
        "low_stock_products": low_stock_products,
        "overstocked_products": overstocked_products,
        "unresolved_inventory": unresolved_inventory,
        "active_campaigns": active_campaigns,
        "recommended_promotions": recommended_promotions,
    }


def prepare_category_sales(transactions: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Aggregate actual historical sales revenue and units by product category."""
    if transactions.empty or products.empty:
        return pd.DataFrame(columns=["category", "revenue", "units", "margin_pct"])
    tx = transactions.copy()
    if "line_revenue" not in tx.columns:
        tx["line_revenue"] = tx["quantity"] * tx["selling_price"]
    merged = tx.merge(products[["product_id", "category", "cost_price"]], on="product_id", how="left")
    merged["line_cost"] = merged["quantity"] * merged["cost_price"].fillna(0.0)
    agg = merged.groupby("category", as_index=False).agg(
        revenue=("line_revenue", "sum"),
        cost=("line_cost", "sum"),
        units=("quantity", "sum"),
    )
    agg["margin_pct"] = np.where(
        agg["revenue"] > 0, ((agg["revenue"] - agg["cost"]) / agg["revenue"]) * 100.0, 0.0
    ).round(1)
    agg["revenue"] = agg["revenue"].round(2)
    return agg.sort_values("revenue", ascending=False).reset_index(drop=True)
