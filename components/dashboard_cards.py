"""KPI cards and alert banners for PromoMind AI."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_overview_kpis(kpis: dict[str, Any]) -> None:
    """Render the 10 required Module 1 KPIs cleanly in two responsive rows."""
    r1 = st.columns(5)
    r1[0].metric("Total Customers", f"{kpis['total_customers']:,}")
    r1[1].metric("Total Products", f"{kpis['total_products']:,}")
    r1[2].metric("Total Transactions", f"{kpis['total_transactions']:,}")
    r1[3].metric("Total Inventory Units", f"{kpis['total_inventory']:,}")
    r1[4].metric("Actual Sales Revenue", f"₹{kpis['total_sales_revenue']:,.0f}")

    r2 = st.columns(5)
    r2[0].metric("Avg Historical Margin", f"{kpis['avg_profit_margin']:.1f}%")
    r2[1].metric("Low / Critical Stock", f"{kpis['low_stock_products']:,}")
    r2[2].metric("Overstocked Products", f"{kpis['overstocked_products']:,}")
    r2[3].metric("Approved Campaigns", f"{kpis['active_campaigns']:,}")
    r2[4].metric("Recommended Promos", f"{kpis['recommended_promotions']:,}")


def render_data_notices(data_mode: str, validation_report: dict[str, Any]) -> None:
    """Display synthetic data disclaimer and any preprocessing/inventory warnings."""
    if data_mode == "Synthetic Demo Dataset":
        st.info(
            "**Synthetic Data Notice:** Currently displaying deterministic synthetic retail data "
            "(`seed=42`) generated for demonstration. All KPIs, segments, inventory classifications, "
            "and profit estimates are computed directly from these tables."
        )

    warnings = validation_report.get("warnings", [])
    if warnings:
        with st.expander(f"Data Validation & Preprocessing Notices ({len(warnings)})", expanded=False):
            for w in warnings:
                st.warning(w)
