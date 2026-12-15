"""Sidebar navigation, business constraint controls, and data upload UI."""

from __future__ import annotations

from typing import Any

import streamlit as st

from services.gemini_service import is_gemini_configured

NAV_PAGES = [
    "Overview",
    "Customer & Product Intelligence",
    "Inventory & Demand",
    "AI Recommendations",
    "Campaign Planner",
]


def render_sidebar() -> dict[str, Any]:
    """Render sidebar navigation, data source selector, and configurable business rules."""
    with st.sidebar:
        st.markdown("## PromoMind AI")
        st.caption("Promotion & Inventory Alignment Platform")
        st.divider()

        page = st.radio(
            "Navigation",
            NAV_PAGES,
            index=0,
            key="nav_page",
        )

        st.divider()
        st.markdown("### Business Constraints")
        min_margin = st.slider(
            "Min Profit Margin (%)",
            min_value=5.0,
            max_value=45.0,
            value=15.0,
            step=1.0,
            help="Promotions yielding a margin below this threshold are blocked.",
        )
        max_discount = st.slider(
            "Max Discount Cap (%)",
            min_value=10.0,
            max_value=50.0,
            value=30.0,
            step=5.0,
        )
        low_cov_days = st.slider(
            "Min Inventory Coverage (Days)",
            min_value=7.0,
            max_value=30.0,
            value=14.0,
            step=1.0,
            help="Products below this coverage threshold are flagged as Low Stock.",
        )
        overstock_mult = st.slider(
            "Overstock Threshold (x Min Stock)",
            min_value=2.0,
            max_value=6.0,
            value=3.0,
            step=0.5,
        )

        with st.expander("Scoring Weights", expanded=False):
            w_cust = st.slider("Customer Relevance", 0.0, 1.0, 0.25, 0.05)
            w_inv = st.slider("Inventory Suitability", 0.0, 1.0, 0.20, 0.05)
            w_dem = st.slider("Demand Opportunity", 0.0, 1.0, 0.15, 0.05)
            w_aff = st.slider("Product Affinity", 0.0, 1.0, 0.15, 0.05)
            w_prof = st.slider("Profitability", 0.0, 1.0, 0.15, 0.05)
            w_camp = st.slider("Campaign History", 0.0, 1.0, 0.10, 0.05)

        st.divider()
        st.markdown("### Dataset Source")
        data_mode = st.radio(
            "Select Data Source",
            ["Synthetic Demo Dataset", "Upload Custom CSVs"],
            index=0,
        )
        uploaded_files: dict[str, Any] = {}
        if data_mode == "Upload Custom CSVs":
            st.caption("Upload matching schema CSVs (missing files fall back to demo data).")
            for ds_name in ["customers", "products", "transactions", "inventory", "campaigns", "regional_demand"]:
                up = st.file_uploader(f"{ds_name}.csv", type=["csv"], key=f"up_{ds_name}")
                if up is not None:
                    uploaded_files[ds_name] = up

        st.divider()
        if is_gemini_configured():
            st.success("Gemini AI Assistant: Connected")
        else:
            st.info("Gemini AI: Offline (Template Mode Active)")

    return {
        "page": page,
        "data_mode": data_mode,
        "uploaded_files": uploaded_files if data_mode == "Upload Custom CSVs" else None,
        "config": {
            "min_profit_margin": float(min_margin),
            "max_discount_pct": float(max_discount),
            "low_stock_coverage_days": float(low_cov_days),
            "overstock_multiplier": float(overstock_mult),
            "weights": {
                "customer_relevance": float(w_cust),
                "inventory_suitability": float(w_inv),
                "demand_opportunity": float(w_dem),
                "product_affinity": float(w_aff),
                "profitability": float(w_prof),
                "campaign_history": float(w_camp),
            },
        },
    }
