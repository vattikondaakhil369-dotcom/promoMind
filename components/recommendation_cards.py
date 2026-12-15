"""Recommendation cards and factor breakdown display for PromoMind AI."""

from __future__ import annotations

from typing import Callable

import pandas as pd
import streamlit as st


def render_recommendation_card(
    row: pd.Series,
    on_send_to_planner: Callable[[pd.Series], None] | None = None,
    key_prefix: str = "rec",
) -> None:
    """Render an enterprise recommendation summary card with full profitability & risk details."""
    score = float(row["recommendation_score"])
    risk_badge = {"Low": "🟢 Low Risk", "Medium": "🟡 Medium Risk", "High": "🔴 High Risk"}.get(
        str(row["inventory_risk"]), str(row["inventory_risk"])
    )

    with st.container(border=True):
        top_l, top_r = st.columns([3, 1])
        with top_l:
            st.markdown(f"### {row['product_name']}")
            st.caption(
                f"**{row['category']}** · Promotion Type: **{row['promotion_type']}** · "
                f"Inventory: **{row['inventory_status']}** · {risk_badge}"
            )
        with top_r:
            st.metric("AI Score", f"{score:.1f} / 100")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Target Segment", str(row["target_segment"]))
        m2.metric("Target Location", str(row["recommended_location"]))
        m3.metric("Suggested Discount", f"{row['suggested_discount_pct']:.0f}%")
        m4.metric("Discounted Price", f"₹{row['discounted_price']:,.0f}", delta=f"from ₹{row['original_selling_price']:,.0f}")
        m5.metric("Est. Profit Margin", f"{row['estimated_profit_margin']:.1f}%", delta=f"₹{row['estimated_profit_per_unit']:,.0f}/unit")

        e1, e2, e3, e4 = st.columns(4)
        stock_txt = "Missing" if pd.isna(row["available_stock"]) else f"{int(row['available_stock']):,} units"
        e1.write(f"**Available Stock:** {stock_txt}")
        e2.write(f"**Est. Campaign Demand:** {int(row['estimated_demand']):,} units")
        e3.write(f"**Est. Campaign Revenue:** ₹{row['estimated_campaign_revenue']:,.0f}")
        e4.write(f"**Est. Campaign Profit:** ₹{row['estimated_campaign_profit']:,.0f}")

        st.markdown(f"**Explanation:** {row['explanation']}")

        col_exp, col_btn = st.columns([3, 1])
        with col_exp:
            with st.expander("View Weighted Score Breakdown"):
                breakdown = row.get("score_breakdown", {})
                if isinstance(breakdown, dict) and breakdown:
                    b_cols = st.columns(len(breakdown))
                    for idx, (factor, val) in enumerate(breakdown.items()):
                        b_cols[idx].metric(factor, f"{val:.0f}")
        with col_btn:
            if on_send_to_planner is not None:
                if st.button(
                    "Stage in Planner",
                    key=f"{key_prefix}_{row['product_id']}",
                    width="stretch",
                    type="primary",
                ):
                    on_send_to_planner(row)
