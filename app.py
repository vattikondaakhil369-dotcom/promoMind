"""PromoMind AI — Intelligent Promotion and Inventory Alignment Platform.

Main Streamlit application integrating all five decision-support modules:
1. Retail Overview Dashboard
2. Customer & Product Intelligence
3. Inventory & Demand Intelligence
4. AI Promotion Recommendation Engine
5. Campaign Planner & Approval
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    chart_campaign_performance,
    chart_customer_segments,
    chart_inventory_coverage,
    chart_inventory_distribution,
    chart_regional_demand,
    chart_rfm_scatter,
    chart_sales_by_category,
)
from components.dashboard_cards import render_data_notices, render_overview_kpis
from components.recommendation_cards import render_recommendation_card
from components.sidebar import render_sidebar
from intelligence.demand_analysis import estimate_product_demand
from intelligence.product_affinity import analyze_product_affinity
from intelligence.profitability import evaluate_profitability
from intelligence.recommendation_engine import generate_recommendations
from intelligence.segmentation import get_segment_summary, segment_customers
from modules.analytics import compute_dashboard_kpis, prepare_category_sales
from modules.campaign_manager import (
    create_campaign,
    get_campaigns,
    seed_initial_campaigns,
    update_campaign_status,
)
from modules.data_processing import preprocess_datasets
from modules.inventory import classify_inventory
from modules.risk_analysis import analyze_campaign_risks
from services.data_loader import load_datasets
from services.gemini_service import answer_retail_question, build_retail_context

st.set_page_config(
    page_title="PromoMind AI | Retail Promotion & Inventory Planner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _stage_recommendation_in_planner(row: pd.Series) -> None:
    """Create a Pending campaign entry in SQLite from an AI recommendation."""
    cid = create_campaign(
        {
            "campaign_id": f"PLAN_{row['product_id']}",
            "product_id": row["product_id"],
            "product_name": row["product_name"],
            "category": row["category"],
            "customer_segment": row["target_segment"],
            "location": row["recommended_location"],
            "promotion_type": row["promotion_type"],
            "discount_percentage": float(row["suggested_discount_pct"]),
            "estimated_demand": int(row["estimated_demand"]),
            "estimated_revenue": float(row["estimated_campaign_revenue"]),
            "estimated_profit": float(row["estimated_campaign_profit"]),
            "estimated_margin_pct": float(row["estimated_profit_margin"]),
            "recommendation_score": float(row["recommendation_score"]),
            "risk_summary": f"Inventory Risk: {row['inventory_risk']} | Status: {row['inventory_status']}",
            "status": "Pending",
            "reviewer_notes": "Staged from AI Recommendation Engine",
            "source": "AI Recommended",
        }
    )
    st.toast(f"Campaign {cid} staged in Campaign Planner as Pending.", icon="✅")


def _render_ai_assistant(context: dict) -> None:
    """Render optional Gemini / Template-based Q&A assistant grounded in real app metrics."""
    with st.expander("Ask PromoMind AI Assistant (Data-Grounded Q&A)", expanded=False):
        st.caption(
            "Ask questions about the current loaded dataset. Answers strictly reference calculated "
            "application figures and automatically fall back to rule-based templates if no Gemini API key is set."
        )
        quick_q = st.selectbox(
            "Sample Questions",
            [
                "",
                "Which products should I promote?",
                "Which products have excess inventory?",
                "Which products have low stock?",
                "Which customer segments prefer electronics?",
                "What operational risks exist?",
                "Which campaign has the best estimated profit?",
            ],
            index=0,
        )
        user_q = st.text_input(
            "Or enter a custom retail question:",
            value=quick_q,
            placeholder="e.g., Which products have overstock and healthy margins?",
        )
        if st.button("Analyze Question", key="ask_ai_btn") and user_q.strip():
            answer_md, mode_label = answer_retail_question(user_q.strip(), context)
            st.caption(f"Response Mode: **{mode_label}**")
            st.markdown(answer_md)


def main() -> None:
    sidebar_state = render_sidebar()
    page = sidebar_state["page"]
    cfg = sidebar_state["config"]

    raw_datasets = load_datasets(uploaded_files=sidebar_state["uploaded_files"])
    datasets, validation_report = preprocess_datasets(raw_datasets)

    if not validation_report["is_valid"]:
        st.error("Dataset validation failed. Please review the errors below:")
        for err in validation_report["errors"]:
            st.error(err)
        st.stop()

    customers = datasets["customers"]
    products = datasets["products"]
    transactions = datasets["transactions"]
    inventory = datasets["inventory"]
    campaigns_hist = datasets["campaigns"]
    regional_demand = datasets.get("regional_demand")

    # Core analytical & intelligence pipeline
    segmented_customers = segment_customers(transactions, customers, products=products)
    segment_summary = get_segment_summary(segmented_customers)
    affinity_data = analyze_product_affinity(transactions, products, customers=segmented_customers)
    demand_df = estimate_product_demand(
        transactions, inventory, products=products, regional_demand=regional_demand
    )
    inv_classified = classify_inventory(
        inventory,
        transactions,
        demand_df=demand_df,
        products=products,
        overstock_multiplier=cfg["overstock_multiplier"],
        low_stock_coverage_days=cfg["low_stock_coverage_days"],
    )
    rec_result = generate_recommendations(
        customers=customers,
        products=products,
        transactions=transactions,
        inventory=inventory,
        campaigns=campaigns_hist,
        regional_demand=regional_demand,
        config=cfg,
    )
    recs_df = rec_result["recommendations"]
    excl_df = rec_result["excluded"]
    all_eval_df = rec_result["all_evaluated"]

    risks_df = analyze_campaign_risks(
        recommendations=all_eval_df,
        inventory=inv_classified,
        demand=demand_df,
        regional_demand=regional_demand,
        min_profit_margin=cfg["min_profit_margin"],
    )

    seed_initial_campaigns(recs_df, campaigns_hist)
    planned_campaigns_df = get_campaigns()

    kpis = compute_dashboard_kpis(datasets, inv_classified, recs_df, planned_campaigns_df)
    ai_context = build_retail_context(kpis, recs_df, inv_classified, risks_df, segment_summary)

    # Header
    st.title("PromoMind AI — Promotion & Inventory Alignment")
    render_data_notices(sidebar_state["data_mode"], validation_report)

    # -------------------------------------------------------------------------
    # MODULE 1: RETAIL OVERVIEW DASHBOARD
    # -------------------------------------------------------------------------
    if page == "Overview":
        st.subheader("Retail Executive Overview")
        render_overview_kpis(kpis)
        st.divider()

        cat_sales = prepare_category_sales(transactions, products)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(chart_sales_by_category(cat_sales), width="stretch")
        with c2:
            st.plotly_chart(chart_inventory_distribution(inv_classified), width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(chart_customer_segments(segment_summary), width="stretch")
        with c4:
            if regional_demand is not None and not regional_demand.empty:
                st.plotly_chart(chart_regional_demand(regional_demand), width="stretch")
            else:
                st.info("No regional_demand.csv loaded; regional heatmap unavailable.")

        st.plotly_chart(chart_campaign_performance(campaigns_hist, products), width="stretch")
        _render_ai_assistant(ai_context)

    # -------------------------------------------------------------------------
    # MODULE 2: CUSTOMER & PRODUCT INTELLIGENCE
    # -------------------------------------------------------------------------
    elif page == "Customer & Product Intelligence":
        st.subheader("Customer Segmentation & Product Affinity Intelligence")
        tab_cust, tab_prod, tab_aff = st.tabs(
            ["Customer Segments (RFM & Clustering)", "Product Performance", "Affinity & Co-Occurrence"]
        )

        with tab_cust:
            st.markdown(
                "Customers are analyzed using **RFM (Recency, Frequency, Monetary)** metrics, "
                "discount sensitivity, and lightweight K-Means clustering when sample size permits."
            )
            st.dataframe(segment_summary, width="stretch", hide_index=True)
            st.plotly_chart(chart_rfm_scatter(segmented_customers), width="stretch")

            with st.expander("View Anonymized Customer RFM Records"):
                display_cols = [
                    "customer_id",
                    "segment",
                    "location",
                    "recency_days",
                    "frequency",
                    "monetary",
                    "avg_order_value",
                    "discount_sensitivity",
                    "preferred_category",
                    "rfm_score",
                    "cluster_id",
                ]
                st.dataframe(
                    segmented_customers[[c for c in display_cols if c in segmented_customers.columns]],
                    width="stretch",
                    hide_index=True,
                )

        with tab_prod:
            st.markdown("Historical product performance derived directly from loaded transactions and catalog.")
            prod_metrics = affinity_data["product_metrics"].sort_values("historical_revenue", ascending=False)
            st.dataframe(prod_metrics, width="stretch", hide_index=True)

        with tab_aff:
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("#### Segment-to-Product Affinity")
                seg_aff = affinity_data["segment_product_affinity"]
                if not seg_aff.empty:
                    seg_filter = st.selectbox(
                        "Filter by Customer Segment",
                        ["All"] + sorted(seg_aff["segment"].unique().tolist()),
                    )
                    filtered_aff = seg_aff if seg_filter == "All" else seg_aff[seg_aff["segment"] == seg_filter]
                    st.dataframe(
                        filtered_aff[
                            ["segment", "product_name", "category", "segment_units", "segment_buyers", "affinity_score"]
                        ].head(20),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("Insufficient transaction data to compute segment-product affinity.")

            with c_right:
                st.markdown("#### Frequently Co-Purchased Product Pairs")
                pairs_df = affinity_data["product_pairs"]
                if not pairs_df.empty:
                    st.dataframe(
                        pairs_df[
                            [
                                "product_a_name",
                                "product_b_name",
                                "co_occurrences",
                                "confidence_pct",
                                "lift",
                            ]
                        ].head(20),
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.info("No frequent product co-occurrences detected in current transactions.")

    # -------------------------------------------------------------------------
    # MODULE 3: INVENTORY & DEMAND INTELLIGENCE
    # -------------------------------------------------------------------------
    elif page == "Inventory & Demand":
        st.subheader("Inventory Health & Demand Intelligence")
        st.caption(
            "Note: Expected 30-day demand is a transparent historical moving-average estimate, "
            "not an unvalidated statistical forecast. Missing inventory records are explicitly flagged and restricted."
        )

        status_filter = st.multiselect(
            "Filter by Inventory Status",
            ["Overstocked", "Healthy", "Low Stock", "Critical Stock", "Missing / Unresolved"],
            default=["Overstocked", "Healthy", "Low Stock", "Critical Stock", "Missing / Unresolved"],
        )
        inv_view = inv_classified[inv_classified["inventory_status"].isin(status_filter)]

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Promo-Eligible Products", int(inv_classified["promo_eligible"].sum()))
        i2.metric("Overstocked Candidates", int((inv_classified["inventory_status"] == "Overstocked").sum()))
        i3.metric("Restricted (Low/Critical)", int(inv_classified["inventory_status"].isin(["Low Stock", "Critical Stock"]).sum()))
        i4.metric("Missing / Unresolved", int((inv_classified["inventory_status"] == "Missing / Unresolved").sum()))

        st.dataframe(
            inv_view[
                [
                    "product_id",
                    "product_name",
                    "category",
                    "available_stock",
                    "minimum_stock",
                    "avg_daily_sales",
                    "expected_30d_demand",
                    "inventory_coverage_days",
                    "demand_trend",
                    "inventory_status",
                    "promo_eligible",
                    "inventory_note",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

        st.plotly_chart(chart_inventory_coverage(inv_view), width="stretch")

        st.markdown("### Demand Trend & Regional Signals")
        st.dataframe(
            demand_df[
                [
                    "product_id",
                    "product_name",
                    "category",
                    "historical_units",
                    "recent_window_units",
                    "prior_window_units",
                    "trend_pct",
                    "demand_trend",
                    "demand_confidence",
                    "top_region",
                    "top_region_demand_index",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    # -------------------------------------------------------------------------
    # MODULE 4: AI PROMOTION RECOMMENDATION ENGINE
    # -------------------------------------------------------------------------
    elif page == "AI Recommendations":
        st.subheader("AI Promotion Recommendation Engine")
        st.info(f"**Active Scoring Formula:** {rec_result['formula_doc']}")

        tab_suitable, tab_excluded, tab_risks = st.tabs(
            [
                f"Recommended Promotions ({len(recs_df)})",
                f"Excluded / Restricted Products ({len(excl_df)})",
                f"Operational Risks ({len(risks_df)})",
            ]
        )

        with tab_suitable:
            if recs_df.empty:
                st.warning("No products meet both inventory and profit-margin constraints under current settings.")
            else:
                f1, f2 = st.columns(2)
                cats = ["All"] + sorted(recs_df["category"].unique().tolist())
                segs = ["All"] + sorted(recs_df["target_segment"].unique().tolist())
                sel_cat = f1.selectbox("Filter Category", cats)
                sel_seg = f2.selectbox("Filter Target Segment", segs)

                filtered_recs = recs_df.copy()
                if sel_cat != "All":
                    filtered_recs = filtered_recs[filtered_recs["category"] == sel_cat]
                if sel_seg != "All":
                    filtered_recs = filtered_recs[filtered_recs["target_segment"] == sel_seg]

                st.caption("Estimated campaign demand, revenue, and profit are projections subject to operational constraints.")
                for _, rec_row in filtered_recs.iterrows():
                    render_recommendation_card(rec_row, on_send_to_planner=_stage_recommendation_in_planner)

        with tab_excluded:
            st.markdown("Products below are **blocked from promotion** because they violate inventory or profitability constraints.")
            if excl_df.empty:
                st.success("All products satisfy current inventory and margin constraints.")
            else:
                st.dataframe(
                    excl_df[
                        [
                            "product_id",
                            "product_name",
                            "category",
                            "inventory_status",
                            "available_stock",
                            "minimum_stock",
                            "original_selling_price",
                            "cost_price",
                            "estimated_profit_margin",
                            "exclusion_reason",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

        with tab_risks:
            st.markdown("Automated operational warnings across inventory, profitability, overstock, demand confidence, and region fit.")
            if risks_df.empty:
                st.success("No operational risks flagged.")
            else:
                r_filter = st.multiselect(
                    "Filter Risk Level",
                    ["High", "Medium", "Low"],
                    default=["High", "Medium", "Low"],
                )
                st.dataframe(
                    risks_df[risks_df["risk_level"].isin(r_filter)],
                    width="stretch",
                    hide_index=True,
                )

        _render_ai_assistant(ai_context)

    # -------------------------------------------------------------------------
    # MODULE 5: CAMPAIGN PLANNER & APPROVAL
    # -------------------------------------------------------------------------
    elif page == "Campaign Planner":
        st.subheader("Campaign Planner & Approval Workflow")
        st.caption(
            "Create custom campaigns, review estimated financial impact and operational risks, "
            "and approve or reject proposals. Campaign statuses persist in SQLite."
        )

        with st.expander("Create / Propose New Campaign", expanded=False):
            p_options = products.set_index("product_id")["product_name"].to_dict()
            sel_pid = st.selectbox(
                "Select Product",
                options=list(p_options.keys()),
                format_func=lambda pid: f"{pid} — {p_options[pid]}",
            )
            prod_row = products[products["product_id"] == sel_pid].iloc[0]
            inv_row = inv_classified[inv_classified["product_id"] == sel_pid].iloc[0]
            dem_row = demand_df[demand_df["product_id"] == sel_pid].iloc[0]

            c_a, c_b, c_c = st.columns(3)
            seg_choices = sorted(segmented_customers["segment"].unique().tolist())
            loc_choices = ["All Locations"] + sorted(customers["location"].unique().tolist())
            sel_segment = c_a.selectbox("Target Customer Segment", seg_choices)
            sel_location = c_b.selectbox("Target Location", loc_choices)
            sel_discount = c_c.slider("Proposed Discount (%)", 0.0, 45.0, 15.0, 1.0)

            prof_check = evaluate_profitability(
                float(prod_row["selling_price"]),
                float(prod_row["cost_price"]),
                float(sel_discount),
                min_margin_pct=cfg["min_profit_margin"],
            )
            avail_val = inv_row["available_stock"]
            inv_status_val = str(inv_row["inventory_status"])
            promo_ok = bool(inv_row["promo_eligible"]) and prof_check["meets_margin_constraint"]

            est_dem = int(max(5, round(float(dem_row["avg_daily_sales"]) * 14.0 * (1.0 + sel_discount / 100.0))))
            if pd.notna(avail_val) and pd.notna(inv_row["minimum_stock"]):
                buffer = max(0, int(avail_val - inv_row["minimum_stock"]))
                est_dem = min(est_dem, buffer) if buffer > 0 else 0
            else:
                est_dem = 0

            est_rev = round(est_dem * prof_check["discounted_price"], 2)
            est_prof = round(est_dem * prof_check["profit_per_unit"], 2)

            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Discounted Price", f"₹{prof_check['discounted_price']:,.0f}")
            p2.metric("Profit Margin", f"{prof_check['profit_margin_pct']:.1f}%", delta=prof_check["profitability_status"])
            p3.metric("Inventory Status", inv_status_val)
            p4.metric("Est. Campaign Profit", f"₹{est_prof:,.0f}", delta=f"{est_dem} est. units")

            if not prof_check["meets_margin_constraint"]:
                st.error(
                    f"Profitability Constraint Violation: Margin ({prof_check['profit_margin_pct']:.1f}%) "
                    f"is below configured minimum ({cfg['min_profit_margin']:.1f}%)."
                )
            if not bool(inv_row["promo_eligible"]):
                st.error(f"Inventory Constraint Warning: {inv_row['inventory_note']}")

            if st.button(
                "Create Campaign Proposal",
                type="primary",
                disabled=not promo_ok,
                help="Blocked automatically if inventory or minimum profit margin constraints fail.",
            ):
                new_cid = create_campaign(
                    {
                        "product_id": sel_pid,
                        "product_name": prod_row["product_name"],
                        "category": prod_row["category"],
                        "customer_segment": sel_segment,
                        "location": sel_location,
                        "promotion_type": "Custom Planned Offer",
                        "discount_percentage": sel_discount,
                        "estimated_demand": est_dem,
                        "estimated_revenue": est_rev,
                        "estimated_profit": est_prof,
                        "estimated_margin_pct": prof_check["profit_margin_pct"],
                        "recommendation_score": 75.0,
                        "risk_summary": f"Inventory Status: {inv_status_val}",
                        "status": "Pending",
                        "reviewer_notes": "Created in Campaign Planner",
                        "source": "Manual Planner",
                    }
                )
                st.success(f"Campaign {new_cid} created as Pending.")
                st.rerun()

        st.divider()
        st.markdown("### Campaign Approval Queue")
        planned_campaigns_df = get_campaigns()
        if planned_campaigns_df.empty:
            st.info("No planned campaigns yet. Stage a recommendation or create a custom campaign above.")
        else:
            s_counts = planned_campaigns_df["status"].value_counts().to_dict()
            sc1, sc2, sc3 = st.columns(3)
            sc1.metric("Pending Review", s_counts.get("Pending", 0))
            sc2.metric("Approved", s_counts.get("Approved", 0))
            sc3.metric("Rejected", s_counts.get("Rejected", 0))

            status_filter = st.multiselect(
                "Filter Queue by Status",
                ["Pending", "Approved", "Rejected"],
                default=["Pending", "Approved", "Rejected"],
            )
            queue_df = planned_campaigns_df[planned_campaigns_df["status"].isin(status_filter)]

            for _, crow in queue_df.iterrows():
                badge = {"Approved": "✅ Approved", "Rejected": "❌ Rejected", "Pending": "⏳ Pending"}.get(
                    crow["status"], crow["status"]
                )
                with st.container(border=True):
                    h1, h2 = st.columns([3, 1])
                    h1.markdown(f"**{crow['campaign_id']} — {crow['product_name']}** ({crow['category']})")
                    h2.markdown(f"**Status:** {badge}")

                    d1, d2, d3, d4, d5 = st.columns(5)
                    d1.write(f"**Segment:** {crow['customer_segment']}")
                    d2.write(f"**Location:** {crow['location']}")
                    d3.write(f"**Discount:** {crow['discount_percentage']:.0f}%")
                    d4.write(f"**Est. Revenue:** ₹{crow['estimated_revenue']:,.0f}")
                    d5.write(f"**Est. Profit:** ₹{crow['estimated_profit']:,.0f} ({crow['estimated_margin_pct']:.1f}%)")

                    st.caption(f"Risk & Inventory Check: {crow['risk_summary']} | Source: {crow['source']} | Updated: {crow['updated_at']}")

                    note_key = f"note_{crow['campaign_id']}"
                    note_val = st.text_input(
                        "Reviewer Notes",
                        value=str(crow.get("reviewer_notes") or ""),
                        key=note_key,
                    )
                    b1, b2, b3 = st.columns([1, 1, 4])
                    if b1.button("Approve", key=f"app_{crow['campaign_id']}", type="primary"):
                        update_campaign_status(crow["campaign_id"], "Approved", note_val)
                        st.rerun()
                    if b2.button("Reject", key=f"rej_{crow['campaign_id']}"):
                        update_campaign_status(crow["campaign_id"], "Rejected", note_val)
                        st.rerun()


if __name__ == "__main__":
    main()
