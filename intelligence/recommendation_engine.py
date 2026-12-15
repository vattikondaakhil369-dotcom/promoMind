"""Weighted, constraint-aware AI Promotion Recommendation Engine for PromoMind AI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from intelligence.demand_analysis import estimate_product_demand
from intelligence.product_affinity import analyze_product_affinity
from intelligence.profitability import (
    DEFAULT_MIN_PROFIT_MARGIN,
    calculate_discounted_price,
    calculate_profit,
    calculate_profit_margin,
    evaluate_profitability,
)
from intelligence.segmentation import segment_customers
from modules.inventory import classify_inventory

DEFAULT_WEIGHTS: dict[str, float] = {
    "customer_relevance": 0.25,
    "inventory_suitability": 0.20,
    "demand_opportunity": 0.15,
    "product_affinity": 0.15,
    "profitability": 0.15,
    "campaign_history": 0.10,
}

DEFAULT_CONFIG: dict[str, Any] = {
    "min_profit_margin": DEFAULT_MIN_PROFIT_MARGIN,
    "max_discount_pct": 30.0,
    "low_stock_coverage_days": 14.0,
    "overstock_multiplier": 3.0,
    "weights": DEFAULT_WEIGHTS,
}


def _normalize_weights(weights: dict[str, float] | None) -> dict[str, float]:
    merged = {**DEFAULT_WEIGHTS, **(weights or {})}
    total = sum(max(0.0, float(v)) for v in merged.values())
    if total <= 0:
        return DEFAULT_WEIGHTS.copy()
    return {k: max(0.0, float(v)) / total for k, v in merged.items()}


def generate_recommendations(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    transactions: pd.DataFrame,
    inventory: pd.DataFrame,
    campaigns: pd.DataFrame,
    regional_demand: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate explainable, inventory- and margin-constrained promotion recommendations.

    Return structure:
        {
            "recommendations": DataFrame of suitable promotions sorted by recommendation_score desc,
            "excluded": DataFrame of products blocked by inventory or margin constraints,
            "all_evaluated": Combined DataFrame of all products evaluated,
            "formula_doc": Transparent scoring formula description,
            "config": Active configuration dictionary,
        }
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    weights = _normalize_weights(cfg.get("weights"))
    min_margin = float(cfg.get("min_profit_margin", DEFAULT_MIN_PROFIT_MARGIN))
    max_discount = float(cfg.get("max_discount_pct", 30.0))
    low_cov_days = float(cfg.get("low_stock_coverage_days", 14.0))
    overstock_mult = float(cfg.get("overstock_multiplier", 3.0))

    if products.empty:
        empty_df = pd.DataFrame()
        return {
            "recommendations": empty_df,
            "excluded": empty_df,
            "all_evaluated": empty_df,
            "formula_doc": "No products available to evaluate.",
            "config": cfg,
        }

    # Upstream intelligence tables
    segmented_cust = segment_customers(transactions, customers, products=products)
    affinity_res = analyze_product_affinity(transactions, products, customers=segmented_cust)
    seg_prod_affinity = affinity_res["segment_product_affinity"]
    product_pairs = affinity_res["product_pairs"]

    demand_df = estimate_product_demand(
        transactions, inventory, products=products, regional_demand=regional_demand
    )
    inv_df = classify_inventory(
        inventory,
        transactions,
        demand_df=demand_df,
        products=products,
        overstock_multiplier=overstock_mult,
        low_stock_coverage_days=low_cov_days,
    )

    # Historical campaign performance by product
    camp_perf = pd.DataFrame(columns=["product_id", "past_campaigns", "avg_conversions", "avg_camp_revenue"])
    if campaigns is not None and not campaigns.empty:
        camp_perf = campaigns.groupby("product_id", as_index=False).agg(
            past_campaigns=("campaign_id", "count"),
            avg_conversions=("conversions", "mean"),
            avg_camp_revenue=("revenue", "mean"),
        )

    # Regional location purchase preference per category (from transactions + regional_demand)
    loc_pref_map: dict[str, tuple[str, float]] = {}
    if regional_demand is not None and not regional_demand.empty:
        for cat, grp in regional_demand.groupby("category"):
            best = grp.sort_values("demand_index", ascending=False).iloc[0]
            loc_pref_map[str(cat)] = (str(best["location"]), float(best["demand_index"]))
    elif not transactions.empty and "location" in segmented_cust.columns:
        tx_loc = transactions.merge(
            segmented_cust[["customer_id", "location"]], on="customer_id", how="inner"
        ).merge(products[["product_id", "category"]], on="product_id", how="left")
        if not tx_loc.empty:
            loc_agg = tx_loc.groupby(["category", "location"], as_index=False)["quantity"].sum()
            for cat, grp in loc_agg.groupby("category"):
                best = grp.sort_values("quantity", ascending=False).iloc[0]
                loc_pref_map[str(cat)] = (str(best["location"]), 1.15)

    # Co-occurrence companion lookup
    companion_map: dict[str, str] = {}
    if not product_pairs.empty:
        for row in product_pairs.itertuples():
            companion_map.setdefault(row.product_a_id, row.product_b_name)
            companion_map.setdefault(row.product_b_id, row.product_a_name)

    inv_lookup = inv_df.set_index("product_id").to_dict("index")
    dem_lookup = demand_df.set_index("product_id").to_dict("index")
    camp_lookup = camp_perf.set_index("product_id").to_dict("index") if not camp_perf.empty else {}

    # Candidate discount grid
    candidate_discounts = [d for d in [5.0, 10.0, 15.0, 20.0, 25.0, 30.0] if d <= max_discount]
    if not candidate_discounts:
        candidate_discounts = [min(10.0, max_discount)]

    evaluated_rows: list[dict[str, Any]] = []

    for prod in products.itertuples():
        pid = str(prod.product_id)
        pname = str(prod.product_name)
        cat = str(prod.category)
        cost = float(prod.cost_price)
        price = float(prod.selling_price)

        inv_info = inv_lookup.get(pid, {})
        dem_info = dem_lookup.get(pid, {})
        camp_info = camp_lookup.get(pid, {})

        avail_stock = inv_info.get("available_stock", np.nan)
        min_stock = inv_info.get("minimum_stock", np.nan)
        inv_status = str(inv_info.get("inventory_status", "Missing / Unresolved"))
        inv_cov = inv_info.get("inventory_coverage_days", None)
        promo_eligible = bool(inv_info.get("promo_eligible", False))

        hist_units = int(dem_info.get("historical_units", 0) or 0)
        avg_daily = float(dem_info.get("avg_daily_sales", 0.0) or 0.0)
        exp_30d = float(dem_info.get("expected_30d_demand", 0.0) or 0.0)
        demand_trend = str(dem_info.get("demand_trend", "Insufficient Data"))

        # Determine top matching customer segment via observed affinity
        target_segment = "Loyal"
        affinity_score = 45.0
        if not seg_prod_affinity.empty:
            prod_aff = seg_prod_affinity[seg_prod_affinity["product_id"] == pid]
            if not prod_aff.empty:
                if inv_status == "Overstocked":
                    # Overstocked items prioritize Discount-Sensitive or top affinity segment
                    disc_match = prod_aff[prod_aff["segment"] == "Discount-Sensitive"]
                    if not disc_match.empty and float(disc_match.iloc[0]["affinity_score"]) >= 25.0:
                        best_seg_row = disc_match.iloc[0]
                    else:
                        best_seg_row = prod_aff.sort_values("affinity_score", ascending=False).iloc[0]
                else:
                    best_seg_row = prod_aff.sort_values("affinity_score", ascending=False).iloc[0]
                target_segment = str(best_seg_row["segment"])
                affinity_score = float(best_seg_row["affinity_score"])

        # Recommended location
        rec_loc, reg_index = loc_pref_map.get(cat, ("All Locations", 1.0))

        # Select optimal valid discount respecting min_margin
        valid_discounts = [
            d for d in candidate_discounts if evaluate_profitability(price, cost, d, min_margin)["meets_margin_constraint"]
        ]

        if not valid_discounts:
            # Even minimum discount violates margin constraint
            test_disc = candidate_discounts[0]
            prof_eval = evaluate_profitability(price, cost, test_disc, min_margin)
            chosen_discount = test_disc
            margin_ok = False
        else:
            margin_ok = True
            if inv_status == "Overstocked":
                # Pick highest commercially viable discount (capped at 25-30%) to accelerate clearance
                chosen_discount = max(valid_discounts)
            elif target_segment == "Discount-Sensitive":
                preferred_pool = [d for d in valid_discounts if 15.0 <= d <= 25.0]
                chosen_discount = preferred_pool[0] if preferred_pool else max(valid_discounts)
            elif target_segment == "High-Value":
                preferred_pool = [d for d in valid_discounts if 10.0 <= d <= 15.0]
                chosen_discount = preferred_pool[0] if preferred_pool else min(valid_discounts)
            else:
                preferred_pool = [d for d in valid_discounts if 10.0 <= d <= 20.0]
                chosen_discount = preferred_pool[0] if preferred_pool else valid_discounts[0]
            prof_eval = evaluate_profitability(price, cost, chosen_discount, min_margin)

        discounted_price = prof_eval["discounted_price"]
        unit_profit = prof_eval["profit_per_unit"]
        margin_pct = prof_eval["profit_margin_pct"]
        profitability_status = prof_eval["profitability_status"]

        # Estimated promotional campaign demand (14-day campaign uplift bounded by sellable stock)
        base_14d = max(5.0, avg_daily * 14.0)
        uplift_multiplier = 1.0 + (chosen_discount / 100.0) * 1.4
        if reg_index > 1.0:
            uplift_multiplier *= min(1.3, reg_index)
        raw_est_demand = round(base_14d * uplift_multiplier, 0)

        if pd.notna(avail_stock) and pd.notna(min_stock):
            sellable_buffer = max(0.0, float(avail_stock) - float(min_stock))
            est_demand = int(min(raw_est_demand, sellable_buffer)) if sellable_buffer > 0 else int(raw_est_demand)
        else:
            sellable_buffer = 0.0
            est_demand = 0

        est_campaign_revenue = round(est_demand * discounted_price, 2)
        est_campaign_profit = round(est_demand * unit_profit, 2)

        # Weighted Factor Scoring (each factor on 0-100 scale)
        # 1. Customer relevance (affinity + segment responsiveness)
        cust_rel_score = min(100.0, max(20.0, affinity_score * 1.15))

        # 2. Inventory suitability
        if inv_status == "Overstocked":
            inv_score = 95.0
        elif inv_status == "Healthy":
            inv_score = 80.0
        elif inv_status == "Low Stock":
            inv_score = 20.0
        else:
            inv_score = 0.0

        # 3. Demand opportunity (demand trend + regional demand index)
        trend_bonus = {"Increasing": 85.0, "Stable": 68.0, "Decreasing": 52.0}.get(demand_trend, 40.0)
        if inv_status == "Overstocked" and demand_trend in ("Stable", "Decreasing"):
            trend_bonus = 78.0  # Promotional opportunity to stimulate slow stock
        reg_bonus = min(100.0, max(40.0, reg_index * 65.0))
        demand_score = round(0.55 * trend_bonus + 0.45 * reg_bonus, 1)

        # 4. Product affinity (basket co-occurrence + segment affinity)
        has_companion = pid in companion_map
        prod_aff_score = min(100.0, affinity_score * 0.85 + (20.0 if has_companion else 5.0))

        # 5. Profitability
        if not margin_ok:
            prof_score = max(0.0, margin_pct * 1.5)
        else:
            prof_score = min(100.0, max(30.0, margin_pct * 1.9))

        # 6. Campaign history
        past_camps = int(camp_info.get("past_campaigns", 0) or 0)
        avg_conv = float(camp_info.get("avg_conversions", 0.0) or 0.0)
        if past_camps > 0:
            camp_score = min(100.0, 55.0 + avg_conv * 0.45)
        else:
            camp_score = 55.0  # Neutral baseline when no prior campaign exists

        weighted_score = round(
            weights["customer_relevance"] * cust_rel_score
            + weights["inventory_suitability"] * inv_score
            + weights["demand_opportunity"] * demand_score
            + weights["product_affinity"] * prod_aff_score
            + weights["profitability"] * prof_score
            + weights["campaign_history"] * camp_score,
            1,
        )

        # Business constraint overrides (hard rules override score)
        is_suitable = True
        exclusion_reasons: list[str] = []

        if inv_status == "Missing / Unresolved":
            is_suitable = False
            exclusion_reasons.append("Missing or unresolved inventory record.")
        elif not promo_eligible:
            is_suitable = False
            exclusion_reasons.append(
                f"Inventory is {inv_status} ({int(avail_stock)} units vs {int(min_stock)} min threshold); promotion restricted."
            )

        if not margin_ok:
            is_suitable = False
            exclusion_reasons.append(
                f"Discounted profit margin ({margin_pct:.1f}%) falls below minimum constraint ({min_margin:.1f}%)."
            )

        if is_suitable and sellable_buffer < 10:
            is_suitable = False
            exclusion_reasons.append(
                f"Insufficient sellable buffer above safety stock ({int(sellable_buffer)} units)."
            )

        # Inventory risk label for summary display
        if inv_status in ("Critical Stock", "Missing / Unresolved"):
            inv_risk = "High"
        elif inv_status == "Low Stock" or (pd.notna(inv_cov) and inv_cov < low_cov_days * 1.4):
            inv_risk = "Medium"
        else:
            inv_risk = "Low"

        # Promotion type selection
        if not is_suitable:
            promo_type = "Restricted / Excluded"
        elif inv_status == "Overstocked":
            promo_type = "Clearance / Excess Stock Offer"
        elif has_companion and target_segment in ("High-Value", "Loyal"):
            promo_type = "Bundle & Cross-Sell"
        elif reg_index >= 1.25:
            promo_type = "Regional Demand Boost"
        else:
            promo_type = "Personalized Segment Offer"

        companion_txt = (
            f" Frequently co-purchased with {companion_map[pid]}."
            if pid in companion_map
            else ""
        )

        if is_suitable:
            explanation = (
                f"{pname} is recommended for {target_segment} customers in {rec_loc} "
                f"(regional demand index {reg_index:.2f}). Inventory is {inv_status} "
                f"({int(avail_stock)} units available vs {int(min_stock)} minimum), "
                f"supporting an estimated {est_demand} campaign units at a {chosen_discount:.0f}% discount "
                f"(₹{discounted_price:,.0f} price, ₹{unit_profit:,.0f} profit/unit, {margin_pct:.1f}% margin)."
                f"{companion_txt}"
            )
        else:
            explanation = (
                f"{pname} is excluded from promotion: {' '.join(exclusion_reasons)} "
                f"(Base price ₹{price:,.0f}, cost ₹{cost:,.0f}, current stock status: {inv_status})."
            )

        evaluated_rows.append(
            {
                "product_id": pid,
                "product_name": pname,
                "category": cat,
                "target_segment": target_segment,
                "recommended_location": rec_loc,
                "regional_demand_index": round(reg_index, 2),
                "promotion_type": promo_type,
                "suggested_discount_pct": chosen_discount,
                "available_stock": None if pd.isna(avail_stock) else int(avail_stock),
                "minimum_stock": None if pd.isna(min_stock) else int(min_stock),
                "inventory_status": inv_status,
                "inventory_coverage_days": inv_cov,
                "historical_units": hist_units,
                "demand_trend": demand_trend,
                "estimated_demand": est_demand,
                "cost_price": round(cost, 2),
                "original_selling_price": round(price, 2),
                "discounted_price": discounted_price,
                "estimated_profit_per_unit": unit_profit,
                "estimated_profit_margin": margin_pct,
                "estimated_campaign_revenue": est_campaign_revenue,
                "estimated_campaign_profit": est_campaign_profit,
                "inventory_risk": inv_risk,
                "profitability_status": profitability_status,
                "recommendation_score": weighted_score if is_suitable else min(weighted_score, 39.9),
                "score_breakdown": {
                    "Customer Relevance": round(cust_rel_score, 1),
                    "Inventory Suitability": round(inv_score, 1),
                    "Demand Opportunity": round(demand_score, 1),
                    "Product Affinity": round(prod_aff_score, 1),
                    "Profitability": round(prof_score, 1),
                    "Campaign History": round(camp_score, 1),
                },
                "is_suitable": is_suitable,
                "exclusion_reason": " ".join(exclusion_reasons),
                "explanation": explanation,
            }
        )

    all_df = pd.DataFrame(evaluated_rows).sort_values(
        ["is_suitable", "recommendation_score"], ascending=[False, False]
    ).reset_index(drop=True)
    recs_df = all_df[all_df["is_suitable"]].reset_index(drop=True)
    excl_df = all_df[~all_df["is_suitable"]].reset_index(drop=True)

    formula_doc = (
        "Recommendation Score = "
        f"{weights['customer_relevance']:.2f}×Customer_Relevance + "
        f"{weights['inventory_suitability']:.2f}×Inventory_Suitability + "
        f"{weights['demand_opportunity']:.2f}×Demand_Opportunity + "
        f"{weights['product_affinity']:.2f}×Product_Affinity + "
        f"{weights['profitability']:.2f}×Profitability + "
        f"{weights['campaign_history']:.2f}×Campaign_History. "
        f"Hard overrides block promotions if inventory is Missing/Critical/Low or margin < {min_margin:.1f}%."
    )

    return {
        "recommendations": recs_df,
        "excluded": excl_df,
        "all_evaluated": all_df,
        "formula_doc": formula_doc,
        "config": cfg,
    }
