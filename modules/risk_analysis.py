"""Operational risk detection and mitigation engine for PromoMind AI."""

from __future__ import annotations

import pandas as pd


def analyze_campaign_risks(
    recommendations: pd.DataFrame,
    inventory: pd.DataFrame,
    demand: pd.DataFrame,
    regional_demand: pd.DataFrame | None = None,
    min_profit_margin: float = 15.0,
) -> pd.DataFrame:
    """Identify operational, inventory, profitability, demand, and regional risks.

    Returns DataFrame with columns:
    ``product_id``, ``product_name``, ``risk_category``, ``risk_level``,
    ``reason``, ``suggested_action``.
    """
    risks: list[dict[str, str]] = []

    rec_lookup = (
        recommendations.set_index("product_id").to_dict("index")
        if recommendations is not None and not recommendations.empty
        else {}
    )
    dem_lookup = (
        demand.set_index("product_id").to_dict("index")
        if demand is not None and not demand.empty
        else {}
    )

    # Regional lookup for mismatch verification
    reg_lookup: dict[tuple[str, str], float] = {}
    if regional_demand is not None and not regional_demand.empty:
        for row in regional_demand.itertuples():
            reg_lookup[(str(row.location), str(row.category))] = float(row.demand_index)

    for inv_row in inventory.itertuples():
        pid = str(inv_row.product_id)
        rec = rec_lookup.get(pid, {})
        dem = dem_lookup.get(pid, {})
        pname = str(rec.get("product_name") or dem.get("product_name") or pid)
        category = str(rec.get("category") or dem.get("category") or "Unknown")

        inv_status = str(getattr(inv_row, "inventory_status", "Unknown"))
        avail = getattr(inv_row, "available_stock", None)
        min_stock = getattr(inv_row, "minimum_stock", None)
        cov_days = getattr(inv_row, "inventory_coverage_days", None)
        est_demand = float(rec.get("estimated_demand", 0.0) or 0.0)

        # 1. Inventory Risk
        if inv_status == "Missing / Unresolved" or pd.isna(avail):
            risks.append(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "risk_category": "Inventory Risk",
                    "risk_level": "High",
                    "reason": "Inventory stock count is missing or unresolved in inventory records.",
                    "suggested_action": "Audit warehouse stock before enabling any promotional campaign.",
                }
            )
        elif inv_status in ("Critical Stock", "Low Stock"):
            cov_str = f"{cov_days:.1f} days" if cov_days is not None and not pd.isna(cov_days) else "N/A"
            risks.append(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "risk_category": "Inventory Risk",
                    "risk_level": "High" if inv_status == "Critical Stock" else "Medium",
                    "reason": (
                        f"{inv_status}: {int(avail)} units available (min threshold {int(min_stock)}, "
                        f"coverage {cov_str}); cannot sustain promotional uplift."
                    ),
                    "suggested_action": "Restrict discounting and trigger replenishment order prior to promotion.",
                }
            )
        elif pd.notna(avail) and pd.notna(min_stock) and est_demand > (float(avail) - float(min_stock)):
            risks.append(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "risk_category": "Inventory Risk",
                    "risk_level": "Medium",
                    "reason": (
                        f"Estimated campaign demand ({int(est_demand)} units) approaches sellable buffer "
                        f"above safety stock ({int(avail - min_stock)} units)."
                    ),
                    "suggested_action": "Cap promotional voucher quantity or shorten campaign duration.",
                }
            )

        # 2. Overstock Risk
        if inv_status == "Overstocked":
            exp_30d = float(dem.get("expected_30d_demand", 0.0) or 0.0)
            risks.append(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "risk_category": "Overstock Risk",
                    "risk_level": "Medium",
                    "reason": (
                        f"Available stock ({int(avail)} units) significantly exceeds 30-day moving-average "
                        f"demand ({exp_30d:.0f} units), tying up working capital."
                    ),
                    "suggested_action": "Prioritize targeted clearance discount or cross-sell bundle.",
                }
            )

        # 3. Profitability Risk
        if rec:
            margin_pct = float(rec.get("estimated_profit_margin", 0.0) or 0.0)
            disc_pct = float(rec.get("suggested_discount_pct", 0.0) or 0.0)
            if margin_pct < min_profit_margin:
                risks.append(
                    {
                        "product_id": pid,
                        "product_name": pname,
                        "risk_category": "Profitability Risk",
                        "risk_level": "High",
                        "reason": (
                            f"At {disc_pct:.0f}% discount, estimated margin ({margin_pct:.1f}%) violates "
                            f"the minimum {min_profit_margin:.1f}% threshold."
                        ),
                        "suggested_action": "Block discount or switch to non-discount value bundle.",
                    }
                )
            elif margin_pct < min_profit_margin + 5.0 and bool(rec.get("is_suitable", False)):
                risks.append(
                    {
                        "product_id": pid,
                        "product_name": pname,
                        "risk_category": "Profitability Risk",
                        "risk_level": "Low",
                        "reason": (
                            f"Estimated margin ({margin_pct:.1f}%) is within 5% of minimum threshold "
                            f"({min_profit_margin:.1f}%)."
                        ),
                        "suggested_action": "Monitor realized conversion cost and avoid deeper markdowns.",
                    }
                )

        # 4. Demand Risk
        conf = str(dem.get("demand_confidence", "Low"))
        trend = str(dem.get("demand_trend", "Insufficient Data"))
        if conf == "Low" or trend == "Insufficient Data":
            risks.append(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "risk_category": "Demand Risk",
                    "risk_level": "Medium",
                    "reason": f"Demand estimate confidence is {conf} ({trend}); limited historical orders.",
                    "suggested_action": "Run small A/B test before scaling regional promotional spend.",
                }
            )
        elif trend == "Decreasing":
            risks.append(
                {
                    "product_id": pid,
                    "product_name": pname,
                    "risk_category": "Demand Risk",
                    "risk_level": "Low",
                    "reason": "Recent 30-day sales trend is decreasing compared to prior 30-day window.",
                    "suggested_action": "Pair discount with personalized outreach to high-affinity buyers.",
                }
            )

        # 5. Regional Mismatch
        if rec and reg_lookup:
            rec_loc = str(rec.get("recommended_location", "All Locations"))
            if rec_loc != "All Locations":
                idx = reg_lookup.get((rec_loc, category))
                if idx is None or idx < 0.95:
                    risks.append(
                        {
                            "product_id": pid,
                            "product_name": pname,
                            "risk_category": "Regional Mismatch",
                            "risk_level": "Medium",
                            "reason": (
                                f"Target region '{rec_loc}' shows weak or missing demand signal for '{category}' "
                                f"(index={idx if idx is not None else 'N/A'})."
                            ),
                            "suggested_action": "Reallocate campaign budget to higher-demand cities.",
                        }
                    )

    if not risks:
        return pd.DataFrame(
            columns=["product_id", "product_name", "risk_category", "risk_level", "reason", "suggested_action"]
        )

    level_order = {"High": 0, "Medium": 1, "Low": 2}
    risk_df = pd.DataFrame(risks)
    risk_df["_ord"] = risk_df["risk_level"].map(level_order).fillna(3)
    risk_df = risk_df.sort_values(["_ord", "risk_category", "product_id"]).drop(columns=["_ord"]).reset_index(drop=True)
    return risk_df
