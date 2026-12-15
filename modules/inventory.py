"""Inventory classification and promotional eligibility rules for PromoMind AI."""

from __future__ import annotations

import numpy as np
import pandas as pd

from intelligence.demand_analysis import estimate_product_demand
from intelligence.profitability import calculate_inventory_coverage


def classify_inventory(
    inventory: pd.DataFrame,
    transactions: pd.DataFrame,
    demand_df: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
    overstock_multiplier: float = 3.0,
    low_stock_coverage_days: float = 14.0,
) -> pd.DataFrame:
    """Classify inventory status using transparent, configurable rules.

    Statuses:
    - ``Missing / Unresolved``: missing or negative stock values (never fabricated).
    - ``Critical Stock``: available_stock <= minimum_stock or 0.
    - ``Low Stock``: available_stock <= 1.5 * minimum_stock OR coverage < ``low_stock_coverage_days``.
    - ``Overstocked``: available_stock >= max(minimum_stock * ``overstock_multiplier``, expected_30d_demand * 1.8).
    - ``Healthy``: sufficient stock without excessive surplus.
    """
    inv = inventory.copy()
    if demand_df is None or demand_df.empty:
        demand_df = estimate_product_demand(transactions, inv, products=products)

    demand_cols = [
        c
        for c in [
            "product_id",
            "product_name",
            "category",
            "historical_units",
            "avg_daily_sales",
            "expected_30d_demand",
            "demand_trend",
            "demand_confidence",
        ]
        if c in demand_df.columns
    ]
    merged = inv.merge(demand_df[demand_cols], on="product_id", how="left")
    merged["avg_daily_sales"] = merged["avg_daily_sales"].fillna(0.0)
    merged["expected_30d_demand"] = merged["expected_30d_demand"].fillna(0.0)
    merged["historical_units"] = merged["historical_units"].fillna(0).astype(int)

    if products is not None and not products.empty and "product_name" not in merged.columns:
        merged = merged.merge(
            products[["product_id", "product_name", "category"]], on="product_id", how="left"
        )

    coverages = []
    statuses = []
    eligible = []
    reasons = []

    for row in merged.itertuples():
        avail = getattr(row, "available_stock", np.nan)
        min_stock = getattr(row, "minimum_stock", np.nan)
        avg_daily = float(getattr(row, "avg_daily_sales", 0.0) or 0.0)
        exp_30d = float(getattr(row, "expected_30d_demand", 0.0) or 0.0)

        if pd.isna(avail) or pd.isna(min_stock) or avail < 0 or min_stock < 0:
            coverages.append(None)
            statuses.append("Missing / Unresolved")
            eligible.append(False)
            reasons.append("Missing or invalid stock record; cannot safely promote until reconciled.")
            continue

        cov = calculate_inventory_coverage(avail, avg_daily)
        coverages.append(cov)

        if avail <= 0 or avail <= min_stock:
            statuses.append("Critical Stock")
            eligible.append(False)
            reasons.append(
                f"Available stock ({int(avail)}) is at or below minimum threshold ({int(min_stock)}); restrict promotions."
            )
        elif avail <= min_stock * 1.5 or (cov is not None and cov < low_stock_coverage_days):
            statuses.append("Low Stock")
            eligible.append(False)
            cov_txt = f"{cov:.1f} days" if cov is not None else "N/A"
            reasons.append(
                f"Low buffer ({int(avail)} units, {cov_txt} coverage vs {low_stock_coverage_days:.0f}-day minimum); restrict aggressive discounts."
            )
        elif avail >= max(min_stock * overstock_multiplier, exp_30d * 1.8):
            statuses.append("Overstocked")
            eligible.append(True)
            reasons.append(
                f"Surplus inventory ({int(avail)} units vs {exp_30d:.0f} est. 30-day demand); strong candidate for clearance/bundle promotion."
            )
        else:
            statuses.append("Healthy")
            eligible.append(True)
            reasons.append(
                f"Healthy stock ({int(avail)} units) supports targeted promotional campaigns."
            )

    merged["inventory_coverage_days"] = coverages
    merged["inventory_status"] = statuses
    merged["promo_eligible"] = eligible
    merged["inventory_note"] = reasons
    return merged.reset_index(drop=True)
