"""Demand indicator and historical moving-average trend analysis for PromoMind AI.

Note: Demand estimates are transparent historical moving-average estimates
and trend indicators, not unvalidated statistical forecasts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_product_demand(
    transactions: pd.DataFrame,
    inventory: pd.DataFrame,
    products: pd.DataFrame | None = None,
    regional_demand: pd.DataFrame | None = None,
    window_days: int = 30,
) -> pd.DataFrame:
    """Estimate historical sales velocity, recent demand trends, and regional demand signals.

    Args:
        transactions: Cleaned transactions DataFrame.
        inventory: Cleaned inventory DataFrame.
        products: Optional products DataFrame (used for category lookup with regional demand).
        regional_demand: Optional regional demand DataFrame (location, category, demand_index).
        window_days: Rolling lookback window in days (default 30).

    Returns:
        DataFrame keyed by ``product_id`` with historical units, average daily sales,
        recent vs prior window units, trend percentage, ``demand_trend``,
        ``expected_30d_demand`` (moving-average estimate), and ``demand_confidence``.
    """
    base_pids = inventory[["product_id"]].drop_duplicates().copy()
    if products is not None and not products.empty:
        base_pids = products[["product_id", "product_name", "category"]].merge(
            base_pids, on="product_id", how="outer"
        )
    else:
        base_pids["product_name"] = base_pids["product_id"]
        base_pids["category"] = "Unknown"

    if transactions.empty:
        base_pids["historical_units"] = 0
        base_pids["avg_daily_sales"] = 0.0
        base_pids["recent_window_units"] = 0
        base_pids["prior_window_units"] = 0
        base_pids["trend_pct"] = 0.0
        base_pids["demand_trend"] = "Insufficient Data"
        base_pids["expected_30d_demand"] = 0.0
        base_pids["demand_confidence"] = "Low"
        base_pids["top_region"] = "All"
        base_pids["top_region_demand_index"] = 1.0
        return base_pids

    tx = transactions.copy()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"], errors="coerce")
    tx = tx.dropna(subset=["transaction_date"])

    min_date = tx["transaction_date"].min()
    max_date = tx["transaction_date"].max()
    total_span_days = max(1, int((max_date - min_date).days) + 1)

    recent_cutoff = max_date - pd.Timedelta(days=window_days - 1)
    prior_cutoff = recent_cutoff - pd.Timedelta(days=window_days)

    overall_agg = tx.groupby("product_id", as_index=False).agg(
        historical_units=("quantity", "sum"),
        order_count=("transaction_id", "nunique"),
    )
    recent_agg = (
        tx[tx["transaction_date"] >= recent_cutoff]
        .groupby("product_id", as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "recent_window_units"})
    )
    prior_agg = (
        tx[(tx["transaction_date"] >= prior_cutoff) & (tx["transaction_date"] < recent_cutoff)]
        .groupby("product_id", as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "prior_window_units"})
    )

    demand_df = (
        base_pids.merge(overall_agg, on="product_id", how="left")
        .merge(recent_agg, on="product_id", how="left")
        .merge(prior_agg, on="product_id", how="left")
    )
    for col in ["historical_units", "order_count", "recent_window_units", "prior_window_units"]:
        demand_df[col] = demand_df[col].fillna(0).astype(int)

    # Moving average daily sales weighted toward recent window when sufficient span exists
    overall_daily = demand_df["historical_units"] / float(total_span_days)
    recent_daily = demand_df["recent_window_units"] / float(min(window_days, total_span_days))
    demand_df["avg_daily_sales"] = np.where(
        total_span_days >= window_days,
        (0.6 * recent_daily + 0.4 * overall_daily),
        overall_daily,
    ).round(2)

    demand_df["expected_30d_demand"] = (demand_df["avg_daily_sales"] * 30.0).round(1)

    # Trend percentage: recent window vs prior window
    def _calc_trend(row: pd.Series) -> tuple[float, str]:
        if row["order_count"] < 5:
            return 0.0, "Insufficient Data"
        prior = row["prior_window_units"]
        recent = row["recent_window_units"]
        if prior == 0:
            if recent > 0:
                return 100.0, "Increasing"
            return 0.0, "Insufficient Data"
        pct = ((recent - prior) / prior) * 100.0
        if pct >= 12.0:
            label = "Increasing"
        elif pct <= -12.0:
            label = "Decreasing"
        else:
            label = "Stable"
        return round(pct, 1), label

    trends = demand_df.apply(_calc_trend, axis=1)
    demand_df["trend_pct"] = [t[0] for t in trends]
    demand_df["demand_trend"] = [t[1] for t in trends]

    demand_df["demand_confidence"] = np.select(
        [demand_df["order_count"] >= 20, demand_df["order_count"] >= 8],
        ["High", "Moderate"],
        default="Low",
    )

    # Enrich with strongest regional demand signal per category if available
    if regional_demand is not None and not regional_demand.empty:
        top_reg = (
            regional_demand.sort_values("demand_index", ascending=False)
            .drop_duplicates(subset=["category"])
            .rename(
                columns={
                    "location": "top_region",
                    "demand_index": "top_region_demand_index",
                }
            )
        )
        cols = [c for c in ["category", "top_region", "top_region_demand_index", "seasonal_factor"] if c in top_reg.columns]
        demand_df = demand_df.merge(top_reg[cols], on="category", how="left")
        demand_df["top_region"] = demand_df["top_region"].fillna("All")
        demand_df["top_region_demand_index"] = demand_df["top_region_demand_index"].fillna(1.0).round(2)
    else:
        demand_df["top_region"] = "All"
        demand_df["top_region_demand_index"] = 1.0

    return demand_df.reset_index(drop=True)
