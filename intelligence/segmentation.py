"""RFM and lightweight clustering customer segmentation for PromoMind AI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


SEGMENT_DESCRIPTIONS = {
    "High-Value": "Frequent, recent, high-spend buyers responsive to value-added or moderate offers.",
    "Loyal": "Consistent repeat shoppers with strong engagement across categories.",
    "Discount-Sensitive": "Active buyers who predominantly convert during promotional markdowns.",
    "New": "Recently acquired customers with 1-3 orders; ideal for onboarding bundles.",
    "Inactive": "Lapsed customers with high recency days; candidates for selective win-back offers.",
}


def segment_customers(
    transactions: pd.DataFrame,
    customers: pd.DataFrame,
    products: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Analyze customer purchasing behavior via RFM metrics and optional K-Means clustering.

    Args:
        transactions: Cleaned transactions DataFrame.
        customers: Cleaned customers DataFrame.
        products: Optional products DataFrame to enrich preferred category and discount sensitivity.

    Returns:
        Customer-level DataFrame containing RFM metrics, derived ``segment``,
        ``rfm_score``, ``cluster_id``, ``preferred_category``, and ``discount_sensitivity``.
    """
    cust = customers.copy()
    if cust.empty:
        return cust

    tx = transactions.copy()
    if tx.empty:
        cust["recency_days"] = np.nan
        cust["frequency"] = 0
        cust["monetary"] = 0.0
        cust["avg_order_value"] = 0.0
        cust["discount_sensitivity"] = 0.0
        cust["preferred_category"] = "Unknown"
        cust["rfm_score"] = 0.0
        cust["cluster_id"] = -1
        if "segment" not in cust.columns:
            cust["segment"] = "Inactive"
        return cust

    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"], errors="coerce")
    if "line_revenue" not in tx.columns:
        tx["line_revenue"] = tx["quantity"] * tx["selling_price"]

    ref_date = tx["transaction_date"].max() + pd.Timedelta(days=1)

    if products is not None and not products.empty:
        tx_prod = tx.merge(
            products[["product_id", "category", "selling_price"]].rename(
                columns={"selling_price": "catalog_price"}
            ),
            on="product_id",
            how="left",
        )
        tx_prod["is_discounted_buy"] = (
            tx_prod["selling_price"] < tx_prod["catalog_price"] * 0.97
        ).astype(float)
    else:
        tx_prod = tx.copy()
        tx_prod["category"] = "General"
        tx_prod["is_discounted_buy"] = 0.0

    rfm = tx_prod.groupby("customer_id", as_index=False).agg(
        last_purchase=("transaction_date", "max"),
        first_purchase=("transaction_date", "min"),
        frequency=("transaction_id", "nunique"),
        total_units=("quantity", "sum"),
        monetary=("line_revenue", "sum"),
        discount_sensitivity=("is_discounted_buy", "mean"),
    )
    rfm["recency_days"] = (ref_date - rfm["last_purchase"]).dt.days.astype(int)
    rfm["avg_order_value"] = np.where(
        rfm["frequency"] > 0, rfm["monetary"] / rfm["frequency"], 0.0
    ).round(2)
    rfm["monetary"] = rfm["monetary"].round(2)
    rfm["discount_sensitivity"] = (rfm["discount_sensitivity"] * 100.0).round(1)

    # Preferred category per customer
    cat_pref = (
        tx_prod.groupby(["customer_id", "category"], as_index=False)["line_revenue"]
        .sum()
        .sort_values(["customer_id", "line_revenue"], ascending=[True, False])
        .drop_duplicates(subset=["customer_id"])
        .rename(columns={"category": "preferred_category"})
    )

    merged = cust.merge(rfm, on="customer_id", how="left").merge(
        cat_pref[["customer_id", "preferred_category"]], on="customer_id", how="left"
    )
    merged["frequency"] = merged["frequency"].fillna(0).astype(int)
    merged["total_units"] = merged["total_units"].fillna(0).astype(int)
    merged["monetary"] = merged["monetary"].fillna(0.0)
    merged["avg_order_value"] = merged["avg_order_value"].fillna(0.0)
    merged["discount_sensitivity"] = merged["discount_sensitivity"].fillna(0.0)
    merged["recency_days"] = merged["recency_days"].fillna(999).astype(int)
    merged["preferred_category"] = merged["preferred_category"].fillna("Unknown")

    # Compute transparent 1-5 RFM quantile scores
    active_mask = merged["frequency"] > 0
    merged["rfm_score"] = 1.0
    if active_mask.sum() >= 5:
        r_rank = merged.loc[active_mask, "recency_days"].rank(method="first", ascending=False)
        f_rank = merged.loc[active_mask, "frequency"].rank(method="first", ascending=True)
        m_rank = merged.loc[active_mask, "monetary"].rank(method="first", ascending=True)
        r_q = pd.qcut(r_rank, q=min(5, int(active_mask.sum())), labels=False, duplicates="drop") + 1
        f_q = pd.qcut(f_rank, q=min(5, int(active_mask.sum())), labels=False, duplicates="drop") + 1
        m_q = pd.qcut(m_rank, q=min(5, int(active_mask.sum())), labels=False, duplicates="drop") + 1
        merged.loc[active_mask, "rfm_score"] = ((r_q + f_q + m_q) / 3.0).round(2)

    # Lightweight K-Means clustering when dataset supports it (>= 15 active customers)
    merged["cluster_id"] = -1
    if active_mask.sum() >= 15:
        features = merged.loc[
            active_mask, ["recency_days", "frequency", "monetary", "discount_sensitivity"]
        ].fillna(0.0)
        scaler = StandardScaler()
        scaled = scaler.fit_transform(features)
        n_clusters = min(5, max(2, int(active_mask.sum() // 5)))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        merged.loc[active_mask, "cluster_id"] = kmeans.fit_predict(scaled)

    # Assign transparent rule-based RFM business segments from observed metrics
    freq_75 = float(merged.loc[active_mask, "frequency"].quantile(0.75)) if active_mask.any() else 5.0
    mon_75 = float(merged.loc[active_mask, "monetary"].quantile(0.75)) if active_mask.any() else 5000.0

    def _assign_segment(row: pd.Series) -> str:
        if row["frequency"] == 0 or row["recency_days"] >= 65:
            return "Inactive"
        if row["frequency"] <= 3 and row["recency_days"] <= 35:
            return "New"
        if row["discount_sensitivity"] >= 50.0 and row["monetary"] < mon_75 * 1.15:
            return "Discount-Sensitive"
        if row["monetary"] >= mon_75 and row["frequency"] >= max(4.0, freq_75 * 0.8) and row["recency_days"] <= 45:
            return "High-Value"
        if row["frequency"] >= 4 and row["recency_days"] <= 55:
            return "Loyal"
        if row["discount_sensitivity"] >= 40.0:
            return "Discount-Sensitive"
        return "Loyal"

    merged["derived_segment"] = merged.apply(_assign_segment, axis=1)
    if "segment" in cust.columns and not (cust["segment"] == "Unassigned").all():
        merged["supplied_segment"] = cust["segment"]
        # Use derived RFM segment when transaction history exists, fallback to supplied
        merged["segment"] = np.where(
            merged["frequency"] > 0, merged["derived_segment"], merged["supplied_segment"]
        )
    else:
        merged["segment"] = merged["derived_segment"]

    return merged


def get_segment_summary(segmented_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate segment-level KPIs from segmented customer data."""
    if segmented_df.empty:
        return pd.DataFrame(
            columns=[
                "segment",
                "customer_count",
                "avg_recency_days",
                "avg_frequency",
                "avg_monetary",
                "total_revenue",
                "avg_discount_sensitivity",
                "top_category",
            ]
        )

    summary = (
        segmented_df.groupby("segment", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
            avg_discount_sensitivity=("discount_sensitivity", "mean"),
            top_category=("preferred_category", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
        )
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    for col in ["avg_recency_days", "avg_frequency", "avg_monetary", "total_revenue", "avg_discount_sensitivity"]:
        summary[col] = summary[col].round(2)
    summary["description"] = summary["segment"].map(SEGMENT_DESCRIPTIONS).fillna("")
    return summary
