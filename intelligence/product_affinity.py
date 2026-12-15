"""Product intelligence and affinity analysis for PromoMind AI."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def analyze_product_affinity(
    transactions: pd.DataFrame,
    products: pd.DataFrame,
    customers: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Analyze product sales performance, segment-product affinity, and co-occurrence pairs.

    Args:
        transactions: Cleaned transactions DataFrame.
        products: Cleaned products DataFrame.
        customers: Optional segmented customers DataFrame containing ``segment``.

    Returns:
        Dictionary with keys:
        - ``product_metrics``: Product sales, frequency, unique buyers, and base margin.
        - ``segment_product_affinity``: Segment-to-product affinity scores (0-100).
        - ``product_pairs``: Frequently co-purchased product pairs with lift & confidence.
    """
    prod = products.copy()
    if prod.empty:
        return {
            "product_metrics": pd.DataFrame(),
            "segment_product_affinity": pd.DataFrame(),
            "product_pairs": pd.DataFrame(),
        }

    tx = transactions.copy()
    if tx.empty:
        prod["historical_units"] = 0
        prod["historical_revenue"] = 0.0
        prod["purchase_frequency"] = 0
        prod["unique_customers"] = 0
        prod["base_margin_pct"] = (
            ((prod["selling_price"] - prod["cost_price"]) / prod["selling_price"]) * 100.0
        ).round(2)
        return {
            "product_metrics": prod,
            "segment_product_affinity": pd.DataFrame(),
            "product_pairs": pd.DataFrame(),
        }

    if "line_revenue" not in tx.columns:
        tx["line_revenue"] = tx["quantity"] * tx["selling_price"]

    prod_agg = tx.groupby("product_id", as_index=False).agg(
        historical_units=("quantity", "sum"),
        historical_revenue=("line_revenue", "sum"),
        purchase_frequency=("transaction_id", "nunique"),
        unique_customers=("customer_id", "nunique"),
        avg_realized_price=("selling_price", "mean"),
    )

    product_metrics = prod.merge(prod_agg, on="product_id", how="left")
    for col in ["historical_units", "purchase_frequency", "unique_customers"]:
        product_metrics[col] = product_metrics[col].fillna(0).astype(int)
    product_metrics["historical_revenue"] = product_metrics["historical_revenue"].fillna(0.0).round(2)
    product_metrics["avg_realized_price"] = product_metrics["avg_realized_price"].fillna(
        product_metrics["selling_price"]
    ).round(2)
    product_metrics["base_margin_pct"] = np.where(
        product_metrics["selling_price"] > 0,
        ((product_metrics["selling_price"] - product_metrics["cost_price"]) / product_metrics["selling_price"]) * 100.0,
        0.0,
    ).round(2)

    # 2. Segment-to-product affinity (using observed segment shares & category lift)
    segment_product_affinity = pd.DataFrame()
    if customers is not None and not customers.empty and "segment" in customers.columns:
        tx_seg = tx.merge(
            customers[["customer_id", "segment"]], on="customer_id", how="inner"
        ).merge(products[["product_id", "product_name", "category"]], on="product_id", how="left")

        if not tx_seg.empty:
            seg_prod = tx_seg.groupby(["segment", "product_id", "product_name", "category"], as_index=False).agg(
                segment_units=("quantity", "sum"),
                segment_orders=("transaction_id", "nunique"),
                segment_revenue=("line_revenue", "sum"),
                segment_buyers=("customer_id", "nunique"),
            )
            seg_totals = tx_seg.groupby("segment", as_index=False).agg(
                total_seg_units=("quantity", "sum"),
                total_seg_buyers=("customer_id", "nunique"),
            )
            prod_totals = tx_seg.groupby("product_id", as_index=False)["quantity"].sum().rename(
                columns={"quantity": "total_prod_units"}
            )
            seg_prod = seg_prod.merge(seg_totals, on="segment", how="left").merge(
                prod_totals, on="product_id", how="left"
            )
            # Share of product bought by segment + penetration within segment
            prod_share = np.where(
                seg_prod["total_prod_units"] > 0,
                seg_prod["segment_units"] / seg_prod["total_prod_units"],
                0.0,
            )
            seg_penetration = np.where(
                seg_prod["total_seg_buyers"] > 0,
                seg_prod["segment_buyers"] / seg_prod["total_seg_buyers"],
                0.0,
            )
            raw_affinity = 0.6 * prod_share + 0.4 * np.minimum(1.0, seg_penetration * 2.5)
            seg_prod["affinity_score"] = (np.clip(raw_affinity, 0.0, 1.0) * 100.0).round(1)
            segment_product_affinity = seg_prod.sort_values(
                ["segment", "affinity_score"], ascending=[True, False]
            ).reset_index(drop=True)

    # 3. Co-occurrence product pairs (same customer + same transaction_date basket)
    tx_baskets = tx.copy()
    tx_baskets["basket_key"] = (
        tx_baskets["customer_id"].astype(str) + "_" + pd.to_datetime(tx_baskets["transaction_date"]).dt.strftime("%Y-%m-%d")
    )
    basket_prods = tx_baskets.groupby("basket_key")["product_id"].apply(lambda s: sorted(set(s)))
    total_baskets = max(1, len(basket_prods))

    prod_counts = tx_baskets.groupby("product_id")["basket_key"].nunique().to_dict()
    pair_counts: dict[tuple[str, str], int] = {}
    for items in basket_prods:
        if len(items) < 2:
            continue
        for a, b in combinations(items, 2):
            pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

    name_map = prod.set_index("product_id")["product_name"].to_dict()
    cat_map = prod.set_index("product_id")["category"].to_dict()
    pair_rows = []
    for (p1, p2), co_count in pair_counts.items():
        if co_count < 2:
            continue
        p1_prob = prod_counts.get(p1, 1) / total_baskets
        p2_prob = prod_counts.get(p2, 1) / total_baskets
        joint_prob = co_count / total_baskets
        lift = joint_prob / max(1e-9, p1_prob * p2_prob)
        confidence = co_count / max(1, prod_counts.get(p1, 1))
        pair_rows.append(
            {
                "product_a_id": p1,
                "product_a_name": name_map.get(p1, p1),
                "product_b_id": p2,
                "product_b_name": name_map.get(p2, p2),
                "category_a": cat_map.get(p1, ""),
                "category_b": cat_map.get(p2, ""),
                "co_occurrences": int(co_count),
                "confidence_pct": round(confidence * 100.0, 1),
                "lift": round(lift, 2),
            }
        )

    product_pairs = (
        pd.DataFrame(pair_rows).sort_values(["co_occurrences", "lift"], ascending=False).reset_index(drop=True)
        if pair_rows
        else pd.DataFrame(
            columns=[
                "product_a_id",
                "product_a_name",
                "product_b_id",
                "product_b_name",
                "category_a",
                "category_b",
                "co_occurrences",
                "confidence_pct",
                "lift",
            ]
        )
    )

    return {
        "product_metrics": product_metrics,
        "segment_product_affinity": segment_product_affinity,
        "product_pairs": product_pairs,
    }
