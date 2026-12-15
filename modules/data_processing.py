"""Data validation and preprocessing pipeline for PromoMind AI."""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "customers": ["customer_id", "location"],
    "products": ["product_id", "product_name", "category", "cost_price", "selling_price"],
    "transactions": [
        "transaction_id",
        "customer_id",
        "product_id",
        "quantity",
        "transaction_date",
        "selling_price",
    ],
    "inventory": ["product_id", "available_stock", "minimum_stock"],
    "campaigns": [
        "campaign_id",
        "product_id",
        "customer_segment",
        "location",
        "discount_percentage",
        "campaign_date",
        "conversions",
        "revenue",
    ],
}

CATEGORY_GROUP_MAP = {
    "electronics": "Tech & Electronics",
    "apparel": "Fashion & Apparel",
    "home & kitchen": "Home & Living",
    "beauty & personal care": "Personal Care",
    "sports & fitness": "Active & Wellness",
}


def _anonymize_customer_id(raw_id: Any) -> str:
    """Preserve clean CUST_XXXX IDs or deterministically hash raw identifiers/PII."""
    val = str(raw_id).strip()
    if re.fullmatch(r"CUST_\d+", val):
        return val
    digest = hashlib.sha256(val.encode("utf-8")).hexdigest()[:8].upper()
    return f"ANON_{digest}"


def validate_datasets(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Validate schemas, missing values, duplicates, numeric bounds, and foreign keys."""
    errors: list[str] = []
    warnings: list[str] = []
    stats: dict[str, Any] = {}
    unresolved_inventory_ids: list[str] = []

    for table_name, req_cols in REQUIRED_COLUMNS.items():
        if table_name not in datasets or datasets[table_name] is None:
            errors.append(f"Missing required dataset: {table_name}")
            continue
        df = datasets[table_name]
        missing_cols = [c for c in req_cols if c not in df.columns]
        if missing_cols:
            errors.append(f"{table_name}.csv is missing columns: {', '.join(missing_cols)}")
        stats[f"{table_name}_raw_rows"] = int(len(df))

    if errors:
        return {
            "is_valid": False,
            "errors": errors,
            "warnings": warnings,
            "unresolved_inventory_ids": unresolved_inventory_ids,
            "stats": stats,
        }

    customers = datasets["customers"]
    products = datasets["products"]
    transactions = datasets["transactions"]
    inventory = datasets["inventory"]
    campaigns = datasets["campaigns"]

    # Check duplicates
    for name, df, pk in [
        ("customers", customers, "customer_id"),
        ("products", products, "product_id"),
        ("transactions", transactions, "transaction_id"),
        ("inventory", inventory, "product_id"),
        ("campaigns", campaigns, "campaign_id"),
    ]:
        dup_count = int(df.duplicated(subset=[pk]).sum())
        if dup_count > 0:
            warnings.append(f"{name}: found {dup_count} duplicate '{pk}' record(s); deduplicated.")

    # Check invalid numeric values in products & transactions
    prod_cost = pd.to_numeric(products["cost_price"], errors="coerce")
    prod_sell = pd.to_numeric(products["selling_price"], errors="coerce")
    invalid_prod_num = int((prod_cost.isna() | (prod_cost < 0) | prod_sell.isna() | (prod_sell <= 0)).sum())
    if invalid_prod_num > 0:
        warnings.append(f"products: {invalid_prod_num} row(s) have invalid cost/selling prices.")

    tx_qty = pd.to_numeric(transactions["quantity"], errors="coerce")
    tx_price = pd.to_numeric(transactions["selling_price"], errors="coerce")
    invalid_tx_num = int((tx_qty.isna() | (tx_qty <= 0) | tx_price.isna() | (tx_price < 0)).sum())
    if invalid_tx_num > 0:
        warnings.append(f"transactions: {invalid_tx_num} row(s) have invalid quantity or price.")

    # Check foreign-key references
    valid_cust_ids = set(customers["customer_id"].astype(str).str.strip())
    valid_prod_ids = set(products["product_id"].astype(str).str.strip())

    invalid_tx_cust = int((~transactions["customer_id"].astype(str).str.strip().isin(valid_cust_ids)).sum())
    invalid_tx_prod = int((~transactions["product_id"].astype(str).str.strip().isin(valid_prod_ids)).sum())
    if invalid_tx_cust > 0:
        warnings.append(f"transactions: {invalid_tx_cust} row(s) reference unknown customer_id.")
    if invalid_tx_prod > 0:
        warnings.append(f"transactions: {invalid_tx_prod} row(s) reference unknown product_id.")

    # Explicit inventory missing-data check (never silently replace with fake stock!)
    avail_num = pd.to_numeric(inventory["available_stock"], errors="coerce")
    min_num = pd.to_numeric(inventory["minimum_stock"], errors="coerce")
    unresolved_mask = avail_num.isna() | (avail_num < 0) | min_num.isna() | (min_num < 0)
    unresolved_inventory_ids = (
        inventory.loc[unresolved_mask, "product_id"].astype(str).str.strip().tolist()
    )
    if unresolved_inventory_ids:
        warnings.append(
            "inventory: unresolved/missing stock detected for product(s) "
            f"{', '.join(unresolved_inventory_ids)}. Flagged as 'Missing / Unresolved' and "
            "excluded from promotional recommendations."
        )

    # Products without any inventory record
    inv_prod_ids = set(inventory["product_id"].astype(str).str.strip())
    missing_inv_products = sorted(valid_prod_ids - inv_prod_ids)
    if missing_inv_products:
        unresolved_inventory_ids.extend(missing_inv_products)
        warnings.append(
            f"inventory: no inventory record found for {', '.join(missing_inv_products)}; flagged as unresolved."
        )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "unresolved_inventory_ids": sorted(set(unresolved_inventory_ids)),
        "stats": stats,
    }


def preprocess_datasets(
    datasets: dict[str, pd.DataFrame],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Clean, anonymize, group categories, extract purchase patterns, and validate inventory."""
    report = validate_datasets(datasets)
    if not report["is_valid"]:
        return datasets, report

    customers = datasets["customers"].copy()
    products = datasets["products"].copy()
    transactions = datasets["transactions"].copy()
    inventory = datasets["inventory"].copy()
    campaigns = datasets["campaigns"].copy()

    # 1. Customer anonymization & PII stripping
    pii_cols = [c for c in ["name", "customer_name", "email", "phone", "address"] if c in customers.columns]
    if pii_cols:
        customers = customers.drop(columns=pii_cols)
        report["warnings"].append(f"customers: dropped PII column(s) {', '.join(pii_cols)} during anonymization.")

    raw_to_anon = {
        str(cid).strip(): _anonymize_customer_id(cid)
        for cid in customers["customer_id"].dropna().unique()
    }
    customers["customer_id"] = customers["customer_id"].astype(str).str.strip().map(raw_to_anon)
    customers["location"] = customers["location"].fillna("Unknown").astype(str).str.strip()
    if "segment" not in customers.columns:
        customers["segment"] = "Unassigned"
    else:
        customers["segment"] = customers["segment"].fillna("Unassigned").astype(str).str.strip()
    customers = customers.drop_duplicates(subset=["customer_id"]).reset_index(drop=True)

    # 2. Products cleaning & category grouping
    products["product_id"] = products["product_id"].astype(str).str.strip()
    products["product_name"] = products["product_name"].fillna("Unnamed Product").astype(str).str.strip()
    products["category"] = products["category"].fillna("Uncategorized").astype(str).str.strip()
    products["category_group"] = (
        products["category"].str.lower().map(CATEGORY_GROUP_MAP).fillna(products["category"])
    )
    if "description" not in products.columns:
        products["description"] = ""
    else:
        products["description"] = products["description"].fillna("").astype(str)

    products["cost_price"] = pd.to_numeric(products["cost_price"], errors="coerce")
    products["selling_price"] = pd.to_numeric(products["selling_price"], errors="coerce")
    products = products.dropna(subset=["product_id", "cost_price", "selling_price"])
    products = products[(products["cost_price"] >= 0) & (products["selling_price"] > 0)]
    products = products.drop_duplicates(subset=["product_id"]).reset_index(drop=True)

    valid_cust_ids = set(customers["customer_id"])
    valid_prod_ids = set(products["product_id"])

    # 3. Transactions cleaning & FK filtering
    transactions["transaction_id"] = transactions["transaction_id"].astype(str).str.strip()
    transactions["customer_id"] = (
        transactions["customer_id"].astype(str).str.strip().map(lambda x: raw_to_anon.get(x, x))
    )
    transactions["product_id"] = transactions["product_id"].astype(str).str.strip()
    transactions["quantity"] = pd.to_numeric(transactions["quantity"], errors="coerce")
    transactions["selling_price"] = pd.to_numeric(transactions["selling_price"], errors="coerce")
    transactions["transaction_date"] = pd.to_datetime(transactions["transaction_date"], errors="coerce")

    transactions = transactions.dropna(
        subset=["transaction_id", "customer_id", "product_id", "quantity", "selling_price", "transaction_date"]
    )
    transactions = transactions[
        (transactions["quantity"] > 0)
        & (transactions["selling_price"] >= 0)
        & (transactions["customer_id"].isin(valid_cust_ids))
        & (transactions["product_id"].isin(valid_prod_ids))
    ]
    transactions = transactions.drop_duplicates(subset=["transaction_id"]).reset_index(drop=True)
    transactions["line_revenue"] = transactions["quantity"] * transactions["selling_price"]

    # 4. Inventory validation WITHOUT fabricating missing stock quantities
    inventory["product_id"] = inventory["product_id"].astype(str).str.strip()
    inventory = inventory[inventory["product_id"].isin(valid_prod_ids)].drop_duplicates(subset=["product_id"])
    inventory["available_stock"] = pd.to_numeric(inventory["available_stock"], errors="coerce")
    inventory["minimum_stock"] = pd.to_numeric(inventory["minimum_stock"], errors="coerce")

    # Add rows for products missing from inventory.csv with NaN stock so they stay visibly flagged
    existing_inv_pids = set(inventory["product_id"])
    missing_pids = sorted(valid_prod_ids - existing_inv_pids)
    if missing_pids:
        missing_rows = pd.DataFrame(
            {
                "product_id": missing_pids,
                "available_stock": [np.nan] * len(missing_pids),
                "minimum_stock": [np.nan] * len(missing_pids),
            }
        )
        inventory = pd.concat([inventory, missing_rows], ignore_index=True)

    inventory["inventory_valid"] = (
        inventory["available_stock"].notna()
        & (inventory["available_stock"] >= 0)
        & inventory["minimum_stock"].notna()
        & (inventory["minimum_stock"] >= 0)
    )
    inventory["inventory_flag"] = np.where(
        inventory["inventory_valid"],
        "Valid",
        "Missing / Unresolved",
    )
    inventory = inventory.reset_index(drop=True)

    # 5. Campaigns cleaning
    campaigns["campaign_id"] = campaigns["campaign_id"].astype(str).str.strip()
    campaigns["product_id"] = campaigns["product_id"].astype(str).str.strip()
    campaigns = campaigns[campaigns["product_id"].isin(valid_prod_ids)]
    campaigns["discount_percentage"] = pd.to_numeric(campaigns["discount_percentage"], errors="coerce").fillna(0.0)
    campaigns["conversions"] = pd.to_numeric(campaigns["conversions"], errors="coerce").fillna(0).astype(int)
    campaigns["revenue"] = pd.to_numeric(campaigns["revenue"], errors="coerce").fillna(0.0)
    campaigns["campaign_date"] = pd.to_datetime(campaigns["campaign_date"], errors="coerce")
    campaigns = campaigns.drop_duplicates(subset=["campaign_id"]).reset_index(drop=True)

    # 6. Purchase-pattern extraction summary
    tx_enriched = transactions.merge(
        products[["product_id", "category", "category_group", "cost_price"]],
        on="product_id",
        how="left",
    ).merge(customers[["customer_id", "location"]], on="customer_id", how="left")

    purchase_patterns = (
        tx_enriched.groupby(["customer_id", "category"], as_index=False)
        .agg(
            category_units=("quantity", "sum"),
            category_spend=("line_revenue", "sum"),
            category_orders=("transaction_id", "count"),
        )
    )

    cleaned: dict[str, pd.DataFrame] = {
        "customers": customers,
        "products": products,
        "transactions": transactions,
        "inventory": inventory,
        "campaigns": campaigns,
        "purchase_patterns": purchase_patterns,
    }
    if "regional_demand" in datasets and datasets["regional_demand"] is not None:
        reg_df = datasets["regional_demand"].copy()
        reg_df["location"] = reg_df["location"].astype(str).str.strip()
        reg_df["category"] = reg_df["category"].astype(str).str.strip()
        reg_df["demand_index"] = pd.to_numeric(reg_df["demand_index"], errors="coerce").fillna(1.0)
        if "seasonal_factor" in reg_df.columns:
            reg_df["seasonal_factor"] = pd.to_numeric(reg_df["seasonal_factor"], errors="coerce").fillna(1.0)
        cleaned["regional_demand"] = reg_df.reset_index(drop=True)

    report["stats"].update(
        {
            "customers_clean": int(len(customers)),
            "products_clean": int(len(products)),
            "transactions_clean": int(len(transactions)),
            "inventory_valid": int(inventory["inventory_valid"].sum()),
            "inventory_unresolved": int((~inventory["inventory_valid"]).sum()),
        }
    )
    return cleaned, report
