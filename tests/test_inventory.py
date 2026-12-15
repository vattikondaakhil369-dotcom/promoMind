"""Tests for inventory classification, demand estimation, and missing-stock handling."""

import numpy as np
import pandas as pd

from modules.data_processing import preprocess_datasets
from modules.inventory import classify_inventory
from services.data_loader import generate_synthetic_datasets


def test_scenario_1_2_and_7_inventory_classification(tmp_path):
    datasets = generate_synthetic_datasets(tmp_path, seed=42, save_csv=True)
    cleaned, report = preprocess_datasets(datasets)

    assert report["is_valid"] is True
    # Scenario 7: PROD_020 has missing stock in synthetic data and must stay flagged, never fabricated
    assert "PROD_020" in report["unresolved_inventory_ids"]

    inv_classified = classify_inventory(
        cleaned["inventory"],
        cleaned["transactions"],
        products=cleaned["products"],
    )
    status_map = inv_classified.set_index("product_id")["inventory_status"].to_dict()
    elig_map = inv_classified.set_index("product_id")["promo_eligible"].to_dict()

    # Scenario 7: Missing inventory flagged and ineligible
    assert status_map["PROD_020"] == "Missing / Unresolved"
    assert elig_map["PROD_020"] is False

    # Scenario 1: Overstock item (e.g., PROD_003 / PROD_006 / PROD_009)
    assert status_map["PROD_003"] == "Overstocked"
    assert elig_map["PROD_003"] is True

    # Scenario 2: Low / Critical stock high-demand item (e.g., PROD_008 / PROD_019 / PROD_002)
    assert status_map["PROD_008"] in ("Critical Stock", "Low Stock")
    assert elig_map["PROD_008"] is False


def test_missing_inventory_never_filled_with_arbitrary_values():
    raw = {
        "customers": pd.DataFrame({"customer_id": ["C1"], "location": ["Mumbai"]}),
        "products": pd.DataFrame(
            {
                "product_id": ["P1"],
                "product_name": ["Test Item"],
                "category": ["Electronics"],
                "cost_price": [100.0],
                "selling_price": [200.0],
            }
        ),
        "transactions": pd.DataFrame(
            {
                "transaction_id": ["T1"],
                "customer_id": ["C1"],
                "product_id": ["P1"],
                "quantity": [1],
                "transaction_date": ["2026-12-01"],
                "selling_price": [200.0],
            }
        ),
        "inventory": pd.DataFrame(
            {
                "product_id": ["P1"],
                "available_stock": [np.nan],
                "minimum_stock": [10],
            }
        ),
        "campaigns": pd.DataFrame(
            columns=[
                "campaign_id",
                "product_id",
                "customer_segment",
                "location",
                "discount_percentage",
                "campaign_date",
                "conversions",
                "revenue",
            ]
        ),
    }
    cleaned, report = preprocess_datasets(raw)
    assert "P1" in report["unresolved_inventory_ids"]
    assert pd.isna(cleaned["inventory"].loc[0, "available_stock"])
    assert cleaned["inventory"].loc[0, "inventory_flag"] == "Missing / Unresolved"
