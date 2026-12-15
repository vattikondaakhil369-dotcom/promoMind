"""End-to-end tests for recommendations, risk detection, and SQLite campaign persistence."""

from intelligence.demand_analysis import estimate_product_demand
from intelligence.recommendation_engine import generate_recommendations
from modules.campaign_manager import create_campaign, get_campaigns, update_campaign_status
from modules.data_processing import preprocess_datasets
from modules.inventory import classify_inventory
from modules.risk_analysis import analyze_campaign_risks
from services.data_loader import generate_synthetic_datasets


def test_end_to_end_recommendations_and_constraints(tmp_path):
    raw = generate_synthetic_datasets(tmp_path, seed=42, save_csv=False)
    cleaned, _ = preprocess_datasets(raw)

    res = generate_recommendations(
        customers=cleaned["customers"],
        products=cleaned["products"],
        transactions=cleaned["transactions"],
        inventory=cleaned["inventory"],
        campaigns=cleaned["campaigns"],
        regional_demand=cleaned["regional_demand"],
        config={"min_profit_margin": 15.0, "max_discount_pct": 30.0},
    )

    recs = res["recommendations"]
    excl = res["excluded"]

    assert not recs.empty
    assert not excl.empty

    # Scenario 1: Overstocked item PROD_003 should be recommended for clearance promo
    assert "PROD_003" in recs["product_id"].values
    prod3 = recs[recs["product_id"] == "PROD_003"].iloc[0]
    assert prod3["inventory_status"] == "Overstocked"
    assert prod3["estimated_profit_margin"] >= 15.0

    # Scenario 2 & 7: Low/Critical stock and Missing inventory must be excluded
    excl_ids = set(excl["product_id"].values)
    assert "PROD_008" in excl_ids
    assert "PROD_019" in excl_ids
    assert "PROD_020" in excl_ids

    # Scenario 3: Tight-margin product PROD_005 (cost 1450, price 1720 -> max base margin 15.7%, drops <15% at any discount >=5%)
    assert "PROD_005" in excl_ids

    # Scenario 4 & 5: Electronics recommendation includes valid target segment and Bengaluru/Hyderabad regional demand
    elec_recs = recs[recs["category"] == "Electronics"]
    assert not elec_recs.empty
    assert elec_recs.iloc[0]["recommended_location"] == "Bengaluru"


def test_risk_engine_flags_key_categories(tmp_path):
    raw = generate_synthetic_datasets(tmp_path, seed=42, save_csv=False)
    cleaned, _ = preprocess_datasets(raw)
    res = generate_recommendations(
        customers=cleaned["customers"],
        products=cleaned["products"],
        transactions=cleaned["transactions"],
        inventory=cleaned["inventory"],
        campaigns=cleaned["campaigns"],
        regional_demand=cleaned["regional_demand"],
    )
    demand_df = estimate_product_demand(
        cleaned["transactions"], cleaned["inventory"], cleaned["products"], cleaned["regional_demand"]
    )
    inv_df = classify_inventory(cleaned["inventory"], cleaned["transactions"], demand_df, cleaned["products"])
    risks = analyze_campaign_risks(
        res["all_evaluated"], inv_df, demand_df, cleaned["regional_demand"], min_profit_margin=15.0
    )

    assert not risks.empty
    categories = set(risks["risk_category"].unique())
    assert "Inventory Risk" in categories
    assert "Overstock Risk" in categories
    assert "Profitability Risk" in categories


def test_scenario_6_campaign_approval_persistence(tmp_path):
    db_path = tmp_path / "test_campaigns.db"
    cid = create_campaign(
        {
            "campaign_id": "TEST_CMP_001",
            "product_id": "PROD_001",
            "product_name": "Wireless Noise-Canceling Headphones",
            "category": "Electronics",
            "customer_segment": "High-Value",
            "location": "Bengaluru",
            "discount_percentage": 15.0,
            "estimated_demand": 40,
            "estimated_revenue": 51000.0,
            "estimated_profit": 19000.0,
            "estimated_margin_pct": 37.25,
            "recommendation_score": 88.5,
            "status": "Pending",
        },
        db_path=db_path,
    )
    assert cid == "TEST_CMP_001"
    df1 = get_campaigns(db_path=db_path)
    assert df1.loc[df1["campaign_id"] == cid, "status"].iloc[0] == "Pending"

    ok = update_campaign_status(cid, "Approved", reviewer_notes="Looks great", db_path=db_path)
    assert ok is True

    # Reload from SQLite to confirm persistence
    df2 = get_campaigns(db_path=db_path)
    assert df2.loc[df2["campaign_id"] == cid, "status"].iloc[0] == "Approved"
    assert df2.loc[df2["campaign_id"] == cid, "reviewer_notes"].iloc[0] == "Looks great"
