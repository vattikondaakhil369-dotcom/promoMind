"""Tests for profitability, discounting, and margin constraint calculations."""

from intelligence.profitability import (
    calculate_discounted_price,
    calculate_inventory_coverage,
    calculate_profit,
    calculate_profit_margin,
    evaluate_profitability,
)


def test_example_headphones_profitability():
    # Matches prompt Section 4 illustrative example: Price 1500, Cost 800, Discount 15%
    discounted = calculate_discounted_price(1500.0, 15.0)
    profit = calculate_profit(1500.0, 800.0, 15.0)
    margin = calculate_profit_margin(1500.0, 800.0, 15.0)

    assert discounted == 1275.0
    assert profit == 475.0
    assert abs(margin - 37.25) < 0.05


def test_zero_and_edge_values_safe():
    assert calculate_profit_margin(0.0, 100.0, 10.0) == 0.0
    assert calculate_profit_margin(500.0, 200.0, 100.0) == 0.0
    assert calculate_inventory_coverage(100, 0) is None
    assert calculate_inventory_coverage(None, 5.0) is None
    assert calculate_inventory_coverage(150, 5.0) == 30.0


def test_scenario_3_profitability_constraint_violation():
    # Tight-margin product: cost 1450, price 1720, 15% discount -> discounted 1462 -> profit 12 -> 0.82% margin
    res = evaluate_profitability(price=1720.0, cost=1450.0, discount=15.0, min_margin_pct=15.0)
    assert res["meets_margin_constraint"] is False
    assert "Below Min Margin" in res["profitability_status"]
