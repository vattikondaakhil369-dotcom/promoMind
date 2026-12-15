"""Profitability, pricing, and inventory coverage calculations for PromoMind AI."""

from __future__ import annotations

import math
from typing import Any


DEFAULT_MIN_PROFIT_MARGIN = 15.0


def _to_float(value: Any, default: float = 0.0) -> float:
    """Safely convert numeric-like inputs to finite float."""
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return default
        return num
    except (TypeError, ValueError):
        return default


def calculate_discounted_price(price: float, discount: float) -> float:
    """Calculate discounted selling price: Selling Price * (1 - Discount / 100)."""
    p = max(0.0, _to_float(price, 0.0))
    d = min(100.0, max(0.0, _to_float(discount, 0.0)))
    return round(p * (1.0 - d / 100.0), 2)


def calculate_profit(price: float, cost: float, discount: float = 0.0) -> float:
    """Calculate profit per unit: Discounted Price - Product Cost."""
    discounted_price = calculate_discounted_price(price, discount)
    c = max(0.0, _to_float(cost, 0.0))
    return round(discounted_price - c, 2)


def calculate_profit_margin(price: float, cost: float, discount: float = 0.0) -> float:
    """Calculate profit margin percentage: (Profit / Discounted Price) * 100.

    Safely returns 0.0 if Discounted Price is <= 0 to prevent division by zero.
    """
    discounted_price = calculate_discounted_price(price, discount)
    if discounted_price <= 0.0:
        return 0.0
    profit = discounted_price - max(0.0, _to_float(cost, 0.0))
    return round((profit / discounted_price) * 100.0, 2)


def calculate_inventory_coverage(available_stock: float | None, avg_daily_sales: float | None) -> float | None:
    """Calculate inventory coverage in days: Available Stock / Average Daily Sales.

    Returns None when stock is missing/invalid or average daily sales <= 0.
    """
    if available_stock is None or avg_daily_sales is None:
        return None
    try:
        stock = float(available_stock)
        daily = float(avg_daily_sales)
    except (TypeError, ValueError):
        return None
    if math.isnan(stock) or math.isnan(daily) or stock < 0 or daily <= 0:
        return None
    return round(stock / daily, 1)


def evaluate_profitability(
    price: float,
    cost: float,
    discount: float,
    min_margin_pct: float = DEFAULT_MIN_PROFIT_MARGIN,
) -> dict[str, Any]:
    """Return full profitability evaluation and constraint check for a candidate discount."""
    discounted_price = calculate_discounted_price(price, discount)
    unit_profit = calculate_profit(price, cost, discount)
    margin_pct = calculate_profit_margin(price, cost, discount)
    min_req = _to_float(min_margin_pct, DEFAULT_MIN_PROFIT_MARGIN)

    meets_margin = unit_profit > 0 and margin_pct >= min_req
    if unit_profit <= 0:
        status = "Loss-Making"
    elif not meets_margin:
        status = f"Below Min Margin ({min_req:.1f}%)"
    elif margin_pct >= 35.0:
        status = "High Margin"
    else:
        status = "Viable Margin"

    return {
        "original_price": round(_to_float(price, 0.0), 2),
        "cost_price": round(_to_float(cost, 0.0), 2),
        "discount_percentage": round(min(100.0, max(0.0, _to_float(discount, 0.0))), 2),
        "discounted_price": discounted_price,
        "profit_per_unit": unit_profit,
        "profit_margin_pct": margin_pct,
        "min_margin_required": min_req,
        "meets_margin_constraint": bool(meets_margin),
        "profitability_status": status,
    }
