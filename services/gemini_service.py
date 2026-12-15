"""Optional Google Gemini API assistant with deterministic template fallback.

The core PromoMind AI application never depends on Gemini to run. When no API
key is configured (or if an API call fails), clear template-based answers are
returned strictly from the calculated application context.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def is_gemini_configured() -> bool:
    """Return True if a non-empty GEMINI_API_KEY is present in the environment."""
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def build_retail_context(
    kpis: dict[str, Any],
    recs_df: pd.DataFrame,
    inv_df: pd.DataFrame,
    risks_df: pd.DataFrame,
    segment_summary_df: pd.DataFrame,
) -> dict[str, Any]:
    """Build a compact, factual context summary from calculated application tables."""
    top_recs = []
    if recs_df is not None and not recs_df.empty:
        for row in recs_df.head(6).itertuples():
            top_recs.append(
                {
                    "product_name": row.product_name,
                    "category": row.category,
                    "target_segment": row.target_segment,
                    "location": row.recommended_location,
                    "discount_pct": row.suggested_discount_pct,
                    "est_margin_pct": row.estimated_profit_margin,
                    "est_profit": row.estimated_campaign_profit,
                    "score": row.recommendation_score,
                    "inventory_status": row.inventory_status,
                }
            )

    overstocked = (
        inv_df[inv_df["inventory_status"] == "Overstocked"]["product_name"].tolist()
        if not inv_df.empty and "product_name" in inv_df.columns
        else []
    )
    low_stock = (
        inv_df[inv_df["inventory_status"].isin(["Low Stock", "Critical Stock"])]["product_name"].tolist()
        if not inv_df.empty and "product_name" in inv_df.columns
        else []
    )
    unresolved = (
        inv_df[inv_df["inventory_status"] == "Missing / Unresolved"]["product_name"].tolist()
        if not inv_df.empty and "product_name" in inv_df.columns
        else []
    )

    top_risks = []
    if risks_df is not None and not risks_df.empty:
        for row in risks_df.head(6).itertuples():
            top_risks.append(f"[{row.risk_level}] {row.product_name} ({row.risk_category}): {row.reason}")

    segments = []
    if segment_summary_df is not None and not segment_summary_df.empty:
        for row in segment_summary_df.itertuples():
            segments.append(
                f"{row.segment}: {row.customer_count} customers, top category={row.top_category}, total spend=₹{row.total_revenue:,.0f}"
            )

    return {
        "kpis": kpis,
        "top_recommendations": top_recs,
        "overstocked_products": overstocked,
        "low_or_critical_stock_products": low_stock,
        "unresolved_inventory_products": unresolved,
        "top_risks": top_risks,
        "segments": segments,
    }


def _template_answer(question: str, context: dict[str, Any]) -> str:
    """Deterministic, data-grounded response when Gemini API is unavailable."""
    q = question.lower()
    recs = context.get("top_recommendations", [])
    overstocked = context.get("overstocked_products", [])
    low_stock = context.get("low_or_critical_stock_products", [])
    unresolved = context.get("unresolved_inventory_products", [])
    risks = context.get("top_risks", [])
    segments = context.get("segments", [])

    if "excess" in q or "overstock" in q:
        items = ", ".join(overstocked) if overstocked else "None detected under current thresholds"
        return (
            f"**Overstocked Products:** {items}.\n\n"
            "These items have inventory significantly above their 30-day moving-average demand and are prioritized "
            "for clearance or bundle promotions where profit margins permit."
        )

    if "low stock" in q or "stockout" in q or "restrict" in q:
        items = ", ".join(low_stock) if low_stock else "None"
        unres = ", ".join(unresolved) if unresolved else "None"
        return (
            f"**Low / Critical Stock Products (Restricted from Promotion):** {items}.\n\n"
            f"**Unresolved / Missing Inventory Records:** {unres}."
        )

    if "risk" in q:
        if not risks:
            return "No high-severity operational risks are currently flagged."
        bullets = "\n".join(f"- {r}" for r in risks)
        return f"**Key Operational Risks Detected:**\n{bullets}"

    if "segment" in q or "electronics" in q or "customer" in q:
        bullets = "\n".join(f"- {s}" for s in segments) if segments else "No segment summary available."
        return f"**Customer Segment Breakdown (from observed RFM & category purchases):**\n{bullets}"

    if "profit" in q or "best" in q or "promote" in q or "recommend" in q:
        if not recs:
            return "No suitable promotions pass current inventory and profit margin constraints."
        best_profit = max(recs, key=lambda r: r["est_profit"])
        lines = [
            f"- **{r['product_name']}** ({r['category']}) → Target: *{r['target_segment']}* in *{r['location']}* | "
            f"{r['discount_pct']:.0f}% off | Est. Margin: {r['est_margin_pct']:.1f}% | Est. Profit: ₹{r['est_profit']:,.0f} (Score {r['score']})"
            for r in recs[:4]
        ]
        return (
            "**Top Recommended Promotions (based on actual loaded data):**\n"
            + "\n".join(lines)
            + f"\n\n**Highest Estimated Campaign Profit:** {best_profit['product_name']} at ₹{best_profit['est_profit']:,.0f}."
        )

    kpis = context.get("kpis", {})
    return (
        f"**Retail Snapshot (Template Mode — No Gemini Key Required):**\n"
        f"- Customers: {kpis.get('total_customers', 0)} | Products: {kpis.get('total_products', 0)} | "
        f"Transactions: {kpis.get('total_transactions', 0)}\n"
        f"- Historical Revenue: ₹{kpis.get('total_sales_revenue', 0):,.0f} | "
        f"Avg Margin: {kpis.get('avg_profit_margin', 0):.1f}%\n"
        f"- Recommended Promotions: {kpis.get('recommended_promotions', 0)} | "
        f"Low-Stock Items: {kpis.get('low_stock_products', 0)} | Overstocked Items: {kpis.get('overstocked_products', 0)}"
    )


def answer_retail_question(question: str, context: dict[str, Any]) -> tuple[str, str]:
    """Answer a retail decision-support question using Gemini if configured, else templates.

    Returns:
        Tuple of ``(answer_markdown, mode_label)`` where ``mode_label`` is either
        ``"Gemini AI"`` or ``"Rule-Based Template"``.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return _template_answer(question, context), "Rule-Based Template"

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        prompt = (
            "You are PromoMind AI's retail decision-support assistant. "
            "Answer the user's question concisely and accurately using ONLY the calculated figures below. "
            "Do NOT invent any numbers, products, or metrics. Clearly distinguish estimated campaign metrics "
            "from actual historical sales.\n\n"
            f"CALCULATED RETAIL CONTEXT:\n{context}\n\n"
            f"USER QUESTION: {question}"
        )
        response = client.models.generate_content(model=model_name, contents=prompt)
        text = getattr(response, "text", None)
        if text and text.strip():
            return text.strip(), f"Gemini AI ({model_name})"
    except Exception:
        pass

    return _template_answer(question, context), "Rule-Based Template (Fallback)"
