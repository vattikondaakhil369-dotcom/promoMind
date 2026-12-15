"""Interactive Plotly charts for PromoMind AI."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PALETTE = ["#2563EB", "#0EA5E9", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6"]


def chart_sales_by_category(cat_df: pd.DataFrame) -> go.Figure:
    """Bar chart of actual historical revenue by category with margin tooltip."""
    fig = px.bar(
        cat_df,
        x="category",
        y="revenue",
        color="margin_pct",
        color_continuous_scale="Blues",
        text_auto=".2s",
        title="Actual Historical Revenue by Product Category",
        labels={"category": "Category", "revenue": "Revenue (₹)", "margin_pct": "Margin (%)"},
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    return fig


def chart_inventory_distribution(inv_df: pd.DataFrame) -> go.Figure:
    """Donut chart showing product count across inventory classifications."""
    counts = (
        inv_df["inventory_status"]
        .value_counts()
        .reset_index()
    )
    counts.columns = ["inventory_status", "product_count"]
    color_map = {
        "Healthy": "#10B981",
        "Overstocked": "#0EA5E9",
        "Low Stock": "#F59E0B",
        "Critical Stock": "#EF4444",
        "Missing / Unresolved": "#6B7280",
    }
    fig = px.pie(
        counts,
        names="inventory_status",
        values="product_count",
        hole=0.48,
        color="inventory_status",
        color_discrete_map=color_map,
        title="Inventory Health Distribution",
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    return fig


def chart_customer_segments(seg_summary: pd.DataFrame) -> go.Figure:
    """Bar chart of customer count and revenue across segments."""
    fig = px.bar(
        seg_summary,
        x="segment",
        y="customer_count",
        color="total_revenue",
        color_continuous_scale="Teal",
        text="customer_count",
        title="Customer Segment Distribution & Spend",
        labels={
            "segment": "Segment",
            "customer_count": "Customers",
            "total_revenue": "Total Spend (₹)",
        },
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    return fig


def chart_regional_demand(regional_demand: pd.DataFrame) -> go.Figure:
    """Heatmap of regional demand index across locations and categories."""
    pivot = regional_demand.pivot(index="category", columns="location", values="demand_index").fillna(1.0)
    fig = px.imshow(
        pivot,
        text_auto=".2f",
        color_continuous_scale="YlGnBu",
        aspect="auto",
        title="Regional Demand Index by Location & Category",
        labels=dict(x="Location", y="Category", color="Demand Index"),
    )
    fig.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    return fig


def chart_campaign_performance(campaigns_df: pd.DataFrame, products_df: pd.DataFrame) -> go.Figure:
    """Bar chart of historical campaign revenue and conversions."""
    if campaigns_df.empty:
        return go.Figure()
    merged = campaigns_df.merge(products_df[["product_id", "product_name"]], on="product_id", how="left")
    merged["label"] = merged["product_name"].fillna(merged["product_id"]) + " (" + merged["location"] + ")"
    fig = px.bar(
        merged.sort_values("revenue", ascending=False).head(10),
        x="revenue",
        y="label",
        orientation="h",
        color="conversions",
        color_continuous_scale="Viridis",
        title="Historical Campaign Performance (Top 10 by Revenue)",
        labels={"revenue": "Campaign Revenue (₹)", "label": "Product (Location)", "conversions": "Conversions"},
    )
    fig.update_layout(height=380, yaxis=dict(autorange="reversed"), margin=dict(l=20, r=20, t=45, b=20))
    return fig


def chart_rfm_scatter(segmented_df: pd.DataFrame) -> go.Figure:
    """Scatter plot of customer frequency vs monetary spend colored by segment."""
    fig = px.scatter(
        segmented_df,
        x="recency_days",
        y="monetary",
        size="frequency",
        color="segment",
        hover_data=["customer_id", "location", "preferred_category", "discount_sensitivity"],
        title="Customer RFM Profile (Recency vs Total Spend)",
        labels={"recency_days": "Recency (Days Since Last Order)", "monetary": "Total Spend (₹)"},
    )
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=45, b=20))
    return fig


def chart_inventory_coverage(inv_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart comparing available stock vs minimum stock threshold."""
    valid = inv_df[inv_df["available_stock"].notna()].sort_values("available_stock", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=valid["product_name"],
            x=valid["available_stock"],
            name="Available Stock",
            orientation="h",
            marker_color="#2563EB",
        )
    )
    fig.add_trace(
        go.Bar(
            y=valid["product_name"],
            x=valid["minimum_stock"],
            name="Minimum Threshold",
            orientation="h",
            marker_color="#F59E0B",
        )
    )
    fig.update_layout(
        barmode="group",
        height=max(420, len(valid) * 24),
        title="Available Stock vs Minimum Safety Threshold",
        xaxis_title="Units",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig
