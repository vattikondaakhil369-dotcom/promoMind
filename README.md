# PromoMind AI
**Intelligent Promotion and Inventory Alignment Platform**  
*TCS Hackathon — Problem Statement 3: AI-Driven Personalized Promotion and Inventory Alignment Planner*

## Overview
PromoMind AI is an explainable, inventory-aware, and profitability-conscious retail decision-support platform built with Python and Streamlit. It connects customer purchasing behavior, product affinity, inventory availability, historical campaign outcomes, regional demand signals, and profit margin constraints into a single planning workflow.

> **Data Notice:** The default datasets included in `data/` are **synthetic retail datasets** generated with a fixed random seed (`seed=42`) for demonstration and testing purposes. You can also upload custom CSV files matching the expected schema directly in the sidebar.

## Architecture & Modules
1. **Retail Overview Dashboard (`app.py`, `modules/analytics.py`)**: Live KPIs and interactive Plotly visualizations computed strictly from the loaded dataset.
2. **Customer & Product Intelligence (`intelligence/segmentation.py`, `intelligence/product_affinity.py`)**: RFM + lightweight K-Means customer segmentation, product frequency analysis, segment-product affinity, and transaction co-occurrence pairs.
3. **Inventory & Demand Intelligence (`modules/inventory.py`, `intelligence/demand_analysis.py`)**: Configurable stock classification (`Overstocked`, `Healthy`, `Low Stock`, `Critical Stock`, `Missing / Unresolved`), inventory coverage days, and moving-average demand trend estimates.
4. **AI Promotion Recommendation Engine (`intelligence/recommendation_engine.py`, `intelligence/profitability.py`)**: Weighted multi-factor scoring engine with hard business-constraint overrides (minimum inventory coverage & minimum profit margin) and transparent natural-language explanations.
5. **Operational Risk Engine (`modules/risk_analysis.py`)**: Flags `Inventory Risk`, `Profitability Risk`, `Overstock Risk`, `Demand Risk`, and `Regional Mismatch` with severity and suggested actions.
6. **Campaign Planner & Approval (`modules/campaign_manager.py`, `services/database.py`)**: Interactive campaign creation, estimated impact review, and SQLite-persisted `Pending` / `Approved` / `Rejected` workflows.
7. **Optional Gemini AI Assistant (`services/gemini_service.py`)**: Explains calculated recommendations and answers retail questions grounded strictly in computed application metrics. Works seamlessly without an API key via template-based explanations.

## Quick Start

### 1. Create and activate virtual environment
```powershell
cd C:\Users\exam2\.gemini\antigravity\scratch\promomind-ai
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run automated tests
```powershell
pytest -v
```

### 3. Launch the application
```powershell
streamlit run app.py
```

## Optional Gemini Configuration
Copy `.env.example` to `.env` and add a free Google Gemini API key if desired:
```env
GEMINI_API_KEY=your_api_key_here
```
If no key is configured, PromoMind AI automatically uses deterministic template-based explanations and keeps all core analytics and recommendation features enabled.
