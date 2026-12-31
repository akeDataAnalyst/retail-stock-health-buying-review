# Retail Stock Health & Buying Review
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-brightgreen)](https://retail-stock-health-buying-review-gzynzjowwmya7ffm9zj2xh.streamlit.app/)

An end-to-end fashion retail inventory control, stock-health diagnostics, and commercial buying review pipeline built in Python, PyArrow, Plotly, Streamlit, and Pytest. Designed for multi-brand, multi-season apparel operations across 25 UAE retail stores and 2 3PL distribution hubs (8,000 SKUs across 4 seasons, denominated in AED).

---

## Problem

Multi-brand fashion retailers face recurring margin erosion from four operational gaps:

* **Excess Aging & Dead Stock:** Overbuying slow-moving seasons ties up working capital in `>180 Days` inventory and forces steep end-of-season markdowns.
* **Broken Size Curves:** Fast-selling core sizes (`M`, `L`, `EU 41–43`) stock out at store level while fringe sizes remain unsold, depressing conversion despite positive on-hand unit counts.
* **Unbalanced Store Allocation:** Stores holding `>20` weeks of supply sit alongside stockout stores (`<4` weeks of supply), triggering unnecessary vendor purchase orders instead of inter-store transfers.
* **Dirty Stock & Handling Losses:** Duplicate receipt/transfer logs, missing unit costs, negative on-hand ledger balances, and localized backroom handling damage distort monthly stock reporting.

---

## Solution

This project implements a modular, configuration-driven (`config/config.yaml`) inventory intelligence workflow from synthetic data generation to executive decision queues:

* **Automated Data QA & Quarantine (`src/data_cleaner.py`):** Removes duplicate receipt (`40`) and transfer (`180`) records, imputes missing unit costs (`123` SKUs) via brand-category medians, and isolates negative on-hand stock snapshots (`276` rows) into `exceptions_negative_stock.parquet`.
* **Stock Health & Merchandising KPI Engine (`src/kpi_engine.py`):** Evaluates `36,684` active SKU-location records across aging bands (`0–90 Days`, `91–180 Days`, `>180 Days`), Sell-Through Rate (`STR`), Weeks of Supply (`WOS`), Stock-to-Sales Ratio (`SSR`), `GMROI`, full-price sales share, inactive stock (`>=60` days), and broken size-curve flags.
* **Commercial Action Engine (`src/recommendations.py`):** Generates prioritized clearance schedules (`500` items), inter-store core-size transfers (`250` lanes), brand-season buying decisions (`60` category-seasons), and store handling audit queues (`19` prioritized actions).
* **Interactive 4-Page Control Tower (`app/streamlit_app.py`):** Provides global sidebar filtering (`Brand`, `Store / 3PL Location`, `Season`, `Category`) across **Monthly Unit Report**, **Clearance List**, **Brand Buying Review**, and **Exceptions** views with one-click CSV exports.

---

## Key Analytical Findings

* **Network Inventory Exposure:** Total on-hand inventory cost stands at AED 54,183,104.99, with 43.5% (AED 23,552,345.99) aged over 180 days, 79.1% (AED 42,873,546.00) inactive for 60+ days, and AED 15,630,489.05 in estimated markdown loss.
* **Clearance Concentration:** `Dead_Stock` (AED 16.85M cost; AED 10.11M markdown exposure) and `Slow_Moving` (AED 17.27M cost; AED 5.18M markdown exposure) account for 97.8% of total projected markdown erosion.
* **Brand Buying Divergence:** `Urban One` carries the highest on-hand stock (163,270 units; AED 21.85M), lowest sell-through (21.2%), lowest full-price share (**42.8%**), largest unsold gap (+124,506 units), and nearly half the `GMROI` (0.43) of `Maison Classic` (0.84).
* **Size-Curve Imbalance:** 46.55% of active store style-colors suffer from broken size curves (missing core sizes while holding fringe sizes).

---

## Recommendations

* **Execute Staged Markdowns & 3PL Liquidation:** Immediately mark down `Dead_Stock` lots by 60% (starting with high-exposure `Outerwear & Tailoring` and `Footwear` lots at `3PL_DXB_01` and top clearance stores `STR_14`, `STR_08`, `STR_15`, `STR_18`, `STR_10`) and apply staged 30% -> 50% markdowns on `Slow_Moving` lines.
* **Cut Next-Season Open-to-Buy on Underperforming Lines:** Reduce next-season buy depth across all 20 `Urban One` category-seasons (AED 6.42M markdown exposure) and 18 slow `Junior Line` / `Maison Classic` category-seasons, restricting reorders strictly to core sizes on high-`GMROI` core lines (`GMROI` `5.99–9.12`).
* **Rebalance Core Sizes via Inter-Store Transfers Before Raising POs:** Execute store-to-store transfers (`250` eligible core-SKU lanes, led by `STR_12` replenishment from over-covered donors at `24.6–120.0 WOS`) to close broken size curves without adding new vendor commitments.
* **Conduct Backroom & Receiving Audits at High-Damage Stores:** Inspect receiving docks, racking, and handling SOPs at `STR_11` (AED 24,458.15 damaged cost), `STR_19` (AED 19,867.36), and `STR_04` (AED 19,640.25), and reconcile the `276` quarantined negative-stock ledger discrepancies.

---

## Tech Stack

* **Language & Data Processing:** Python 3.12, Pandas, NumPy, PyArrow (Parquet storage), PyYAML
* **Visualization & Web App:** Streamlit, Plotly Express
* **Notebooks & Testing:** Jupyter Notebook (`01`–`03`), Pytest (`4/4` automated pipeline & reconciliation tests passing)

---

## Repository Structure

```text
retail-stock-health-buying-review/
├── app/
│   └── streamlit_app.py
├── config/
│   └── config.yaml
├── data/
│   ├── processed/
│   └── raw/
├── notebooks/
│   ├── 01_data_generation_and_qa.ipynb
│   ├── 02_kpi_and_stock_health_analysis.ipynb
│   └── 03_buying_review_and_recommendations.ipynb
├── src/
│   ├── __init__.py
│   ├── data_cleaner.py
│   ├── data_generator.py
│   ├── kpi_engine.py
│   └── recommendations.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── README.md
└── requirements.txt
```
---
## Developed by Aklilu Abera | Supply Chain Data Analyst | Inventory Controller
