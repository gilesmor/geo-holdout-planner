# Geo-Holdout Test Planner

**[Try the live app →](https://geo-holdout-planner-5aqhs8hwhhhkn8s8kfh5hu.streamlit.app/)**

A Streamlit tool for planning geo-holdout experiments to measure advertising incrementality.

Upload DMA-level conversion data and the tool will:
- **Recommend test/control market splits** using correlation-based matching
- **Calculate minimum detectable lift** (MDE) based on your data's variance
- **Estimate required budget** given your media assumptions (CPM, response rate)
- **Visualize historical trends** with synthetic control projections

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data Format

Your CSV needs columns for `date`, `dma` (or `market`), and a metric like `conversions`:

| date | dma | conversions |
|------|-----|-------------|
| 2024-01-01 | New York | 150 |
| 2024-01-01 | Los Angeles | 120 |

Or use the built-in sample data generator to explore.

## What It Does

1. **Market Matching** — Finds control markets that historically track your test markets (correlation-based)
2. **Power Analysis** — Calculates how long to run and what lift you can detect
3. **Budget Estimation** — Translates MDE into required ad spend
4. **Export** — Download test plans as TXT or CSV

## Status

Quick-and-dirty / illustrative version. Built to demonstrate the geo-holdout planning workflow.

## Built With

Python, Streamlit, Plotly, scikit-learn, statsmodels
