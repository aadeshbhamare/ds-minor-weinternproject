# Flight & Train Delay Risk Forecaster — Insights Report

**Weintern Internship Project Programme | Track 4 — Data Analytics (Project 1)**

---

## Executive Summary

Across **17,520** scheduled domestic flights in India during 2025 (**17,376** operated flights and **144** cancelled flights), **16.47%** (**2,861** flights) departed more than 30 minutes late. Departure delays are not random—they cluster strongly around **monsoon months (June–September)**, **evening peak departure hours (17:00 IST)**, **severe weather (low visibility, rain, and thunderstorms)**, and specific **routes and carriers**.

---

## Key Data & EDA Findings

### 1. Most & Least Reliable Routes
- **Highest Delay Routes**: `DEL - CCU` (**23.8%** delayed), `DEL - BLR` (**20.9%**), and `BOM - BLR` (**19.6%**).
- **Most Reliable Routes**: `BLR - MAA` (**11.4%** delayed), `MAA - HYD` (**12.7%**), and `AMD - DEL` (**13.2%**).
- **Origin City Impact**: Delhi (`DEL`, **19.5%**, avg delay **18.5 min**) and Kolkata (`CCU`, **18.1%**) experience more delays than Chennai (`MAA`, **14.5%**) and Bengaluru (`BLR`, **14.8%**).

### 2. Carrier Punctuality
- **Demo Air Three** is the most punctual carrier (**14.4%** delayed >30 min).
- **Demo Air One** sits near the network average (**15.7%** delayed).
- **Demo Air Two** records the highest delay rate (**19.5%** delayed).

### 3. Time-of-Day & Weekday Patterns
- **Hourly Trend**: Morning departures (`08:00` and `11:00`) are the safest (**12.2%** delayed), whereas **17:00 IST (5:00 PM)** peaks at **23.3%** delayed. No delays occurred in the sparse `01:00–04:00` overnight window.
- **Weekday Trend**: **Friday** records the highest delay share (**18.0%**) while **Saturday** is the lowest (**15.5%**).

### 4. Monsoon & Weather Impact
- **Monsoon Effect (June–September)**: Delay rates surge to **20.3%–21.9%** (peaking at **21.9%** in June and **26.1%** on June Mondays), compared to **13.3%–15.2%** across the rest of the year (lowest in December at **13.3%**).
- **Weather Drivers**: Low visibility (`visibility_km`), heavy rainfall (`precipitation_mm`), thunderstorms, and high wind speeds (`wind_speed_kmh`) are the strongest predictors of >30-minute delays.

---

## Predictive Model & Traveler Decision Tool

To turn these patterns into an actionable traveler tool:
- **Model**: A **CV-tuned Gradient Boosting Classifier** (`n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8`) trained with cyclical time encodings (`hour_sin/cos`, `day_sin/cos`, `month_sin/cos`), monsoon indicator, route/carrier descriptors, and origin weather features.
- **Evaluation (Held-Out Test Set, `n = 3,476`)**:
  - Outperforms Naive and Logistic Regression baselines on **PR-AUC (`0.3422`)** and **Brier Score (`0.1268`)**, with **ROC-AUC = `0.6609`** (95% bootstrap CI `[0.6354, 0.6869]`).
  - With an out-of-fold CV-tuned decision threshold (`0.185`), Recall improves from `9.3%` (at `0.50`) to **`46.2%`** (`F1 = 0.3568`, `Precision = 29.1%`).
- **Interactive Streamlit App (`03_Prediction_Model/app.py`)** — Live at https://ds-minor-weinternproject-8gzepspnccl3bptctanesj.streamlit.app/:
  - Displays live calibrated delay risk percentage (`Low <20%`, `Medium 20–40%`, `High >=40%`), supports optional live Open-Meteo origin airport weather, recommends lower-risk carrier/hour alternatives, and visualizes route hourly delays, carrier comparisons, and monsoon heatmaps.

---

## Practical Recommendations for Travelers
1. **Book Morning Departures**: Prefer `08:00–11:00` slots over `17:00` evening departures on high-delay corridors like `DEL - CCU` and `DEL - BLR`.
2. **Choose Higher-Punctuality Carriers**: Prefer `Demo Air Three` or `Demo Air One` over `Demo Air Two` when schedule options match.
3. **Plan Extra Buffer in Monsoon Season**: Expect ~7–8 percentage points higher delay risk from June through September, especially during rain or low-visibility forecasts.
