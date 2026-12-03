# Flight & Train Delay Risk Forecaster

**Weintern Internship Project Programme — Track 4 | Data Analytics | Project 1**

[![Live Streamlit App](https://img.shields.io/badge/Streamlit-Live%20App-075954?style=for-the-badge&logo=streamlit)](https://ds-minor-weinternproject-8gzepspnccl3bptctanesj.streamlit.app/)

- **Live Deployed App**: https://ds-minor-weinternproject-8gzepspnccl3bptctanesj.streamlit.app/
- **Repository**: https://github.com/aadeshbhamare/ds-minor-weinternproject

An end-to-end data cleaning, exploratory data analysis, predictive modelling, and interactive Streamlit forecasting app that estimates the probability of a flight departure delay exceeding 30 minutes using cyclical time encodings, route/carrier descriptors, and airport weather conditions.

## Project Structure

- `01_Data/` — Raw airline delay (`airline_delay_raw.csv`) and flight-linked weather (`weather_raw.csv`) datasets.
- `02_Python_notebook/` — Data cleaning & EDA notebooks (`Flight_Delay_Forecaster.ipynb`, `Weather_flight_EDA_analysis (2).ipynb`), cleaned dataset (`flight_weather_complete.csv`), and offline static `dashboard.html`.
- `03_Prediction_Model/` —
  - `Flight_Delay_Prediction_Model.ipynb` — Complete modelling & imbalanced-class evaluation notebook (Naive & Logistic Regression baselines vs. CV-tuned Gradient Boosting Classifier).
  - `flight_delay_model.joblib` & `model_metadata.json` — Trained Scikit-learn pipeline and evaluation/UI metadata.
  - `app.py` — Real-time interactive Streamlit forecaster with scenario presets, optional live Open-Meteo airport weather fetching, smart carrier/hour alternative recommender, and Plotly analytics.
  - `requirements.txt` — Lightweight runtime dependencies for Streamlit Community Cloud.
- `04_Report/` — Insights & final presentation assets.

## Model Summary (Held-Out Test Set, `n = 3,476`)

- **Model**: `GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8)`
- **ROC-AUC**: `0.6609` (95% CI `[0.6354, 0.6869]`)
- **PR-AUC**: `0.3422` (vs. `0.1646` baseline)
- **Brier Score**: `0.1268` (well-calibrated probability estimates)
- **CV-Optimal F1 Threshold (`0.185`)**: Precision `29.07%`, Recall `46.15%`, F1 `0.3568`

## Run Locally

```bash
pip install -r 03_Prediction_Model/requirements.txt
streamlit run 03_Prediction_Model/app.py
```

## Deploy Live on Streamlit Community Cloud

The app is live at: **https://ds-minor-weinternproject-8gzepspnccl3bptctanesj.streamlit.app/**

To redeploy your own fork:
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** → select `aadeshbhamare/ds-minor-weinternproject`, branch `main`, and **Main file path** `03_Prediction_Model/app.py` → click **Deploy**.

