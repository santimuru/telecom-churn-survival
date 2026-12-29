# Telecom Churn Survival Analysis

> **Live demo:** [telecom-churn-survival-santiagomuru.streamlit.app](https://telecom-churn-survival-santiagomuru.streamlit.app/)

Traditional churn models answer _will this customer leave?_, a binary yes/no. This project goes further: **when will they leave?** Survival analysis treats customer tenure as a time-to-event problem, quantifying urgency alongside likelihood and enabling prioritized retention interventions.

---

## Live Dashboard

Five sections, one continuous reading per section (no charts buried in nested tabs):

| Section         | What you'll find                                                                 |
| --------------- | -------------------------------------------------------------------------------- |
| Brief           | Business context, KPIs, methodology, key findings                                |
| Survival        | Kaplan-Meier curves by segment, survival heatmap, Cox PH forest plot             |
| Model & Drivers | ROC, precision-recall, calibration (LR vs. RF vs. XGBoost) plus SHAP attribution |
| Simulator       | Enter any customer profile: churn probability + SHAP waterfall + Cox curve       |
| Impact          | Lift curve, ROI calculator, sensitivity analysis vs. targeting %                 |

---

## Why Survival Analysis

Binary classification models tell you _if_ a customer will churn. Survival analysis adds the time dimension:

| Technique                    | What it models                                                        |
| ---------------------------- | --------------------------------------------------------------------- |
| Kaplan-Meier                 | Non-parametric survival curves by segment, with log-rank significance |
| Cox Proportional Hazards     | Hazard ratios per feature · which variables accelerate or protect     |
| XGBoost classifier           | Overall churn probability optimized for AUC-ROC                       |
| XGBoost pred_contribs (SHAP) | Local + global feature attribution for the classification model       |

Together they answer: who is at risk, how urgent is it, and why · in one unified dashboard.

---

## Key Results

- **Contract type** is the strongest predictor: month-to-month customers have materially shorter median survival than 1- or 2-year contract holders (exact values shown on the live dashboard).
- **Targeting the top 20%** by churn score captures about half of all churners (51%) · a 2.5x lift over random selection.
- **Online Security and Tech Support** are the strongest protective factors in the Cox model after contract length (HR 0.57 and 0.63, p < 0.001).
- Customers with above-median monthly charges churn at substantially higher rates than those below (computed live in the dashboard).

---

## Dataset

IBM Telco Customer Churn · 7,043 customers, 19 features, 26.5% churn rate. Publicly available on Kaggle.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Train models (downloads dataset automatically if not present):

```bash
python src/train.py
```

Run the dashboard:

```bash
streamlit run app/app.py
```

---

## Project Structure

```
telecom-churn-survival/
├── app/app.py          Streamlit dashboard (5 sections)
├── src/train.py        Training pipeline: KM + Cox + classification + SHAP
├── models/             Serialized artifacts (joblib)
├── data/               Dataset (Telco-Customer-Churn.csv)
└── requirements.txt
```

---

## Author

**Santiago Martinez** - Data Analyst

- Portfolio: https://santimuru.github.io
- LinkedIn: https://www.linkedin.com/in/santiago-martinez-pezzatti-4241a3165/
- GitHub: https://github.com/santimuru
