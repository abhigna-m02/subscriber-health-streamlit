# 📊 Subscriber Health & A/B Test Dashboard

An interactive Streamlit application for analyzing subscriber churn, retention trends, and the impact of a perks program — built entirely in Python and deployed on Streamlit Cloud.

🔗 **Live App:** [subscriber-health-app-e6lmgsdekvfedkoju4gunu.streamlit.app](https://subscriber-health-app-e6lmgsdekvfedkoju4gunu.streamlit.app)

---

## Overview

This dashboard was built to turn raw subscriber and experiment data into clear, decision-ready insights — the kind a retention or product team would use weekly. It covers three areas: subscriber health monitoring, A/B test evaluation, and individual churn risk prediction.

---

## Features

### 📈 Tab 1 — Subscriber Health Overview
- KPI cards: total subscribers, active, churned, churn rate, retention rate
- Churn rate by tenure group and contract type
- Monthly charges vs churn trend line
- Revenue at risk calculation

### 🧪 Tab 2 — A/B Test Results
- Control vs treatment churn rate comparison
- Two-proportion Z-test with p-value and z-statistic
- Churn reduction by tenure group (grouped bar chart)
- Logistic regression causal analysis — isolates treatment effect after controlling for tenure and monthly charges
- Plain English interpretation of results

### 🎯 Tab 3 — Churn Risk Simulator
- Input sliders: tenure, monthly charges, perks enrollment
- Predicts individual churn probability using a trained logistic regression model
- Risk gauge chart with Low / Medium / High zones
- Personalized recommendations based on risk level
- Batch risk analysis across all customers with revenue at risk summary

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core application language |
| Streamlit | Interactive web app framework |
| Pandas | Data manipulation |
| Plotly | Interactive charts and visualizations |
| Statsmodels | Z-test and logistic regression |
| Scikit-learn | Churn prediction model |
| Git | Version control |

---

## Run Locally

```bash
# Clone the repo
git clone https://github.com/abhigna-m02/subscriber-health-streamlit.git
cd subscriber-health-streamlit

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app runs on `localhost:8501` and works with the built-in simulated dataset — no external data file needed. You can also upload your own CSV via the sidebar.

---

## Data

The app uses a simulated telecom subscriber dataset (~7,000 records) based on the Telco Customer Churn dataset. Variables include tenure, monthly charges, contract type, internet service, and perks program enrollment.

---

## Related Project

This dashboard extends the original A/B test analysis from:
👉 [subscriber-perks-ab-test](https://github.com/abhigna-m02/subscriber-perks-ab-test)

---

## Author

**Abhigna Matam**
[LinkedIn](https://www.linkedin.com/in/abhigna-matam-719b79264/) · [GitHub](https://github.com/abhigna-m02)
