# Telco Customer Churn Prediction

Predicting which customers are likely to cancel their telecom subscription using machine learning — enabling proactive retention before customers leave.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![sklearn](https://img.shields.io/badge/scikit--learn-1.5-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Project overview

Customer churn is one of the most costly problems in the telecom industry. This project builds and compares three classification models to identify at-risk customers, surfaces the business drivers behind churn, and produces actionable retention recommendations.

**Dataset:** IBM Telco Customer Churn — 7,043 customers, 21 features, 26.5% churn rate  
**Problem type:** Binary classification (Churn: Yes / No)  
**Best model:** XGBoost — ROC-AUC: ~0.84, F1: ~0.63

---

## Key findings

| Driver | Churn rate |
|--------|-----------|
| Month-to-month contract | 42.7% |
| Fibre optic internet | 41.9% |
| Electronic check payment | 45.3% |
| No online security | 41.8% |
| Tenure < 12 months | ~47% |
| Two-year contract | 2.8% |

> New customers on month-to-month contracts paying by electronic check are the highest-risk segment. Enrolling them in annual contracts or autopay could significantly reduce churn.

---

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | ~0.74 | ~0.55 | ~0.77 | ~0.64 | ~0.82 |
| Random Forest | ~0.79 | ~0.63 | ~0.67 | ~0.65 | ~0.83 |
| **XGBoost** | **~0.79** | **~0.63** | **~0.68** | **~0.65** | **~0.84** |

> **Why ROC-AUC over accuracy?** With 73.5% of customers not churning, a model that predicts "No Churn" for everyone achieves 73.5% accuracy — but catches zero churners. ROC-AUC and F1 measure what matters.

---

## Project structure

```
telco-churn-project/
│
├── data/
│   ├── raw/                        # Original CSV (not tracked by git)
│   └── processed/                  # Cleaned dataset
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb      # Fix TotalCharges, encode target, check nulls
│   ├── 02_eda.ipynb                # 9 visualisations, churn driver analysis
│   └── 03_modelling.ipynb          # LR, Random Forest, XGBoost + evaluation
│
├── outputs/
│   └── figures/                    # All charts saved here
│
├── src/
│   └── __init__.py
│
├── requirements.txt
├── SETUP.md
└── README.md
```

---

## Quickstart

**1. Clone the repo**
```bash
git clone https://github.com/YOUR_USERNAME/telco-churn-project.git
cd telco-churn-project
```

**2. Create and activate a virtual environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python -m venv venv
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Add the raw data**

Download the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place the CSV in `data/raw/`.

**5. Run the notebooks in order**
```bash
jupyter notebook
```
Open: `01_data_cleaning.ipynb` → `02_eda.ipynb` → `03_modelling.ipynb`

---

## Notebook walkthrough

### `01_data_cleaning.ipynb`
- Loads 7,043 rows × 21 columns
- Fixes the hidden data quality issue: `TotalCharges` stored as string with 11 blank-space rows
- Encodes the target (`Churn` → `Churn_num`: 1/0)
- Standardises `SeniorCitizen` from 0/1 integers to Yes/No strings
- Confirms zero duplicates

### `02_eda.ipynb`
Nine visualisations exploring what drives churn:
- Class distribution (26.5% churn — class imbalance flagged)
- KDE plots: churned customers leave at avg 18 months vs 38 for retained
- Contract type: month-to-month at 42.7% vs two-year at 2.8%
- Internet service: fibre optic at 41.9%
- Payment method: electronic check at 45.3%
- Add-on services: online security and tech support cut churn by ~27pp
- Demographics: seniors churn at 41.7%, gender makes no difference
- Tenure segments: 0–12 month customers are the highest-risk group
- Correlation heatmap: `TotalCharges` and `tenure` correlate 0.83 → dropped from model

### `03_modelling.ipynb`
- One-hot encodes categoricals with `pd.get_dummies(drop_first=True)`
- 80/20 stratified train/test split (preserves class balance)
- StandardScaler applied to Logistic Regression only (fit on train, transform test)
- Three models trained with class imbalance handling (`class_weight='balanced'` / `scale_pos_weight`)
- Full evaluation: confusion matrix, ROC curve, classification report per model
- Side-by-side comparison chart + overlaid ROC curves
- Feature importance (XGBoost gain) + Logistic Regression coefficients

---

## Tech stack

| Library | Version | Purpose |
|---------|---------|---------|
| pandas | 2.2.2 | Data manipulation |
| numpy | 1.26.4 | Numerical operations |
| matplotlib | 3.9.0 | Visualisation |
| seaborn | 0.13.2 | Statistical plots |
| scikit-learn | 1.5.0 | ML models + evaluation |
| xgboost | 2.0.3 | Gradient boosting |
| jupyter | 1.0.0 | Notebook environment |

---

## Business recommendations

Based on the modelling and EDA findings:

1. **Target new month-to-month customers** — highest churn risk in the first 12 months; a proactive outreach in month 3–6 could offer contract upgrade incentives
2. **Promote autopay** — electronic check customers churn at 45.3% vs ~16% for automatic payment methods; an autopay signup bonus could shift this
3. **Bundle OnlineSecurity and TechSupport** — customers without these churn at ~42% vs ~15% with them; cross-selling these add-ons reduces churn and increases ARPU
4. **Investigate fibre optic satisfaction** — 41.9% churn rate suggests a product/pricing issue worth investigating
5. **Prioritise two-year contracts** — 2.8% churn rate vs 42.7% for month-to-month; the contract is the single biggest loyalty driver

---

## About

Built as a portfolio project to demonstrate end-to-end data science skills: data cleaning, exploratory analysis, feature engineering, and machine learning with scikit-learn and XGBoost.

**Author:** [Your Name](https://linkedin.com/in/yourprofile)  
**Dataset source:** [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
