# Customer Churn Prediction (Classification)

A GitHub-ready ML project that mirrors your resume bullet: *churn prediction using Logistic Regression / Random Forest*.

## What this project demonstrates
- Synthetic but realistic churn dataset (contract type, tenure, billing, support signals).
- End-to-end pipeline: cleaning → feature engineering → model training → evaluation.
- RandomForest baseline with ROC-AUC + classification report.
- Saved model artifact for inference.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
```bash
python scripts/make_data.py
```
```bash
python scripts/train.py
```
```bash
python scripts/evaluate.py
```

## Repo structure
- `data/raw/customer_churn.csv (included)`
- `data/processed/customer_churn_clean.csv`
- `scripts/make_data.py`
- `scripts/train.py`
- `scripts/evaluate.py`
- `src/churn_inference.py`
- `outputs/churn_model.joblib`

## Outputs you should expect
- **Primary metric:** ROC-AUC (holdout)
- **Secondary:** Precision/Recall/F1
