import pandas as pd
from pathlib import Path
import numpy as np

def main():
    # Data is already shipped in data/raw for convenience.
    # This script copies it to data/processed after basic validation.
    root = Path(__file__).resolve().parents[1]
    raw = root / "data/raw/customer_churn.csv"
    out = root / "data/processed/customer_churn_clean.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw)
    required = {"customer_id","tenure_months","monthly_charges","total_charges","contract_type",
                "payment_method","support_calls_last_90d","complaint_flag","premium_plan",
                "usage_gb_month","late_payment_flag","churn"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # basic cleaning
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce").fillna(df["monthly_charges"] * (df["tenure_months"]+1))
    df.to_csv(out, index=False)
    print(f"Wrote: {out} ({len(df)} rows)")

if __name__ == "__main__":
    main()
