from pathlib import Path
import pandas as pd

def test_dataset_exists():
    root = Path(__file__).resolve().parents[1]
    p = root / "data/raw/customer_churn.csv"
    assert p.exists()
    df = pd.read_csv(p)
    assert len(df) > 1000
    assert "churn" in df.columns
