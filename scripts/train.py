from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

def main():
    root = Path(__file__).resolve().parents[1]
    data_path = root / "data/processed/customer_churn_clean.csv"
    if not data_path.exists():
        raise FileNotFoundError("Run: python scripts/make_data.py")

    df = pd.read_csv(data_path)
    y = df["churn"].astype(int)
    X = df.drop(columns=["churn","customer_id"])

    cat_cols = ["contract_type","payment_method"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=350,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    clf = Pipeline([("preprocess", pre), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)
    proba = clf.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    out_dir = root / "outputs"
    out_dir.mkdir(exist_ok=True)
    joblib.dump(clf, out_dir / "churn_model.joblib")

    print(f"Saved model to outputs/churn_model.joblib")
    print(f"Holdout ROC-AUC: {auc:.3f}")

if __name__ == "__main__":
    main()
