from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

def main():
    root = Path(__file__).resolve().parents[1]
    model_path = root / "outputs/churn_model.joblib"
    data_path = root / "data/processed/customer_churn_clean.csv"

    clf = joblib.load(model_path)
    df = pd.read_csv(data_path)

    y_true = df["churn"].astype(int)
    X = df.drop(columns=["churn","customer_id"])

    preds = clf.predict(X)
    print("Confusion matrix:")
    print(confusion_matrix(y_true, preds))
    print("
Classification report:")
    print(classification_report(y_true, preds, digits=3))

if __name__ == "__main__":
    main()
