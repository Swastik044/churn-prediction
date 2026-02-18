from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any
import joblib
import pandas as pd
from pathlib import Path

@dataclass
class ChurnModel:
    model_path: Path

    def load(self):
        return joblib.load(self.model_path)

    def predict_proba_one(self, payload: Dict[str, Any]) -> float:
        model = self.load()
        df = pd.DataFrame([payload])
        return float(model.predict_proba(df)[:, 1][0])
