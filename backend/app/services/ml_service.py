from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = ROOT / "ml-pipeline" / "models"


class SepsisMLService:
    def __init__(self) -> None:
        self.xgb = joblib.load(MODELS_DIR / "xgb_model_v2.joblib")
        self.lgbm = joblib.load(MODELS_DIR / "lgbm_model_v2.joblib")
        self.rf = joblib.load(MODELS_DIR / "rf_model_v2.joblib")
        self.meta = joblib.load(MODELS_DIR / "meta_logreg.joblib")
        self.feature_cols: list[str] = joblib.load(MODELS_DIR / "feature_cols_v2.joblib")
        self.medians: dict[str, float] = joblib.load(MODELS_DIR / "feature_medians_v2.joblib")
        self.threshold: float = float(joblib.load(MODELS_DIR / "rag_threshold.joblib"))

    @staticmethod
    def _is_missing(val: float | None) -> bool:
        return val is None or (isinstance(val, float) and np.isnan(val))

    def predict(self, vitals_row: dict[str, float | None]) -> dict:
        row: dict[str, float] = {}
        for col in self.feature_cols:
            if col.endswith("_missing"):
                base_col = col.removesuffix("_missing")
                row[col] = 1.0 if self._is_missing(vitals_row.get(base_col)) else 0.0
                continue

            val = vitals_row.get(col)
            if self._is_missing(val):
                val = self.medians.get(col, 0.0)
            val_f = float(val)

            # Model was trained on Fahrenheit (median 98.4); convert Celsius inputs automatically
            if col == "temp" and val_f < 50.0:
                val_f = (val_f * 9.0 / 5.0) + 32.0

            row[col] = val_f

        X = pd.DataFrame([row], columns=self.feature_cols)
        p_xgb = float(self.xgb.predict_proba(X)[0, 1])
        p_lgbm = float(self.lgbm.predict_proba(X)[0, 1])
        p_rf = float(self.rf.predict_proba(X)[0, 1])

        meta_input = np.array([[p_xgb, p_lgbm, p_rf]])
        risk_score = float(self.meta.predict_proba(meta_input)[0, 1])

        return {
            "risk_score": round(risk_score, 4),
            "threshold": self.threshold,
            "trigger_rag": bool(risk_score >= self.threshold),
            "base_probs": {
                "xgb": round(p_xgb, 4),
                "lgbm": round(p_lgbm, 4),
                "rf": round(p_rf, 4),
            },
        }