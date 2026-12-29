from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(r"C:\Users\asus\Desktop\ClinicaGuard")
DATA_DIR = ROOT / "ml-pipeline" / "data"
MODELS_DIR = ROOT / "ml-pipeline" / "models"
OUT_FIGS = ROOT / "docs" / "figures_v4"
OUT_MODELS = ROOT / "ml-pipeline" / "models_v4"
OUT_FIGS.mkdir(parents=True, exist_ok=True)
OUT_MODELS.mkdir(parents=True, exist_ok=True)

def load_mimic_csv(rel_path: str) -> pd.DataFrame:
    p = DATA_DIR / rel_path
    if p.exists():
        return pd.read_csv(p, low_memory=False)
    gz = Path(str(p) + ".gz")
    if gz.exists():
        return pd.read_csv(gz, compression="gzip", low_memory=False)
    raise FileNotFoundError(f"Missing {rel_path}")

def match_itemids(df_dict: pd.DataFrame, keyword_map: dict[str, list[str]]) -> dict[int, str]:
    labels = df_dict["label"].fillna("").astype(str).str.lower()
    inv_map = {}
    for feat, kws in keyword_map.items():
        mask = labels.apply(lambda s: any(k in str(s) for k in kws))
        for itemid in df_dict.loc[mask, "itemid"].tolist():
            inv_map[itemid] = feat
    return inv_map

# Rebuild exact same feature matrix & unseen-patient test split
d_items = load_mimic_csv("icu/d_items.csv")
diagnoses = load_mimic_csv("hosp/diagnoses_icd.csv")

vital_keywords = {
    "hr": ["heart rate"],
    "sbp": ["non invasive blood pressure systolic", "arterial blood pressure systolic"],
    "map": ["non invasive blood pressure mean", "arterial blood pressure mean"],
    "rr": ["respiratory rate"],
    "spo2": ["spo2", "oxygen saturation"],
    "temp": ["temperature fahrenheit", "temperature celsius"],
}
inv_vital_map = match_itemids(d_items, vital_keywords)

chart = load_mimic_csv("icu/chartevents.csv")
chart = chart[chart["itemid"].isin(inv_vital_map.keys())].copy()
chart["charttime"] = pd.to_datetime(chart["charttime"])
chart["valuenum"] = pd.to_numeric(chart["valuenum"], errors="coerce")
chart = chart.dropna(subset=["valuenum", "stay_id"])
chart["feature"] = chart["itemid"].map(inv_vital_map)
chart["hour_bin"] = chart["charttime"].dt.floor("h")

hourly = (
    chart.groupby(["subject_id", "hadm_id", "stay_id", "hour_bin", "feature"])["valuenum"]
    .mean().unstack("feature").reset_index()
)

try:
    labs = load_mimic_csv("hosp/labevents.csv")
    d_lab = load_mimic_csv("hosp/d_labitems.csv")
    lab_keywords = {
        "lactate": ["lactate"],
        "wbc": ["white blood cells", "wbc"],
        "creatinine": ["creatinine"],
        "platelets": ["platelet count"],
    }
    inv_lab_map = match_itemids(d_lab, lab_keywords)
    if inv_lab_map:
        labs = labs[labs["itemid"].isin(inv_lab_map.keys())].copy()
        labs["charttime"] = pd.to_datetime(labs["charttime"])
        labs["valuenum"] = pd.to_numeric(labs["valuenum"], errors="coerce")
        labs = labs.dropna(subset=["valuenum", "hadm_id"])
        labs["lab_feat"] = labs["itemid"].map(inv_lab_map)
        labs["hour_bin"] = labs["charttime"].dt.floor("h")
        lab_hourly = (
            labs.groupby(["hadm_id", "hour_bin", "lab_feat"])["valuenum"]
            .mean().unstack("lab_feat").reset_index()
        )
        hourly = hourly.merge(lab_hourly, on=["hadm_id", "hour_bin"], how="left")
except FileNotFoundError:
    pass

codes = diagnoses["icd_code"].astype(str).str.upper().str.replace(".", "", regex=False)
sepsis_hadms = set(diagnoses.loc[codes.str.startswith(("99591", "99592", "A40", "A41")), "hadm_id"])
hourly["sepsis_label"] = hourly["hadm_id"].isin(sepsis_hadms).astype(int)
hourly = hourly.sort_values(["stay_id", "hour_bin"]).reset_index(drop=True)

base_cols = [c for c in ["hr", "sbp", "map", "rr", "spo2", "temp", "lactate", "wbc", "creatinine", "platelets"] if c in hourly.columns]
feature_cols = list(base_cols)
for c in [col for col in ["hr", "map", "lactate"] if col in hourly.columns]:
    hourly[f"{c}_diff_3h"] = hourly.groupby("stay_id")[c].diff(3)
    hourly[f"{c}_missing"] = hourly[c].isna().astype(int)
    feature_cols.extend([f"{c}_diff_3h", f"{c}_missing"])

X = hourly[feature_cols].copy()
for c in base_cols:
    X[c] = hourly.groupby("stay_id")[c].ffill()
for c in [col for col in feature_cols if col.endswith("_diff_3h")]:
    X[c] = X[c].fillna(0.0)
X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
y = hourly["sepsis_label"].astype(int)
groups = hourly["subject_id"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
_, te_idx = next(gss.split(X, y, groups=groups))
X_te = X.iloc[te_idx].reset_index(drop=True)

# Load saved Random Forest model (highest standalone AUROC & best Brier)
rf_model = joblib.load(MODELS_DIR / "rf_model_v2.joblib")
explainer = shap.TreeExplainer(rf_model)

# Sample up to 600 unseen-patient rows for fast, crisp plotting
X_sample = X_te.sample(n=min(600, len(X_te)), random_state=42)
shap_vals = explainer.shap_values(X_sample)

# Handle both SHAP output formats: list[arr0, arr1] or 3D array (n, f, 2)
if isinstance(shap_vals, list):
    sv_pos = shap_vals[1]
elif shap_vals.ndim == 3:
    sv_pos = shap_vals[:, :, 1]
else:
    sv_pos = shap_vals

mean_abs = pd.Series(np.abs(sv_pos).mean(axis=0), index=X_sample.columns).sort_values(ascending=False)
print("\n=== TOP 10 SHAP FEATURES (Mean |SHAP|, Sepsis Class) ===")
for feat, val in mean_abs.head(10).items():
    print(f"{feat:18s}: {val:.4f}")

# Save JSON ranking
with open(OUT_MODELS / "v4_shap_ranking.json", "w") as f:
    json.dump({k: round(float(v), 5) for k, v in mean_abs.items()}, f, indent=2)

# Plot 1: Global SHAP Beeswarm Summary
plt.figure(figsize=(6.4, 4.4))
shap.summary_plot(sv_pos, X_sample, show=False, max_display=10)
plt.title("SHAP Feature Attribution (Unseen Patients)", fontsize=11)
plt.tight_layout()
plt.savefig(OUT_FIGS / "fig_shap_summary_v4.png", dpi=300, bbox_inches="tight")
plt.close()

# Plot 2: Mean |SHAP| Bar Chart
plt.figure(figsize=(5.8, 3.8))
mean_abs.head(10).iloc[::-1].plot(kind="barh", color="#2563EB")
plt.xlabel("Mean |SHAP Value| (Impact on Sepsis Probability)")
plt.title("Top 10 Global Feature Importances (SHAP)")
plt.grid(axis="x", alpha=0.25)
plt.tight_layout()
plt.savefig(OUT_FIGS / "fig_shap_bar_v4.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved SHAP plots to {OUT_FIGS}")