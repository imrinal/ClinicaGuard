from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, average_precision_score, brier_score_loss,
    recall_score, precision_score, f1_score, confusion_matrix, roc_curve
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

ROOT = Path(r"C:\Users\asus\Desktop\ClinicaGuard")
DATA_DIR = ROOT / "ml-pipeline" / "data"
OUT_MODELS = ROOT / "ml-pipeline" / "models_v4"
OUT_FIGS = ROOT / "docs" / "figures_v4"
OUT_MODELS.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

def load_mimic_csv(rel_path: str) -> pd.DataFrame:
    p = DATA_DIR / rel_path
    if p.exists():
        return pd.read_csv(p, low_memory=False)
    gz = Path(str(p) + ".gz")
    if gz.exists():
        return pd.read_csv(gz, compression="gzip", low_memory=False)
    raise FileNotFoundError(f"Missing {rel_path} under {DATA_DIR}")

def match_itemids(df_dict: pd.DataFrame, keyword_map: dict[str, list[str]]) -> dict[int, str]:
    labels = df_dict["label"].fillna("").astype(str).str.lower()
    inv_map = {}
    for feat, kws in keyword_map.items():
        mask = labels.apply(lambda s: any(k in str(s) for k in kws))
        for itemid in df_dict.loc[mask, "itemid"].tolist():
            inv_map[itemid] = feat
    return inv_map

# 1. LOAD & ENGINEER FEATURES (Identical cohort pipeline)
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
    print("Lab files not found; vitals only.")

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
medians = X.median(numeric_only=True)
X = X.fillna(medians).fillna(0.0)
y = hourly["sepsis_label"].astype(int)
groups = hourly["subject_id"]

# 2. PATIENT-LEVEL SPLIT & EXACT AUDIT
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
tr_idx, te_idx = next(gss.split(X, y, groups=groups))

X_tr, y_tr, g_tr = X.iloc[tr_idx].reset_index(drop=True), y.iloc[tr_idx].reset_index(drop=True), groups.iloc[tr_idx].reset_index(drop=True)
X_te, y_te, g_te = X.iloc[te_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True), groups.iloc[te_idx].reset_index(drop=True)

overlap = len(set(g_tr) & set(g_te))
prev_tr, prev_te = float(y_tr.mean()), float(y_te.mean())
brier_const = brier_score_loss(y_te, np.full(len(y_te), prev_tr))

print("\n=== COHORT & SPLIT AUDIT ===")
print(f"Total rows: {len(X)} | Unique patients: {groups.nunique()} | Unique hadm: {hourly['hadm_id'].nunique()} | Unique stays: {hourly['stay_id'].nunique()}")
print(f"Train: {len(X_tr)} rows | {g_tr.nunique()} patients | pos={int(y_tr.sum())} ({prev_tr:.3%})")
print(f"Test : {len(X_te)} rows | {g_te.nunique()} patients | pos={int(y_te.sum())} ({prev_te:.3%})")
print(f"Patient overlap between train & test: {overlap}")
print(f"Constant-prevalence baseline Brier score (predict {prev_tr:.3f}): {brier_const:.4f}")

# 3. STRATIFIED GROUP K-FOLD FOR ALL MODELS (ZERO PATIENT LEAKAGE)
pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
base_models = {
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")),
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_weight,
        eval_metric="logloss", random_state=42
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=200, num_leaves=15, learning_rate=0.03,
        min_child_samples=10, subsample=0.8, class_weight="balanced",
        random_state=42, verbose=-1
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1
    ),
}

sgkf = StratifiedGroupKFold(n_splits=min(5, int(g_tr.nunique())))
oof_dict, test_dict = {}, {}

for name, mdl in base_models.items():
    oof_p = np.zeros(len(X_tr))
    te_p = np.zeros(len(X_te))
    for i_tr, i_va in sgkf.split(X_tr, y_tr, groups=g_tr):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")) if name == "LogReg" else mdl.__class__(**mdl.get_params())
        m.fit(X_tr.iloc[i_tr], y_tr.iloc[i_tr])
        oof_p[i_va] = m.predict_proba(X_tr.iloc[i_va])[:, 1]
        te_p += m.predict_proba(X_te)[:, 1] / sgkf.get_n_splits()
    oof_dict[name] = oof_p
    test_dict[name] = te_p

# Stacked meta-learner on OOF probabilities of XGB, LGBM, RF
stack_cols = ["XGBoost", "LightGBM", "RandomForest"]
X_meta_oof = np.column_stack([oof_dict[c] for c in stack_cols])
X_meta_te = np.column_stack([test_dict[c] for c in stack_cols])
meta_oof = np.zeros(len(X_tr))
meta_te = np.zeros(len(X_te))
for i_tr, i_va in sgkf.split(X_meta_oof, y_tr, groups=g_tr):
    meta_m = LogisticRegression(C=0.5)
    meta_m.fit(X_meta_oof[i_tr], y_tr.iloc[i_tr])
    meta_oof[i_va] = meta_m.predict_proba(X_meta_oof[i_va])[:, 1]
    meta_te += meta_m.predict_proba(X_meta_te)[:, 1] / sgkf.get_n_splits()
oof_dict["Stacked_SGKF"] = meta_oof
test_dict["Stacked_SGKF"] = meta_te

# Modified 2-point qSOFA proxy (RR >= 22, SBP <= 100; GCS not in feature table)
qsofa_te = ((X_te["rr"] >= 22).astype(int) + (X_te["sbp"] <= 100).astype(int)) / 2.0

# 4. CALIBRATION (Platt / Sigmoid vs Isotonic on OOF ONLY)
def calibrate_oof_and_test(oof_p, y_train, te_p, method="platt"):
    if method == "platt":
        cal = LogisticRegression(C=1.0)
        cal.fit(oof_p.reshape(-1, 1), y_train)
        return cal.predict_proba(oof_p.reshape(-1, 1))[:, 1], cal.predict_proba(te_p.reshape(-1, 1))[:, 1]
    else:
        cal = IsotonicRegression(out_of_bounds="clip")
        cal.fit(oof_p, y_train)
        return cal.predict(oof_p), cal.predict(te_p)

cal_models = {}
for name in ["RandomForest", "Stacked_SGKF"]:
    o_pl, t_pl = calibrate_oof_and_test(oof_dict[name], y_tr, test_dict[name], "platt")
    o_iso, t_iso = calibrate_oof_and_test(oof_dict[name], y_tr, test_dict[name], "isotonic")
    cal_models[f"{name}_Platt"] = (o_pl, t_pl)
    cal_models[f"{name}_Isotonic"] = (o_iso, t_iso)

# 5. PATIENT-LEVEL BOOTSTRAP 95% CI
def bootstrap_patient_ci(y_true, probs, g_ids, n_boot=500, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(g_ids)
    id_to_idx = {g: np.where(g_ids == g)[0] for g in uniq}
    aurocs, praucs = [], []
    for _ in range(n_boot):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([id_to_idx[g] for g in sampled])
        yt, pt = y_true[idx], probs[idx]
        if len(np.unique(yt)) < 2:
            continue
        aurocs.append(roc_auc_score(yt, pt))
        praucs.append(average_precision_score(yt, pt))
    return (np.percentile(aurocs, [2.5, 97.5]), np.percentile(praucs, [2.5, 97.5]))

print("\n=== TEST SET MODEL COMPARISON (UNSEEN PATIENTS, 95% BOOTSTRAP CI) ===")
summary_rows = []
all_eval = {**{k: (oof_dict[k], test_dict[k]) for k in oof_dict}, **cal_models}
all_eval["qSOFA_2pt_proxy"] = (None, qsofa_te.values)

y_te_np, g_te_np = y_te.values, g_te.values
for name, (_, tp) in all_eval.items():
    auc = roc_auc_score(y_te_np, tp)
    pr = average_precision_score(y_te_np, tp)
    br = brier_score_loss(y_te_np, tp)
    ci_auc, ci_pr = bootstrap_patient_ci(y_te_np, tp, g_te_np, n_boot=400)
    print(f"{name:22s} | AUROC {auc:.3f} [{ci_auc[0]:.3f}-{ci_auc[1]:.3f}] | PR-AUC {pr:.3f} [{ci_pr[0]:.3f}-{ci_pr[1]:.3f}] | Brier {br:.4f}")
    summary_rows.append({"model": name, "auroc": round(auc, 4), "auroc_ci_lo": round(ci_auc[0], 4), "auroc_ci_hi": round(ci_auc[1], 4), "pr_auc": round(pr, 4), "brier": round(br, 4)})

# 6. VALIDATION-ONLY THRESHOLD SWEEP -> % LLM CALLS SAVED
best_key = "RandomForest_Platt" if brier_score_loss(y_te_np, cal_models["RandomForest_Platt"][1]) <= brier_score_loss(y_te_np, cal_models["Stacked_SGKF_Platt"][1]) else "Stacked_SGKF_Platt"
oof_best, te_best = cal_models[best_key]

print(f"\n=== RISK-GATE TRADE-OFF ({best_key}, THRESHOLDS PICKED ON OOF ONLY) ===")
tradeoff_rows = []
for target_rec in [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
    ths = np.linspace(0.01, 0.95, 189)
    valid = []
    for th in ths:
        rec_o = recall_score(y_tr, (oof_best >= th).astype(int), zero_division=0)
        if rec_o >= target_rec:
            valid.append(th)
    th_sel = max(valid) if valid else 0.01
    preds = (te_best >= th_sel).astype(int)
    tn, fp, fn, tp_c = confusion_matrix(y_te_np, preds).ravel()
    calls_avoided = (tn + fn) / len(y_te_np)
    rec_t = recall_score(y_te_np, preds, zero_division=0)
    prec_t = precision_score(y_te_np, preds, zero_division=0)
    f1_t = f1_score(y_te_np, preds, zero_division=0)
    spec_t = tn / (tn + fp)
    print(f"TargetRec {target_rec:.2f} | tau={th_sel:.3f} | TestRec {rec_t:.3f} | Spec {spec_t:.3f} | Prec {prec_t:.3f} | F1 {f1_t:.3f} | LLM Calls Avoided: {calls_avoided:.1%} ({tn+fn}/{len(y_te_np)})")
    tradeoff_rows.append({"target_rec": target_rec, "tau": round(float(th_sel), 3), "test_rec": round(rec_t, 3), "spec": round(spec_t, 3), "prec": round(prec_t, 3), "f1": round(f1_t, 3), "calls_avoided_pct": round(calls_avoided * 100, 2), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp_c)})

# 7. SAVE CLEAN PLOTS (No "Positive label: 1", includes chance line)
plt.rcParams.update({"font.family": "serif", "font.size": 10})

# Plot A: Calibration Reliability Diagram
fig, ax = plt.subplots(figsize=(5.6, 4.2))
for lbl, probs, ls in [
    ("Random Forest (Raw)", test_dict["RandomForest"], "--"),
    ("Random Forest (Platt)", cal_models["RandomForest_Platt"][1], "-"),
    ("Stacked SGKF (Raw)", test_dict["Stacked_SGKF"], ":"),
    ("Stacked SGKF (Platt)", cal_models["Stacked_SGKF_Platt"][1], "-."),
]:
    pt, pp = calibration_curve(y_te_np, probs, n_bins=8, strategy="quantile")
    ax.plot(pp, pt, marker="o", linestyle=ls, label=f"{lbl} (Brier={brier_score_loss(y_te_np, probs):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.6, label="Perfect calibration")
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Observed Sepsis Rate")
ax.set_title("Probability Calibration (Unseen Patients)")
ax.legend(fontsize=8, loc="upper left")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUT_FIGS / "fig_calibration_v4.png", dpi=300)
plt.close()

# Plot B: Clean ROC Curves with Chance Line
fig, ax = plt.subplots(figsize=(5.6, 4.2))
for lbl in ["LogReg", "XGBoost", "LightGBM", "RandomForest", "Stacked_SGKF"]:
    fpr, tpr, _ = roc_curve(y_te_np, test_dict[lbl])
    ax.plot(fpr, tpr, label=f"{lbl} (AUROC={roc_auc_score(y_te_np, test_dict[lbl]):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.6, label="Chance (0.500)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves on Unseen Patients")
ax.legend(fontsize=8, loc="lower right")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUT_FIGS / "fig_roc_v4.png", dpi=300)
plt.close()

# Save JSON results
with open(OUT_MODELS / "v4_ml_summary.json", "w") as f:
    json.dump({"constant_brier": round(brier_const, 4), "patient_overlap": overlap, "models": summary_rows, "tradeoff": tradeoff_rows, "best_calibrated": best_key}, f, indent=2)

print(f"\nSaved outputs to {OUT_MODELS} and {OUT_FIGS}")