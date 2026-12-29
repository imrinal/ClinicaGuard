import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

ROOT = Path(r"C:\Users\asus\Desktop\ClinicaGuard")
DATA_DIR = ROOT / "ml-pipeline" / "data"
OUT_MODELS = ROOT / "ml-pipeline" / "models_v4"
OUT_MODELS.mkdir(parents=True, exist_ok=True)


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


def build_cohort_features():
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
        .mean()
        .unstack("feature")
        .reset_index()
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
                .mean()
                .unstack("lab_feat")
                .reset_index()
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
    medians = X.median(numeric_only=True)
    X = X.fillna(medians).fillna(0.0)
    y = hourly["sepsis_label"].astype(int).to_numpy()
    groups = hourly["subject_id"].to_numpy()
    return hourly, X, y, groups, feature_cols


def summarize_split(df: pd.DataFrame, y_arr: np.ndarray, name: str):
    pos_mask = y_arr == 1
    return {
        "split": name,
        "rows": int(len(df)),
        "patients": int(df["subject_id"].nunique()),
        "pos_rows": int(pos_mask.sum()),
        "pos_rate": round(float(pos_mask.mean()), 4),
        "pos_patients": int(df.loc[pos_mask, "subject_id"].nunique()),
    }


def eval_rule_gates(test_df: pd.DataFrame, y_true: np.ndarray):
    results = {}
    rules = {}
    if {"map", "lactate"}.issubset(test_df.columns):
        rules["MAP_lt_65_or_lact_ge_2"] = ((test_df["map"] < 65) | (test_df["lactate"] >= 2.0)).astype(int)
    if {"rr", "sbp"}.issubset(test_df.columns):
        qsofa_pts = (test_df["rr"] >= 22).astype(int) + (test_df["sbp"] <= 100).astype(int)
        rules["qSOFA_proxy_ge_1"] = (qsofa_pts >= 1).astype(int)
        rules["qSOFA_proxy_ge_2"] = (qsofa_pts >= 2).astype(int)

    for name, fired in rules.items():
        fired_arr = fired.to_numpy()
        results[name] = {
            "calls_saved_pct": round(float((fired_arr == 0).mean() * 100.0), 2),
            "recall": round(float(recall_score(y_true, fired_arr, zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, fired_arr, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, fired_arr, zero_division=0)), 4),
        }
    return results


def repeated_sgkf_rf(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, n_splits=5, n_repeats=5, base_seed=42):
    rng = np.random.default_rng(base_seed)
    aurocs, praurs, briers = [], [], []
    for _ in range(n_repeats):
        seed = int(rng.integers(0, 100_000))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(len(y), dtype=float)
        for tr_idx, va_idx in sgkf.split(X, y, groups):
            clf = RandomForestClassifier(
                n_estimators=300,
                random_state=seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
            )
            clf.fit(X.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = clf.predict_proba(X.iloc[va_idx])[:, 1]
        aurocs.append(roc_auc_score(y, oof))
        praurs.append(average_precision_score(y, oof))
        briers.append(brier_score_loss(y, oof))
    return {
        "n_repeats": n_repeats,
        "n_splits": n_splits,
        "auroc_mean": round(float(np.mean(aurocs)), 4),
        "auroc_std": round(float(np.std(aurocs)), 4),
        "prauc_mean": round(float(np.mean(praurs)), 4),
        "prauc_std": round(float(np.std(praurs)), 4),
        "brier_mean": round(float(np.mean(briers)), 4),
        "brier_std": round(float(np.std(briers)), 4),
    }


def main():
    hourly, X, y, groups, feature_cols = build_cohort_features()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_idx, te_idx = next(splitter.split(X, y, groups))

    train_hourly = hourly.iloc[tr_idx].copy()
    test_hourly = hourly.iloc[te_idx].copy()
    y_train, y_test = y[tr_idx], y[te_idx]

    report = {
        "feature_count": len(feature_cols),
        "features": feature_cols,
        "cohort_audit": {
            "full": summarize_split(hourly, y, "full"),
            "train": summarize_split(train_hourly, y_train, "train"),
            "test": summarize_split(test_hourly, y_test, "test"),
        },
        "rule_gates_test": eval_rule_gates(test_hourly, y_test),
        "repeated_sgkf_rf": repeated_sgkf_rf(X, y, groups),
    }

    out_file = OUT_MODELS / "sankalp_gate_upgrades.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()