import inspect
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\asus\Desktop\ClinicaGuard")
ML_DIR = ROOT / "ml-pipeline"
OUT_MODELS = ML_DIR / "models_v4"
OUT_MODELS.mkdir(parents=True, exist_ok=True)


def audit_csv_chunks() -> dict:
    csv_path = ROOT / "ssc_2021_guidelines_rag_clean.csv"
    if not csv_path.exists():
        return {"source_csv_found": False}

    df = pd.read_csv(csv_path, low_memory=False)
    ref_mask = pd.Series(False, index=df.index)
    for col in df.columns:
        cname = str(col).lower()
        if any(k in cname for k in ("section", "type", "category", "chunk_type", "is_ref", "reference")):
            s = df[col].astype(str).str.lower()
            ref_mask = ref_mask | s.str.contains(r"\breference|\bbibliography|acknowledg", regex=True, na=False)

    excluded_ref = int(ref_mask.sum())
    active_clinical = int((~ref_mask).sum())
    return {
        "source_csv_found": True,
        "csv_path": str(csv_path),
        "columns": list(df.columns)[:15],
        "total_rows": int(len(df)),
        "excluded_reference_rows": excluded_ref,
        "active_clinical_rows": active_clinical,
        "matches_expected_138_of_221": (len(df) == 221 and active_clinical == 138 and excluded_ref == 83),
    }


def audit_vector_store_defaults() -> dict:
    for p in (str(ROOT), str(ML_DIR), str(ROOT / "backend")):
        if p not in sys.path:
            sys.path.insert(0, p)

    info = {"import_ok": False}
    try:
        from app.services.vector_store import GuidelineVectorStore

        info["import_ok"] = True
        src = inspect.getsource(GuidelineVectorStore)
        info["rpc_name"] = "hybrid_search_sepsis_guidelines" if "hybrid_search_sepsis_guidelines" in src else "unknown"
        info["default_exclude_references"] = "exclude_references: bool = True" in src
        info["default_rrf_k_60"] = "rrf_k: int = 60" in src
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def main():
    ablation_path = OUT_MODELS / "v4_retrieval_ablation.json"
    ablation = json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else []

    filtered_rows = [r for r in ablation if isinstance(r, dict) and r.get("exclude_ref") is True]
    best_filtered = max(filtered_rows, key=lambda r: r.get("nDCG@5", 0.0)) if filtered_rows else {}

    manifest = {
        "live_rpc_mode": "hybrid_rrf",
        "live_exclude_references_default": True,
        "ablation_best_filtered_mode": best_filtered.get("mode", "dense"),
        "paper_corpus_target": {
            "active_clinical_chunks": 138,
            "excluded_reference_chunks": 83,
            "total_parsed_chunks": 221,
        },
        "csv_audit": audit_csv_chunks(),
        "vector_store_audit": audit_vector_store_defaults(),
        "filtered_ablation": filtered_rows,
    }

    out_path = OUT_MODELS / "retrieval_manifest_v4.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()