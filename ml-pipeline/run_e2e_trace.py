import asyncio
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(r"C:\Users\asus\Desktop\ClinicaGuard")
ML_DIR = ROOT / "ml-pipeline"
OUT_MODELS = ML_DIR / "models_v4"
OUT_MODELS.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sanitize_row(row: dict) -> dict:
    clean = {}
    for k, v in row.items():
        if isinstance(v, (pd.Timestamp, np.datetime64)):
            clean[k] = str(v)
        elif isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            clean[k] = None if math.isnan(float(v)) else float(v)
        elif pd.isna(v):
            clean[k] = None
        else:
            clean[k] = v
    return clean


def extract_prob_from_ml(out) -> float:
    if isinstance(out, dict):
        for key in ("risk_score", "prob", "probability", "p_gate", "score"):
            if key in out and out[key] is not None:
                return float(out[key])
    arr = np.atleast_1d(np.asarray(out, dtype=float))
    return float(arr[-1]) if arr.size else 0.0


def load_backend_components():
    for p in (str(ROOT), str(ML_DIR), str(ROOT / "backend")):
        if p not in sys.path:
            sys.path.insert(0, p)

    from app.services.ml_service import SepsisMLService
    from app.services.vector_store import GuidelineVectorStore
    from app.agents.retriever import RetrieverAgent
    from app.agents.reasoner import ReasonerAgent
    from app.agents.verifier import VerifierAgent

    log("Initializing SepsisMLService...")
    ml_svc = SepsisMLService()
    log("Initializing GuidelineVectorStore...")
    vec_store = GuidelineVectorStore()
    log("Initializing RetrieverAgent, ReasonerAgent, VerifierAgent...")
    retriever = RetrieverAgent(vector_store=vec_store)
    reasoner = ReasonerAgent()
    verifier = VerifierAgent()
    return ml_svc, vec_store, retriever, reasoner, verifier


async def call_with_timeout(label: str, fn, *args, timeout_s: float = 45.0, **kwargs):
    log(f"  -> {label} (timeout={timeout_s}s)...")
    t0 = time.perf_counter()
    res = await asyncio.wait_for(asyncio.to_thread(fn, *args, **kwargs), timeout=timeout_s)
    log(f"  <- {label} finished in {time.perf_counter() - t0:.2f}s")
    return res


async def run_trace(n_cases: int = 10, tau: float = 0.295, max_retries: int = 1, max_scan: int = 100):
    from run_gate_upgrades import build_cohort_features

    log("Building cohort features...")
    hourly, X, y, groups, _ = build_cohort_features()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    _, te_idx = next(splitter.split(X, y, groups))
    test_hourly = hourly.iloc[te_idx].reset_index(drop=True)

    ml_svc, _, retriever, reasoner, verifier = load_backend_components()

    triggered = []
    scan_limit = min(max_scan, len(test_hourly))
    log(f"Scanning up to {scan_limit} test rows for risk_score >= {tau}...")
    probs_seen = []
    for i in range(scan_limit):
        row_clean = sanitize_row(test_hourly.iloc[i].to_dict())
        ml_out = ml_svc.predict(row_clean)
        p_gate = extract_prob_from_ml(ml_out)
        probs_seen.append(p_gate)
        if p_gate >= tau:
            triggered.append((i, row_clean, p_gate, ml_out))
        if len(triggered) >= n_cases:
            break

    log(f"Selected {len(triggered)} triggered cases (max seen={max(probs_seen) if probs_seen else 0:.4f}).")
    records = []
    out_path = OUT_MODELS / "e2e_trace.json"
    summary = {}

    for case_idx, (pos_int, row_clean, p_gate, ml_out) in enumerate(triggered, start=1):
        t0 = time.perf_counter()
        log(f"Case {case_idx}/{len(triggered)} (test_pos={pos_int}, risk_score={p_gate:.4f})")
        try:
            query, chunks = await call_with_timeout(
                "retrieve", retriever.retrieve, row_clean, risk_score=p_gate, top_k=5, timeout_s=30.0
            )
            ml_payload = ml_out if isinstance(ml_out, dict) else {"risk_score": p_gate, "tau": tau}

            reason_out = await call_with_timeout(
                "reasoner.generate", reasoner.generate, row_clean, ml_payload, chunks, timeout_s=60.0
            )
            draft_text = reason_out.get("recommendation", "") if isinstance(reason_out, dict) else str(reason_out)

            audit = await call_with_timeout(
                "verifier.verify", verifier.verify, row_clean, draft_text, chunks, timeout_s=60.0
            )
            verdict = str(audit.get("verdict", "ABSTAIN")).upper()
            score = audit.get("grounded_score", audit.get("score"))
            issues = audit.get("issues", [])

            retries = 0
            while verdict == "REVISE" and retries < max_retries:
                retries += 1
                revise_vitals = {**row_clean, "verifier_feedback": issues}
                reason_out = await call_with_timeout(
                    f"reasoner.generate (retry {retries})",
                    reasoner.generate,
                    revise_vitals,
                    ml_payload,
                    chunks,
                    timeout_s=60.0,
                )
                draft_text = reason_out.get("recommendation", "") if isinstance(reason_out, dict) else str(reason_out)
                audit = await call_with_timeout(
                    f"verifier.verify (retry {retries})",
                    verifier.verify,
                    row_clean,
                    draft_text,
                    chunks,
                    timeout_s=60.0,
                )
                verdict = str(audit.get("verdict", "ABSTAIN")).upper()
                score = audit.get("grounded_score", audit.get("score"))

            final_status = "PASS" if verdict == "PASS" else "UNVERIFIED_ABSTAIN"
            elapsed_s = round(time.perf_counter() - t0, 3)
            log(f"Case {case_idx}/{len(triggered)} -> {final_status} (retries={retries}, total={elapsed_s}s)")

            records.append({
                "test_pos": int(pos_int),
                "subject_id": int(row_clean.get("subject_id", -1)),
                "p_gate": round(float(p_gate), 4),
                "n_chunks": len(chunks) if chunks else 0,
                "retries": retries,
                "raw_verdict": verdict,
                "final_status": final_status,
                "grounded_score": score,
                "latency_s": elapsed_s,
                "draft_chars": len(draft_text),
                "query_preview": query[:120],
            })
        except Exception as exc:
            elapsed_s = round(time.perf_counter() - t0, 3)
            log(f"Case {case_idx}/{len(triggered)} ERROR ({elapsed_s}s): {type(exc).__name__}: {exc}")
            records.append({
                "test_pos": int(pos_int),
                "subject_id": int(row_clean.get("subject_id", -1)),
                "p_gate": round(float(p_gate), 4),
                "final_status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
                "latency_s": elapsed_s,
            })

        latencies = [r["latency_s"] for r in records if "latency_s" in r]
        summary = {
            "n_triggered_sampled": len(records),
            "rows_scanned_for_triggers": scan_limit,
            "tau": tau,
            "max_retries": max_retries,
            "pass_count": sum(1 for r in records if r.get("final_status") == "PASS"),
            "unverified_abstain_count": sum(1 for r in records if r.get("final_status") == "UNVERIFIED_ABSTAIN"),
            "error_count": sum(1 for r in records if r.get("final_status") == "ERROR"),
            "total_retries_used": sum(r.get("retries", 0) for r in records),
            "mean_latency_s": round(float(np.mean(latencies)), 3) if latencies else None,
            "median_latency_s": round(float(np.median(latencies)), 3) if latencies else None,
            "records": records,
        }
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(run_trace(n_cases=10, tau=0.295, max_retries=1, max_scan=100))