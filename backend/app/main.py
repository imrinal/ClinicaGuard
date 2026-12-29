from datetime import datetime, timezone
import logging
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.agents.reasoner import ReasonerAgent
from app.agents.retriever import RetrieverAgent
from app.agents.verifier import VerifierAgent
from app.schemas.models import ClinicalDecisionResponse, GuidelineChunk, PatientVitalsInput
from app.services.ml_service import SepsisMLService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("clinicaguard.api")

app = FastAPI(title="ClinicaGuard API", version="0.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

ml_service = SepsisMLService()
retriever_agent = RetrieverAgent()
reasoner_agent = ReasonerAgent()
verifier_agent = VerifierAgent()

AUDIT_LOG: list[dict] = []


class SignOffRequest(BaseModel):
    stay_id: int | None = None
    clinician_id: str
    decision: Literal["APPROVED", "MODIFIED", "REJECTED"]
    notes: str = ""


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "rag_threshold": ml_service.threshold,
        "feature_count": len(ml_service.feature_cols),
    }


@app.get("/audit-log")
def get_audit_log() -> dict:
    return {"total_signoffs": len(AUDIT_LOG), "entries": AUDIT_LOG}


@app.post("/predict-and-advise", response_model=ClinicalDecisionResponse)
def predict_and_advise(payload: PatientVitalsInput) -> ClinicalDecisionResponse:
    t0 = time.perf_counter()
    stage = "ml_predict"
    try:
        vitals_dict = payload.model_dump(exclude={"stay_id"})
        ml_result = ml_service.predict(vitals_dict)
        logger.info(
            "stay=%s stage=ml_predict risk=%.4f trigger_rag=%s (%.2fs)",
            payload.stay_id,
            ml_result["risk_score"],
            ml_result["trigger_rag"],
            time.perf_counter() - t0,
        )

        if not ml_result["trigger_rag"]:
            return ClinicalDecisionResponse(
                risk_score=ml_result["risk_score"],
                threshold=ml_result["threshold"],
                trigger_rag=False,
                base_probs=ml_result["base_probs"],
                citations=[],
                recommendation="Risk below triage threshold; continue routine hourly ICU monitoring.",
                verification={
                    "verdict": "SKIPPED",
                    "grounded_score": 1.0,
                    "issues": [],
                    "summary": "RAG not triggered.",
                },
            )

        stage = "retrieve"
        t_stage = time.perf_counter()
        _, raw_chunks = retriever_agent.retrieve(vitals_dict, ml_result["risk_score"], top_k=5)
        logger.info(
            "stay=%s stage=retrieve chunks=%d (%.2fs)",
            payload.stay_id,
            len(raw_chunks),
            time.perf_counter() - t_stage,
        )

        citations = []
        valid_chunk_ids = []
        for idx, ch in enumerate(raw_chunks, start=1):
            cid = ch.get("chunk_id")
            if cid:
                valid_chunk_ids.append(cid)
            meta = dict(ch.get("metadata", {}) or {})
            meta.setdefault("page", meta.get("page_range", ""))
            score = float(ch.get("rrf_score", ch.get("similarity", 0.0)) or 0.0)
            citations.append(
                GuidelineChunk(
                    id=idx,
                    chunk_id=cid,
                    content=ch.get("content", ""),
                    metadata=meta,
                    rrf_score=score,
                    similarity=score,
                )
            )

        stage = "reasoner"
        t_stage = time.perf_counter()
        reasoner_out = reasoner_agent.generate(vitals_dict, ml_result, raw_chunks)
        recommendation = reasoner_out["recommendation"]
        logger.info(
            "stay=%s stage=reasoner (%.2fs)",
            payload.stay_id,
            time.perf_counter() - t_stage,
        )

        stage = "verifier"
        t_stage = time.perf_counter()
        verification = verifier_agent.verify(vitals_dict, recommendation, raw_chunks)
        logger.info(
            "stay=%s stage=verifier verdict=%s (%.2fs)",
            payload.stay_id,
            verification.get("verdict"),
            time.perf_counter() - t_stage,
        )

        # Single closed-loop revision pass passing exact verifier flags + valid chunk IDs
        if verification.get("verdict") == "REVISE":
            stage = "revision"
            t_stage = time.perf_counter()
            revised_context = {
                **ml_result,
                "verifier_feedback": verification.get("issues", []),
                "valid_chunk_ids": valid_chunk_ids,
            }
            recommendation = reasoner_agent.generate(
                vitals_dict, revised_context, raw_chunks
            )["recommendation"]
            verification = verifier_agent.verify(vitals_dict, recommendation, raw_chunks)
            verification["revision_applied"] = True
            logger.info(
                "stay=%s stage=revision verdict=%s (%.2fs)",
                payload.stay_id,
                verification.get("verdict"),
                time.perf_counter() - t_stage,
            )

            # Enforce strict abstention if the retry still fails verification
            if verification.get("verdict") != "PASS":
                verification["verdict"] = "UNVERIFIED_ABSTAIN"

        logger.info(
            "stay=%s complete total=%.2fs",
            payload.stay_id,
            time.perf_counter() - t0,
        )
        return ClinicalDecisionResponse(
            risk_score=ml_result["risk_score"],
            threshold=ml_result["threshold"],
            trigger_rag=True,
            base_probs=ml_result["base_probs"],
            citations=citations,
            recommendation=recommendation,
            verification=verification,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("stay=%s failed at stage=%s", payload.stay_id, stage)
        raise HTTPException(
            status_code=500,
            detail={"stage": stage, "error": f"{type(exc).__name__}: {exc}"},
        ) from exc


@app.post("/sign-off")
def sign_off(req: SignOffRequest) -> dict:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stay_id": req.stay_id,
        "clinician_id": req.clinician_id,
        "decision": req.decision,
        "notes": req.notes,
    }
    AUDIT_LOG.append(entry)
    return {"status": "recorded", "entry": entry, "total_signoffs": len(AUDIT_LOG)}