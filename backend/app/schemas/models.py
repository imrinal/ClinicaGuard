from typing import Any
from pydantic import BaseModel, Field


class PatientVitalsInput(BaseModel):
    stay_id: int | None = None
    hr: float | None = Field(default=None, description="Heart rate (bpm)")
    sbp: float | None = Field(default=None, description="Systolic BP (mmHg)")
    map: float | None = Field(default=None, description="Mean arterial pressure (mmHg)")
    rr: float | None = Field(default=None, description="Respiratory rate (/min)")
    spo2: float | None = Field(default=None, description="SpO2 (%)")
    temp: float | None = Field(default=None, description="Temperature")
    lactate: float | None = None
    wbc: float | None = None
    creatinine: float | None = None
    platelets: float | None = None
    hr_diff_3h: float | None = 0.0
    map_diff_3h: float | None = 0.0
    lactate_diff_3h: float | None = 0.0


class GuidelineChunk(BaseModel):
    id: int | str
    chunk_id: str | None = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    rrf_score: float = 0.0
    similarity: float = 0.0


class ClinicalDecisionResponse(BaseModel):
    risk_score: float
    threshold: float
    trigger_rag: bool
    base_probs: dict[str, float]
    citations: list[GuidelineChunk] = Field(default_factory=list)
    recommendation: str | None = None
    verification: dict[str, Any] | None = None
