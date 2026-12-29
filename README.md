# ClinicaGuard

**Risk-gated explainable AI and multi-agent RAG prototype for ICU sepsis clinical decision support.**

ClinicaGuard separates hourly risk screening from guideline-grounded reasoning. A Platt-calibrated Random Forest gate filters redundant LLM calls, a reference-filtered retriever queries Surviving Sepsis Campaign (SSC) 2021 chunks from Supabase, a Reasoner–Verifier loop (`openai/gpt-oss-120b` via Groq) audits structured recommendations with one bounded retry, and a React/Tailwind UI captures mandatory human-in-the-loop (HITL) sign-off.

> **Research & Advisory Notice:** Evaluated retrospectively on the public MIMIC-IV Clinical Database Demo (100 patients, 12,091 hourly rows, admission-level ICD proxies). All outputs are advisory and require clinician sign-off.

---

## Architecture

```text
[MIMIC-IV Demo / Live Vitals]
          │
          ▼
[Layer 1: Platt-Calibrated RF Gate] ──(P_gate < τ)──▶ Routine Monitoring (no LLM call)
          │ (P_gate ≥ τ)
          ▼
[Layer 2: Anchored Retriever] ──▶ Supabase (138 clinical SSC 2021 chunks; 83 ref chunks excluded)
          │
          ▼
[Layer 3: Reasoner + Verifier] ──▶ Groq openai/gpt-oss-120b (max 1 REVISE retry → PASS | UNVERIFIED_ABSTAIN)
          │
          ▼
[Layer 4: Clinician HITL UI] ──▶ APPROVED | MODIFIED | REJECTED (FastAPI UTC audit log)
