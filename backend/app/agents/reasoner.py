import json
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

ENV_PATH = Path(r"C:\Users\asus\Desktop\ClinicaGuard\backend\.env")
load_dotenv(ENV_PATH)

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")


class ReasonerAgent:
    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GROQ_API_KEY in backend/.env")
        self.client = Groq(api_key=api_key)
        self.model = model

    @staticmethod
    def _build_vitals_constraints(vitals: dict) -> str:
        notes = []

        map_val = vitals.get("map")
        if map_val is not None:
            if float(map_val) < 65.0:
                notes.append(
                    f"- MAP is {map_val} mmHg (< 65 mmHg — hypotensive): If MAP remains < 65 mmHg after "
                    "initial fluid resuscitation, initiate vasopressors promptly and titrate to MAP >= 65 mmHg (rec 9)."
                )
            else:
                notes.append(
                    f"- MAP is {map_val} mmHg (>= 65 mmHg — currently at target): Explicitly state that "
                    "vasopressors are NOT currently indicated right now; initiate vasopressors only if MAP "
                    "falls below 65 mmHg despite adequate fluid resuscitation (rec 9)."
                )

        lactate_val = vitals.get("lactate")
        if lactate_val is not None:
            notes.append(
                f"- Baseline serum lactate is ALREADY OBTAINED ({lactate_val} mmol/L). "
                "Do NOT advise 'obtain baseline serum lactate'. Instead, recommend repeating serial lactate "
                "to trend it downward toward normal (rec 7)."
            )
        else:
            notes.append(
                "- Baseline serum lactate is MISSING. Recommend obtaining a baseline serum lactate immediately."
            )

        return "\n".join(notes) if notes else "- Interpret all recommendations strictly against the provided vitals."

    def generate(self, vitals: dict, ml_result: dict, chunks: list[dict]) -> dict:
        context_blocks = []
        chunk_ids = []

        for idx, ch in enumerate(chunks, start=1):
            meta = ch.get("metadata", {}) or {}
            page_range = meta.get("page_range") or meta.get("page") or "unknown"
            section = meta.get("section") or "General"
            rec_ids = meta.get("rec_ids") or ""
            rec_tag = f" | rec={rec_ids}" if rec_ids else ""
            score = ch.get("rrf_score", ch.get("similarity", 0.0)) or 0.0
            chunk_id = ch.get("chunk_id", f"src_{idx}")
            chunk_ids.append(chunk_id)
            context_blocks.append(
                f"[Source {idx} | id={chunk_id} | p.{page_range} | {section}{rec_tag} | rrf={score:.4f}]\n"
                f"{ch.get('content', '')}"
            )

        context_text = (
            "\n\n".join(context_blocks) if context_blocks else "No guideline chunks retrieved."
        )

        # Pull optional revision context injected by main.py on retry
        valid_ids = ml_result.get("valid_chunk_ids") or chunk_ids
        verifier_feedback = ml_result.get("verifier_feedback") or []
        ml_display = {
            k: v
            for k, v in ml_result.items()
            if k not in {"verifier_feedback", "valid_chunk_ids"}
        }

        vitals_constraints = self._build_vitals_constraints(vitals)

        revision_block = ""
        if verifier_feedback:
            flags_text = "\n".join(f"- {flag}" for flag in verifier_feedback)
            revision_block = (
                "\n\nREVISION REQUIRED — FIX ALL OF THESE EXACT VERIFIER FLAGS:\n"
                f"{flags_text}\n"
                f"Valid Chunk IDs ONLY: [{', '.join(valid_ids)}].\n"
                "Do NOT group rec 6 (dynamic measures) with rec 5 (30 mL/kg crystalloid bolus). "
                "Explicitly adapt vasopressor and lactate wording to the Patient-Specific Constraints above. "
                "Copy Chunk ID verbatim from the [Source X | id=...] header."
            )

        system_prompt = (
            "You are ClinicaGuard's clinical decision support reasoner. "
            "Synthesize concise, actionable sepsis triage guidance strictly grounded in the provided "
            "Surviving Sepsis Campaign (2021) excerpts AND tailored to the patient's exact vitals. "
            "Never give boilerplate septic-shock directives that contradict the patient's current vitals "
            "(e.g., never say 'obtain baseline lactate' when lactate is already provided, and never say "
            "'initiate vasopressors promptly' when MAP >= 65 mmHg). "
            "Copy Chunk ID verbatim from the [Source X | id=...] header. "
            "Never construct a chunk ID from a page number. "
            "Keep recommendation IDs strictly separated: rec 5 = 30 mL/kg IV crystalloid within 3 hr; "
            "rec 6 = dynamic measures for fluid responsiveness; rec 7 = lactate-guided resuscitation; "
            "rec 8 = CRT as an adjunct; rec 9 = MAP >= 65 mmHg on vasopressors; rec 10 = ICU within 6 hr; "
            "rec 12 = antimicrobials within 1 hr. "
            "Never invent citations, recommendation IDs, or dosages not present in the sources. "
            "If standard-of-care context (e.g., blood cultures before antibiotics if no delay) is not explicitly "
            "written in the excerpts, label it as general clinical context rather than citing a chunk ID. "
            "Never sign off with a fictional doctor name, 'Dr.', or 'MD' persona. "
            "End strictly with this exact neutral footer: "
            "'Generated by ClinicaGuard CDS · Pending Clinician Sign-Off'."
        )

        user_prompt = (
            f"ML Risk Output: {json.dumps(ml_display)}\n"
            f"Patient Vitals: {json.dumps(vitals)}\n"
            f"Patient-Specific Constraints (MUST OBEY):\n{vitals_constraints}\n\n"
            f"Valid Chunk IDs: [{', '.join(valid_ids)}]\n\n"
            f"Retrieved Guideline Context:\n{context_text}\n\n"
            "Return a concise structured summary using clean Markdown tables with: "
            "(1) Immediate Priorities (place blood cultures before antibiotics if no delay), "
            "(2) Guideline Citations (include verbatim chunk ID, page range, and exact single rec ID if shown), "
            "(3) Key Uncertainties / Labs Needed."
            f"{revision_block}"
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = completion.choices[0].message.content or ""
        return {
            "model": self.model,
            "recommendation": content.strip(),
            "sources_used": [
                {
                    "chunk_id": ch.get("chunk_id"),
                    **ch.get("metadata", {}),
                    "rrf_score": ch.get("rrf_score"),
                }
                for ch in chunks
            ],
        }