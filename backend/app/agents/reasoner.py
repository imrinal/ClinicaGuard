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

    def generate(self, vitals: dict, ml_result: dict, chunks: list[dict]) -> dict:
        context_blocks = []
        for idx, ch in enumerate(chunks, start=1):
            meta = ch.get("metadata", {})
            page_range = meta.get("page_range") or meta.get("page") or "unknown"
            section = meta.get("section") or "General"
            rec_ids = meta.get("rec_ids") or ""
            rec_tag = f" | rec={rec_ids}" if rec_ids else ""
            score = ch.get("rrf_score", ch.get("similarity", 0.0)) or 0.0
            chunk_id = ch.get("chunk_id", f"src_{idx}")
            context_blocks.append(
                f"[Source {idx} | id={chunk_id} | p.{page_range} | {section}{rec_tag} | rrf={score:.4f}]\n{ch.get('content', '')}"
            )
        context_text = "\n\n".join(context_blocks) if context_blocks else "No guideline chunks retrieved."

        system_prompt = (
            "You are ClinicaGuard's clinical decision support reasoner. "
            "Synthesize concise, actionable sepsis triage guidance strictly grounded in the provided "
            "Surviving Sepsis Campaign (2021) excerpts. Never invent citations, recommendation IDs, or dosages "
            "not present in the sources. Include a short clinician sign-off note."
        )
        user_prompt = (
            f"ML Risk Output: {json.dumps(ml_result)}\n"
            f"Patient Vitals: {json.dumps(vitals)}\n\n"
            f"Retrieved Guideline Context:\n{context_text}\n\n"
            "Return a concise structured summary with: (1) Immediate Priorities, "
            "(2) Guideline Citations (include chunk ID, page range, and rec ID if shown), "
            "(3) Key Uncertainties / Labs Needed."
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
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
