import json
import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

ENV_PATH = Path(r"C:\Users\asus\Desktop\ClinicaGuard\backend\.env")
load_dotenv(ENV_PATH)

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")


class VerifierAgent:
    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("Missing GROQ_API_KEY in backend/.env")
        self.client = Groq(api_key=api_key)
        self.model = model

    def verify(self, vitals: dict, recommendation: str, chunks: list[dict]) -> dict:
        context_blocks = []
        for idx, ch in enumerate(chunks, start=1):
            meta = ch.get("metadata", {})
            page_range = meta.get("page_range") or meta.get("page") or "unknown"
            section = meta.get("section") or "General"
            rec_ids = meta.get("rec_ids") or ""
            rec_tag = f" | rec={rec_ids}" if rec_ids else ""
            chunk_id = ch.get("chunk_id", f"src_{idx}")
            context_blocks.append(
                f"[Source {idx} | id={chunk_id} | p.{page_range} | {section}{rec_tag}]\n{ch.get('content', '')}"
            )
        context_text = "\n\n".join(context_blocks) if context_blocks else "No guideline chunks provided."

        system_prompt = (
            "You are ClinicaGuard's clinical safety verifier. "
            "Audit the proposed recommendation strictly against the provided guideline excerpts and patient vitals. "
            "Flag any unsupported claims, fabricated page/rec citations, or contraindicated advice. "
            "Return ONLY valid JSON with keys: "
            "\"verdict\" (\"PASS\", \"REVISE\", or \"ABSTAIN\"), "
            "\"grounded_score\" (float 0.0 to 1.0), "
            "\"issues\" (list of short strings), "
            "\"summary\" (one concise sentence)."
        )
        user_prompt = (
            f"Patient Vitals: {json.dumps(vitals)}\n\n"
            f"Guideline Excerpts:\n{context_text}\n\n"
            f"Proposed Recommendation:\n{recommendation}"
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = completion.choices[0].message.content or "{}"
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {
                "verdict": "REVISE",
                "grounded_score": 0.0,
                "issues": ["Verifier returned non-JSON output."],
                "summary": raw[:200],
            }
        return parsed
