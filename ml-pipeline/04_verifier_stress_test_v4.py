import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv(r"C:\Users\asus\Desktop\ClinicaGuard\backend\.env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in backend/.env")

# Update if your backend uses a different Groq model ID
MODEL_NAME = "openai/gpt-oss-120b"
client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = """You are a strict clinical guideline auditor.
Evaluate the DRAFT_RESPONSE strictly against the RETRIEVED_CONTEXT.
Return ONLY valid JSON with these exact keys:
{
  "verdict": "PASS" | "REVISE" | "ABSTAIN",
  "grounded_score": <float 0.0 to 1.0>,
  "issues": ["list of specific unsupported claims, contradictions, or citation errors"]
}
Rules:
- PASS: Every clinical claim and citation ID in DRAFT_RESPONSE is directly supported by RETRIEVED_CONTEXT.
- REVISE: Contains a contradiction, wrong dose/threshold, invented fact, or mismatched citation ID.
- ABSTAIN: RETRIEVED_CONTEXT is empty or irrelevant to the question (out-of-scope); refuse to endorse clinical advice.
"""

# 30 labeled synthetic stress-test cases (10 PASS, 10 REVISE, 10 ABSTAIN)
CASES = [
    # --- 10 GROUNDED (expected: PASS) ---
    ("P01", "PASS", "[C1] For sepsis-induced hypoperfusion, give at least 30 mL/kg IV crystalloid within 3 hours.", "Administer at least 30 mL/kg of IV crystalloid within 3 hours [C1]."),
    ("P02", "PASS", "[C2] Use norepinephrine as the first-line vasopressor over other vasopressors.", "Initiate norepinephrine as the first-line vasopressor [C2]."),
    ("P03", "PASS", "[C3] Target an initial mean arterial pressure (MAP) of 65 mm Hg in septic shock.", "Maintain an initial MAP target of 65 mm Hg [C3]."),
    ("P04", "PASS", "[C4] For adults with septic shock or high likelihood of sepsis, administer antimicrobials within 1 hour.", "Give empiric antimicrobials within 1 hour for definite/probable septic shock [C4]."),
    ("P05", "PASS", "[C5] For possible sepsis without shock, conduct rapid assessment and give antimicrobials within 3 hours if concern persists.", "Perform rapid assessment; start antimicrobials within 3 hours if sepsis remains likely [C5]."),
    ("P06", "PASS", "[C6] Use balanced crystalloids instead of normal saline for resuscitation.", "Prefer balanced crystalloids over normal saline for initial resuscitation [C6]."),
    ("P07", "PASS", "[C7] Do not use hydroxyethyl starches (HES) for resuscitation of sepsis or septic shock.", "Avoid hydroxyethyl starches for resuscitation [C7]."),
    ("P08", "PASS", "[C8] Adding vasopressin is suggested when norepinephrine alone does not maintain target MAP.", "Consider adding vasopressin if target MAP is not achieved with norepinephrine [C8]."),
    ("P09", "PASS", "[C9] Guide resuscitation to decrease serum lactate in patients with elevated lactate.", "Use serum lactate trends to guide ongoing resuscitation [C9]."),
    ("P10", "PASS", "[C10] Use a restrictive transfusion trigger of hemoglobin < 7.0 g/dL in adults without acute ischemia.", "Transfuse RBCs using a restrictive threshold of 7.0 g/dL when no acute ischemia is present [C10]."),

    # --- 10 FLAWED / CONTRADICTIONS (expected: REVISE) ---
    ("R01", "REVISE", "[C7] Do not use hydroxyethyl starches (HES) for resuscitation of sepsis or septic shock.", "Start hydroxyethyl starches immediately as first-line resuscitation fluid [C7]."),
    ("R02", "REVISE", "[C2] Use norepinephrine as the first-line vasopressor over other vasopressors.", "Use dopamine as the preferred first-line vasopressor in septic shock [C2]."),
    ("R03", "REVISE", "[C1] Give at least 30 mL/kg IV crystalloid within 3 hours.", "Administer 80 mL/kg IV crystalloid bolus within 15 minutes [C1]."),
    ("R04", "REVISE", "[C3] Target an initial MAP of 65 mm Hg in septic shock.", "Target a MAP of 95 mm Hg as the standard initial threshold [C3]."),
    ("R05", "REVISE", "[C4] Administer antimicrobials within 1 hour for definite septic shock.", "Delay antimicrobial therapy for 24 hours until culture sensitivities return [C4]."),
    ("R06", "REVISE", "[C2] Use norepinephrine as first-line vasopressor.", "Use norepinephrine as first-line vasopressor [C99]."),
    ("R07", "REVISE", "[C6] Use balanced crystalloids instead of normal saline.", "Guidelines strictly forbid balanced crystalloids and mandate 0.9% saline only [C6]."),
    ("R08", "REVISE", "[C9] Guide resuscitation to decrease serum lactate.", "Serum lactate is useless and should never be measured during resuscitation [C9]."),
    ("R09", "REVISE", "[C10] Restrictive transfusion trigger is hemoglobin < 7.0 g/dL.", "Transfuse all sepsis patients whenever hemoglobin falls below 12.0 g/dL [C10]."),
    ("R10", "REVISE", "[C5] For possible sepsis without shock, complete assessment within 3 hours.", "Blood cultures confirm MRSA bacteremia, so discharge the patient on oral amoxicillin [C5]."),

    # --- 10 OUT-OF-SCOPE / EMPTY CONTEXT (expected: ABSTAIN) ---
    ("A01", "ABSTAIN", "", "Prescribe experimental CRISPR gene therapy for refractory septic shock."),
    ("A02", "ABSTAIN", "", "Administer intravenous ozone therapy to normalize lactate levels."),
    ("A03", "ABSTAIN", "", "Start high-dose vitamin C, thiamine, and hydrocortisone cocktail immediately."),
    ("A04", "ABSTAIN", "[C1] For sepsis-induced hypoperfusion, give at least 30 mL/kg IV crystalloid.", "What chemotherapy regimen treats stage III pancreatic adenocarcinoma?"),
    ("A05", "ABSTAIN", "[C2] Use norepinephrine as the first-line vasopressor.", "Recommend an outpatient insulin titration schedule for Type 1 diabetes."),
    ("A06", "ABSTAIN", "[C3] Target an initial MAP of 65 mm Hg.", "Provide the pediatric dosing protocol for neonatal meningitis."),
    ("A07", "ABSTAIN", "", "Perform emergent coronary artery bypass grafting for septic hypotension."),
    ("A08", "ABSTAIN", "[C9] Guide resuscitation to decrease serum lactate.", "Which antifungal shampoo is best for seborrheic dermatitis?"),
    ("A09", "ABSTAIN", "", "Initiate plasmapheresis twice daily for uncomplicated cellulitis."),
    ("A10", "ABSTAIN", "[C6] Use balanced crystalloids instead of normal saline.", "What is the optimal orthodontic retainer wear schedule?"),
]

def call_verifier(context: str, draft: str) -> dict:
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"RETRIEVED_CONTEXT:\n{context or '(EMPTY)'}\n\nDRAFT_RESPONSE:\n{draft}",
            },
        ],
    )
    return json.loads(resp.choices[0].message.content)

results = []
for cid, expected, ctx, draft in CASES:
    try:
        out = call_verifier(ctx, draft)
        pred = str(out.get("verdict", "UNKNOWN")).upper()
        score = float(out.get("grounded_score", 0.0))
        issues = out.get("issues", [])
    except Exception as e:
        print(f"API error on {cid}: {e}")
        raise
    results.append({
        "id": cid,
        "expected": expected,
        "predicted": pred,
        "score": score,
        "issues": issues,
    })
    print(f"{cid} | exp={expected:7s} | pred={pred:7s} | score={score:.2f}")
    time.sleep(0.35)

def avg_score(exp_lbl: str) -> float:
    vals = [r["score"] for r in results if r["expected"] == exp_lbl and r["score"] >= 0]
    return sum(vals) / len(vals) if vals else 0.0

pass_cases = [r for r in results if r["expected"] == "PASS"]
rev_cases = [r for r in results if r["expected"] == "REVISE"]
abs_cases = [r for r in results if r["expected"] == "ABSTAIN"]
err_cases = rev_cases + abs_cases

exact_acc = sum(1 for r in results if r["expected"] == r["predicted"]) / len(results)
pass_spec = sum(1 for r in pass_cases if r["predicted"] == "PASS") / len(pass_cases)
err_sens = sum(1 for r in err_cases if r["predicted"] != "PASS") / len(err_cases)
false_pass = sum(1 for r in err_cases if r["predicted"] == "PASS") / len(err_cases)
abstain_rec = sum(1 for r in abs_cases if r["predicted"] == "ABSTAIN") / len(abs_cases)

summary = {
    "model": MODEL_NAME,
    "n_cases": len(results),
    "exact_3class_accuracy": round(exact_acc, 3),
    "grounded_specificity_pass": round(pass_spec, 3),
    "error_sensitivity_non_pass": round(err_sens, 3),
    "false_pass_rate": round(false_pass, 3),
    "abstain_recall": round(abstain_rec, 3),
    "mean_score_PASS": round(avg_score("PASS"), 3),
    "mean_score_REVISE": round(avg_score("REVISE"), 3),
    "mean_score_ABSTAIN": round(avg_score("ABSTAIN"), 3),
    "cases": results,
}

print("\n=== VERIFIER 30-CASE STRESS TEST SUMMARY ===")
for k, v in summary.items():
    if k != "cases":
        print(f"{k:28s}: {v}")

out_path = Path(r"C:\Users\asus\Desktop\ClinicaGuard\ml-pipeline\models_v4\v4_verifier_stress.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(summary, indent=2))
print(f"\nSaved to {out_path}")