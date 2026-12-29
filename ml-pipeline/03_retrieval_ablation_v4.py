import os
import math
import json
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from supabase import create_client
from sentence_transformers import SentenceTransformer

load_dotenv(r"C:\Users\asus\Desktop\ClinicaGuard\backend\.env")

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SECRET_KEY") or os.getenv("SUPABASE_PUBLISHABLE_KEY")
if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("Missing SUPABASE_URL or SUPABASE_SECRET_KEY in backend/.env")

sb = create_client(SUPABASE_URL, SUPABASE_KEY)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

TABLE_NAME = "sepsis_guidelines_chunks"
K_TOP = 5
RRF_K = 60

# 30 curated SSC 2021 clinical queries with expected hallmark terms (proxy gold relevance)
BENCHMARK = [
    ("initial fluid resuscitation volume septic shock", ["30 ml/kg", "crystalloid"]),
    ("balanced crystalloids versus normal saline", ["balanced", "saline"]),
    ("hydroxyethyl starches fluid resuscitation", ["hydroxyethyl", "starch"]),
    ("albumin fluid resuscitation large volume crystalloid", ["albumin", "crystalloid"]),
    ("gelatins resuscitation sepsis", ["gelatin"]),
    ("initial target mean arterial pressure vasopressors", ["65 mm hg", "map"]),
    ("first-line vasopressor septic shock", ["norepinephrine"]),
    ("second-line vasopressor inadequate MAP", ["vasopressin"]),
    ("epinephrine third-line vasopressor", ["epinephrine"]),
    ("dopamine septic shock recommendation", ["dopamine"]),
    ("peripheral vasopressor initiation central line delay", ["peripheral", "vasopressor"]),
    ("antimicrobial timing definite probable septic shock", ["1 h", "1 hour", "within 1"]),
    ("antimicrobial timing possible sepsis without shock", ["3 h", "3 hour", "rapid assessment"]),
    ("blood cultures before antibiotics", ["blood culture"]),
    ("empiric MRSA coverage risk factors", ["mrsa"]),
    ("empiric antifungal therapy risk factors", ["antifungal"]),
    ("procalcitonin initiate antimicrobials", ["procalcitonin"]),
    ("de-escalation antimicrobials daily assessment", ["de-escalat"]),
    ("source control rapid identification intervention", ["source control"]),
    ("lactate measurement decrease resuscitation", ["lactate"]),
    ("capillary refill time perfusion adjunct", ["capillary refill"]),
    ("intravenous corticosteroids ongoing vasopressor", ["hydrocortisone", "corticosteroid"]),
    ("qSOFA single screening tool recommendation", ["qsofa"]),
    ("low tidal volume ARDS mechanical ventilation", ["6 ml/kg", "tidal volume"]),
    ("prone ventilation moderate severe ARDS", ["prone"]),
    ("high-flow nasal oxygen hypoxemic respiratory failure", ["high-flow", "hfnc"]),
    ("restrictive blood transfusion hemoglobin threshold", ["7.0 g/dl", "transfusion"]),
    ("stress ulcer prophylaxis gastrointestinal bleeding", ["stress ulcer"]),
    ("venous thromboembolism prophylaxis LMWH", ["low-molecular-weight", "lmwh", "vte"]),
    ("post-discharge follow-up sepsis survivors", ["follow-up", "discharge"]),
]

def load_all_chunks():
    res = sb.table(TABLE_NAME).select("chunk_id, content, content_type, page_range").execute()
    return res.data or []

print("Loading chunks from Supabase...")
chunks = load_all_chunks()
print(
    f"Loaded {len(chunks)} chunks "
    f"(clinical={sum(1 for c in chunks if c.get('content_type') != 'reference')}, "
    f"reference={sum(1 for c in chunks if c.get('content_type') == 'reference')})"
)

texts = [c["content"] for c in chunks]
embs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)

def fts_scores(query: str, docs: list[str]) -> np.ndarray:
    q_terms = [w for w in query.lower().split() if len(w) > 2]
    scores = np.zeros(len(docs))
    for i, d in enumerate(docs):
        dl = d.lower()
        scores[i] = sum(dl.count(t) for t in q_terms)
    return scores

def is_relevant(chunk: dict, expected_terms: list[str]) -> bool:
    if chunk.get("content_type") == "reference":
        return False
    txt = chunk["content"].lower()
    return any(term in txt for term in expected_terms)

def evaluate(mode: str, exclude_ref: bool):
    hits, mrrs, ndcgs, leaks = [], [], [], 0
    for q, exp_terms in BENCHMARK:
        q_emb = embedder.encode([q], normalize_embeddings=True)[0]
        v_score = embs @ q_emb
        f_score = fts_scores(q, texts)

        valid_idx = [
            i for i, c in enumerate(chunks)
            if (not exclude_ref or c.get("content_type") != "reference")
        ]
        v_rank = {idx: r + 1 for r, idx in enumerate(sorted(valid_idx, key=lambda i: -v_score[i]))}
        f_rank = {idx: r + 1 for r, idx in enumerate(sorted(valid_idx, key=lambda i: -f_score[i]))}

        if mode == "dense":
            ranked = sorted(valid_idx, key=lambda i: v_rank[i])[:K_TOP]
        elif mode == "fts":
            ranked = sorted(valid_idx, key=lambda i: f_rank[i])[:K_TOP]
        else:  # hybrid RRF
            ranked = sorted(
                valid_idx,
                key=lambda i: -(1.0 / (RRF_K + v_rank[i]) + 1.0 / (RRF_K + f_rank[i]))
            )[:K_TOP]

        rels = [1 if is_relevant(chunks[i], exp_terms) else 0 for i in ranked]
        leaks += sum(1 for i in ranked if chunks[i].get("content_type") == "reference")
        hits.append(1 if any(rels) else 0)

        rr = next((1.0 / (r + 1) for r, v in enumerate(rels) if v == 1), 0.0)
        mrrs.append(rr)

        dcg = sum(v / math.log2(r + 2) for r, v in enumerate(rels))
        idcg = sum(1.0 / math.log2(r + 2) for r in range(min(sum(rels), K_TOP))) if sum(rels) else 1.0
        ndcgs.append(dcg / idcg)

    return {
        "mode": mode,
        "exclude_ref": exclude_ref,
        "Hit@5": round(sum(hits) / len(hits), 3),
        "MRR@5": round(sum(mrrs) / len(mrrs), 3),
        "nDCG@5": round(sum(ndcgs) / len(ndcgs), 3),
        "ref_leaks": leaks,
    }

print("\n=== 30-QUERY SSC 2021 RETRIEVAL ABLATION ===")
results = []
for mode in ["dense", "fts", "hybrid_rrf"]:
    for excl in [False, True]:
        r = evaluate(mode, excl)
        results.append(r)
        print(
            f"{mode:10s} | excl_ref={str(excl):5s} | "
            f"Hit@5={r['Hit@5']:.3f} | MRR@5={r['MRR@5']:.3f} | "
            f"nDCG@5={r['nDCG@5']:.3f} | ref_leaks={r['ref_leaks']}"
        )

out_path = Path(r"C:\Users\asus\Desktop\ClinicaGuard\ml-pipeline\models_v4\v4_retrieval_ablation.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(results, indent=2))
print(f"\nSaved to {out_path}")