import hashlib
import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

ROOT = Path(r"C:\Users\asus\Desktop\ClinicaGuard")
load_dotenv(ROOT / "backend" / ".env")

TABLE_NAME = "sepsis_guidelines_chunks"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32

CSV_CANDIDATES = [
    ROOT / "ssc_2021_guidelines_rag_clean.csv",
    ROOT / "ssc_2021_guidelines_rag_clean.csv.csv",
    ROOT / "backend" / "knowledge" / "ssc_2021_guidelines_rag_clean.csv",
]


def resolve_csv_path() -> Path:
    for candidate in CSV_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Clean RAG CSV not found. Checked: "
        + ", ".join(str(p) for p in CSV_CANDIDATES)
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_str(val: object, default: str = "") -> str:
    if val is None or pd.isna(val):
        return default
    return str(val).strip()


def main() -> None:
    csv_path = resolve_csv_path()
    print(f"Using CSV: {csv_path}")

    url = os.environ.get("SUPABASE_URL")
    key = (
        os.environ.get("SUPABASE_SECRET_KEY")
        or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
    )
    if not url or not key:
        raise RuntimeError(
            "Missing SUPABASE_URL or SUPABASE_SECRET_KEY in backend/.env"
        )

    df = pd.read_csv(csv_path)
    required_cols = {
        "chunk_id",
        "source",
        "page_start",
        "page_end",
        "page_range",
        "section",
        "content_type",
        "rec_ids",
        "chars",
        "word_count",
        "content",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df["content"] = df["content"].apply(lambda v: clean_str(v, ""))
    df = df[df["content"] != ""].copy()
    df["content_sha256"] = df["content"].apply(sha256_text)

    supabase = create_client(url, key)
    embedder = SentenceTransformer(MODEL_NAME)

    existing_resp = (
        supabase.table(TABLE_NAME)
        .select("chunk_id, content_sha256, embedding_model")
        .execute()
    )
    existing_map = {
        row["chunk_id"]: (row.get("content_sha256"), row.get("embedding_model"))
        for row in (existing_resp.data or [])
    }

    records = df.to_dict("records")
    pending = [
        r
        for r in records
        if existing_map.get(clean_str(r["chunk_id"]))
        != (r["content_sha256"], MODEL_NAME)
    ]

    print(f"Total CSV rows: {len(records)} | Pending upsert: {len(pending)}")
    if not pending:
        print("All chunks are already up to date.")
        return

    for start in range(0, len(pending), BATCH_SIZE):
        batch = pending[start : start + BATCH_SIZE]
        texts = [r["content"] for r in batch]
        vectors = embedder.encode(
            texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        payload = []
        for row, vec in zip(batch, vectors):
            content_type = clean_str(row["content_type"], "narrative").lower()
            if content_type not in {
                "recommendation",
                "narrative",
                "reference",
                "table",
                "figure",
            }:
                content_type = "narrative"

            page_start = int(row["page_start"])
            page_end = int(row["page_end"])
            page_range = clean_str(
                row["page_range"],
                f"{page_start}" if page_start == page_end else f"{page_start}-{page_end}",
            )
            content = row["content"]

            payload.append({
                "chunk_id": clean_str(row["chunk_id"]),
                "source": clean_str(row["source"], "ssc_2021_guidelines.pdf"),
                "page_start": page_start,
                "page_end": page_end,
                "page_range": page_range,
                "section": clean_str(row["section"], "General"),
                "content_type": content_type,
                "rec_ids": clean_str(row["rec_ids"], ""),
                "chars": int(row["chars"]) if pd.notna(row["chars"]) else len(content),
                "word_count": (
                    int(row["word_count"])
                    if pd.notna(row["word_count"])
                    else len(content.split())
                ),
                "content": content,
                "content_sha256": row["content_sha256"],
                "embedding_model": MODEL_NAME,
                "embedding": vec,
            })

        supabase.table(TABLE_NAME).upsert(payload, on_conflict="chunk_id").execute()
        done = min(start + BATCH_SIZE, len(pending))
        print(f"Upserted {done}/{len(pending)}")

    print("Ingestion complete.")


if __name__ == "__main__":
    main()