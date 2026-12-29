import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from supabase import create_client

ROOT = Path(r"C:\Users\asus\Desktop\ClinicaGuard")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class GuidelineVectorStore:
    def __init__(
        self,
        client: Any | None = None,
        embedder: Any | None = None,
        default_top_k: int = 6,
    ) -> None:
        load_dotenv(ROOT / "backend" / ".env")
        self.default_top_k = default_top_k

        if client is None:
            url = os.environ.get("SUPABASE_URL")
            key = (
                os.environ.get("SUPABASE_SECRET_KEY")
                or os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
                or os.environ.get("SUPABASE_PUBLISHABLE_KEY")
            )
            if not url or not key:
                raise RuntimeError(
                    "Missing SUPABASE_URL or SUPABASE_SECRET_KEY in backend/.env"
                )
            client = create_client(url, key)

        self.client = client
        self.embedder = embedder or SentenceTransformer(MODEL_NAME)

    def search(
        self,
        query: str,
        top_k: int | None = None,
        exclude_references: bool = True,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:
        match_count = top_k or self.default_top_k
        query_embedding = self.embedder.encode(
            query, normalize_embeddings=True
        ).tolist()

        resp = self.client.rpc(
            "hybrid_search_sepsis_guidelines",
            {
                "query_text": query,
                "query_embedding": query_embedding,
                "match_count": match_count,
                "exclude_references": exclude_references,
                "rrf_k": rrf_k,
            },
        ).execute()

        rows = resp.data or []
        results: list[dict[str, Any]] = []
        for row in rows:
            results.append({
                "chunk_id": row.get("chunk_id"),
                "content": row.get("content", ""),
                "rrf_score": row.get("rrf_score"),
                "metadata": {
                    "source": "ssc_2021_guidelines.pdf",
                    "page_range": row.get("page_range", ""),
                    "section": row.get("section", ""),
                    "content_type": row.get("content_type", ""),
                    "rec_ids": row.get("rec_ids", ""),
                },
            })
        return results


VectorStoreService = GuidelineVectorStore
