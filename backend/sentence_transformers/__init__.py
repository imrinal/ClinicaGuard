from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Sequence

import httpx
import numpy as np
from dotenv import load_dotenv

from . import util

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


class SentenceTransformer:
    """Lightweight Hugging Face Router API drop-in for SentenceTransformer (zero PyTorch)."""

    def __init__(
        self,
        model_name_or_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        if "/" not in model_name_or_path:
            self.model_id = f"sentence-transformers/{model_name_or_path}"
        else:
            self.model_id = model_name_or_path

        self.device = "cpu"
        self.max_seq_length = 256
        self._dim = 384
        self.endpoint = (
            os.environ.get("HF_EMBEDDING_URL")
            or f"https://router.huggingface.co/hf-inference/models/{self.model_id}/pipeline/feature-extraction"
        )

    @staticmethod
    def _get_token() -> str:
        token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
            or ""
        ).strip()
        if not token:
            raise RuntimeError(
                "Missing HF_TOKEN environment variable for remote Hugging Face embeddings."
            )
        return token

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def _call_api(self, batch: list[str]) -> np.ndarray:
        headers = {
            "Authorization": f"Bearer {self._get_token()}",
            "Content-Type": "application/json",
        }
        payload = {
            "inputs": batch,
            "options": {"wait_for_model": True},
        }

        for attempt in range(4):
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(self.endpoint, headers=headers, json=payload)
            except httpx.TimeoutException:
                if attempt < 3:
                    time.sleep(min(2**attempt, 8))
                    continue
                raise

            if resp.status_code in (429, 502, 503, 504) and attempt < 3:
                time.sleep(min(2**attempt, 8))
                continue

            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"HF_TOKEN rejected ({resp.status_code}): {resp.text[:300]}"
                )

            resp.raise_for_status()
            data = resp.json()

            if isinstance(data, dict) and "error" in data:
                if attempt < 3:
                    time.sleep(min(2**attempt, 8))
                    continue
                raise RuntimeError(f"HF embedding API error: {data['error']}")

            arr = np.asarray(data, dtype=np.float32)

            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            elif arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim == 2 and len(batch) == 1 and arr.shape[0] != 1:
                arr = arr.mean(axis=0, keepdims=True)

            if arr.ndim != 2 or arr.shape[0] != len(batch):
                raise RuntimeError(
                    f"Unexpected embedding shape {arr.shape} for batch size {len(batch)}"
                )

            self._dim = int(arr.shape[1])
            return arr

        raise RuntimeError("HF embedding request failed after retries.")

    def encode(
        self,
        sentences: str | Sequence[str],
        batch_size: int = 32,
        normalize_embeddings: bool = False,
        convert_to_numpy: bool = True,
        **kwargs: Any,
    ) -> Any:
        is_single = isinstance(sentences, str)
        texts = [sentences] if is_single else list(sentences)

        if not texts:
            empty = np.empty((0, self._dim), dtype=np.float32)
            return empty if convert_to_numpy else []

        step = max(1, int(batch_size))
        parts = [self._call_api(texts[i : i + step]) for i in range(0, len(texts), step)]
        embeddings = np.vstack(parts).astype(np.float32, copy=False)

        if normalize_embeddings:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norms, 1e-12)

        result = embeddings[0] if is_single else embeddings
        return result.astype(np.float32, copy=False) if convert_to_numpy else result.tolist()


__all__ = ["SentenceTransformer", "util"]