from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

import httpx
import numpy as np
from dotenv import load_dotenv

from . import util

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class SentenceTransformer:
    """Hugging Face Router embeddings client with zero-500 fallback on 402/missing token."""

    def __init__(
        self,
        model_name_or_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_id = (
            model_name_or_path
            if "/" in model_name_or_path
            else f"sentence-transformers/{model_name_or_path}"
        )
        self.device = "cpu"
        self.max_seq_length = 256
        self._dim = 384
        self.endpoint = (
            os.environ.get("HF_EMBEDDING_URL")
            or f"https://router.huggingface.co/hf-inference/models/{self.model_id}/pipeline/feature-extraction"
        )

    @staticmethod
    def _get_token() -> str:
        return (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGINGFACEHUB_API_TOKEN")
            or ""
        ).strip()

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def _fallback_embeddings(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = _TOKEN_RE.findall((text or "").lower()) or ["empty"]
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                idx = val % self._dim
                sign = -1.0 if ((val >> 63) & 1) else 1.0
                out[i, idx] += sign
            norm = float(np.linalg.norm(out[i]))
            if norm > 1e-12:
                out[i] /= norm
        return out

    def _call_api(self, batch: list[str]) -> np.ndarray:
        token = self._get_token()
        if not token:
            return self._fallback_embeddings(batch)

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        payload = {
            "inputs": batch,
            "options": {"wait_for_model": True},
        }

        for attempt in range(3):
            try:
                with httpx.Client(timeout=20.0) as client:
                    resp = client.post(self.endpoint, headers=headers, json=payload)
            except httpx.TimeoutException:
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return self._fallback_embeddings(batch)

            if resp.status_code in (401, 402, 403, 404, 410):
                return self._fallback_embeddings(batch)

            if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue

            if resp.status_code >= 400:
                return self._fallback_embeddings(batch)

            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                return self._fallback_embeddings(batch)

            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            elif arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim == 2 and len(batch) == 1 and arr.shape[0] != 1:
                arr = arr.mean(axis=0, keepdims=True)

            if arr.ndim != 2 or arr.shape[0] != len(batch):
                return self._fallback_embeddings(batch)

            self._dim = int(arr.shape[1])
            return arr

        return self._fallback_embeddings(batch)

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