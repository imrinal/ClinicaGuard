from __future__ import annotations

import numpy as np


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def cos_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    arr_a = np.asarray(a, dtype=np.float32)
    arr_b = np.asarray(b, dtype=np.float32)
    if arr_a.ndim == 1:
        arr_a = arr_a.reshape(1, -1)
    if arr_b.ndim == 1:
        arr_b = arr_b.reshape(1, -1)
    return normalize_embeddings(arr_a) @ normalize_embeddings(arr_b).T