"""Embedders turn text into L2-normalized vectors. The organizer receives one by injection, so it does no I/O."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, d) float32 array of L2-normalized rows. Empty text gives a zero row."""
        ...


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class HashingEmbedder:
    """Deterministic bag-of-words embedder for tests and synthetic data. No downloads, no model.

    Uses sublinear term counts over a hashed vocabulary. It ignores word order, so it is only a
    stand-in: real corpora use BgeSmallEmbedder.
    """

    def __init__(self, n_features: int = 2**12):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.name = f"hashing-{n_features}"
        self._vec = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm=None,
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._vec.n_features), dtype=np.float32)
        x = self._vec.transform(texts)
        x.data = 1.0 + np.log(x.data)  # sublinear tf
        return _normalize(x.toarray())


class BgeSmallEmbedder:
    """bge-small-en-v1.5 (384 dimensions) through fastembed's ONNX runtime, on CPU. Needs the `embed` extra."""

    model_name = "BAAI/bge-small-en-v1.5"

    def __init__(self, batch_size: int = 64, threads: int | None = None):
        from fastembed import TextEmbedding

        self.name = "bge-small-en-v1.5"
        self._model = TextEmbedding(self.model_name, threads=threads)
        self._batch = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), 384), dtype=np.float32)
        idx = [i for i, t in enumerate(texts) if t and t.strip()]
        if idx:
            vecs = list(self._model.embed([texts[i] for i in idx], batch_size=self._batch))
            out[idx] = np.asarray(vecs, dtype=np.float32)
        return _normalize(out)


class CachedEmbedder:
    """Wraps an embedder with a content-addressed cache, optionally persisted to a .npz file."""

    def __init__(self, inner: Embedder, path: str | Path | None = None):
        self.inner = inner
        self.name = inner.name
        self.path = Path(path) if path else None
        self._cache: dict[str, np.ndarray] = {}
        self._dirty = False
        if self.path and self.path.exists():
            data = np.load(self.path)
            self._cache = {k: data[k] for k in data.files}

    @staticmethod
    def _key(text: str) -> str:
        return "k" + hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if k not in self._cache}.items())
        if missing:
            vecs = self.inner.embed([t for _, t in missing])
            for (k, _), v in zip(missing, vecs):
                self._cache[k] = v
            self._dirty = True
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([self._cache[k] for k in keys]).astype(np.float32)

    def save(self) -> None:
        if self.path and self._dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, **self._cache)
            self._dirty = False


def get_embedder(name: str, cache: str | Path | None = None) -> Embedder:
    if name == "hashing":
        inner: Embedder = HashingEmbedder()
    elif name in ("bge-small", "bge-small-en-v1.5"):
        inner = BgeSmallEmbedder()
    else:
        raise ValueError(f"unknown embedder: {name}")
    return CachedEmbedder(inner, cache) if cache else inner
