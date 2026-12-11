"""Embedders turn text into L2-normalized vectors. The organizer receives one by injection, so it does no I/O."""

from __future__ import annotations

import hashlib
import os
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

    # Batch 16: measured peak 1.84 GB vs 3.80 GB at batch 64 on 400 20-Newsgroups posts, and no slower.
    def __init__(self, batch_size: int = 16, threads: int | None = None):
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
    """Wraps an embedder with a content-addressed cache, optionally persisted to a .npz file.

    New texts are embedded in chunks. Before each chunk the memory guard runs, and the cache is saved
    to disk every `save_every` new vectors, so a run that is stopped (memory guard, Ctrl-C, a killed
    process) resumes where it left off instead of starting over.
    """

    def __init__(self, inner: Embedder, path: str | Path | None = None, chunk: int = 256,
                 save_every: int = 2048, progress: bool = False):
        self.inner = inner
        self.name = inner.name
        self.path = Path(path) if path else None
        self.chunk, self.save_every, self.progress = chunk, save_every, progress
        self._cache: dict[str, np.ndarray] = {}
        self._unsaved = 0
        if self.path and self.path.exists():
            data = np.load(self.path, allow_pickle=False)
            self._cache = dict(zip(data["keys"].tolist(), data["vecs"]))

    @staticmethod
    def _key(text: str) -> str:
        return "k" + hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        from ..memory import MemoryLow, guard

        keys = [self._key(t) for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if k not in self._cache}.items())
        try:
            for start in range(0, len(missing), self.chunk):
                guard("embedding")
                part = missing[start : start + self.chunk]
                vecs = self.inner.embed([t for _, t in part])
                for (k, _), v in zip(part, vecs):
                    self._cache[k] = v
                self._unsaved += len(part)
                if self.progress:
                    print(f"  embedded {min(start + self.chunk, len(missing))}/{len(missing)} new texts", flush=True)
                if self._unsaved >= self.save_every:
                    self.save()
        except (MemoryLow, KeyboardInterrupt):
            self.save()
            raise
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([self._cache[k] for k in keys]).astype(np.float32)

    def save(self) -> None:
        if not (self.path and self._unsaved):
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._cache)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.array(keys), vecs=np.stack([self._cache[k] for k in keys]).astype(np.float32))
        os.replace(tmp, self.path)  # atomic: a crash mid-save never corrupts the cache
        self._unsaved = 0


def get_embedder(name: str, cache: str | Path | None = None, progress: bool = False) -> Embedder:
    if name == "hashing":
        inner: Embedder = HashingEmbedder()
    elif name in ("bge-small", "bge-small-en-v1.5"):
        inner = BgeSmallEmbedder()
    else:
        raise ValueError(f"unknown embedder: {name}")
    return CachedEmbedder(inner, cache, progress=progress) if cache else inner
