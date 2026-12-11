import numpy as np
import pytest

import corpus.memory as memory
from corpus.organize.embed import CachedEmbedder, HashingEmbedder


def test_stopped_run_saves_progress_and_resumes(tmp_path, monkeypatch):
    path = tmp_path / "cache.npz"
    texts = [f"text number {i} about topic {i % 7}" for i in range(1000)]
    calls = {"n": 0}

    def low_on_third_chunk(where=""):
        calls["n"] += 1
        if calls["n"] == 3:
            raise memory.MemoryLow("simulated")

    monkeypatch.setattr(memory, "guard", low_on_third_chunk)
    first = CachedEmbedder(HashingEmbedder(), path, chunk=100, save_every=10**9)
    with pytest.raises(memory.MemoryLow):
        first.embed(texts)
    assert path.exists()

    monkeypatch.setattr(memory, "guard", lambda where="": None)
    second = CachedEmbedder(HashingEmbedder(), path, chunk=100)
    assert len(second._cache) == 200
    assert np.allclose(second.embed(texts), HashingEmbedder().embed(texts))


def test_memory_report_is_available():
    assert memory.available() is None or memory.available()["total"] > 0
