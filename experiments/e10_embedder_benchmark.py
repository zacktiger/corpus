"""Embedder benchmark: speed (uncached) and organizer quality on a 1,000-post 20NG sample."""
import glob, time
from dataclasses import replace
from pathlib import Path
import numpy as np
from fastembed import TextEmbedding
from sklearn.cluster import KMeans
from tokenizers import Tokenizer

from corpus.eval.datasets import newsgroups
from corpus.eval.metrics import leaf_assignment, scores
from corpus.organize import Levels, Prefs, organize_presets
from corpus.organize.embed import _normalize
from corpus.memory import peak_rss

docs = newsgroups(limit=1000, seed=0)
n = len(docs)
lv = Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180), top_fraction=1 / 7, max_size=10**9)
prefs = Prefs(levels=lv)
bodies = [s.text for d in docs for s in d.sections]
print(f"sample: {n} posts, {len(bodies)} bodies", flush=True)

bge_tok = Tokenizer.from_file(glob.glob(str(Path.home() / "AppData/Local/Temp/fastembed_cache/models--Qdrant--bge-small-en-v1.5-onnx-Q/snapshots/*/tokenizer.json"))[0])


def cut_tokens(text, limit=254):  # 254 + [CLS] + [SEP] = 256
    enc = bge_tok.encode(text, add_special_tokens=False)
    if len(enc.ids) <= limit:
        return text
    return text[: enc.offsets[limit - 1][1]]


class FE:
    def __init__(self, model, pre=None):
        self.m = TextEmbedding(model)
        self.name, self.pre = model, pre
        self.secs = 0.0

    def embed(self, texts):
        if self.pre:
            texts = [self.pre(t) for t in texts]
        idx = [i for i, t in enumerate(texts) if t and t.strip()]
        t0 = time.perf_counter()
        vecs = list(self.m.embed([texts[i] for i in idx], batch_size=16))
        self.secs += time.perf_counter() - t0
        dim = len(vecs[0]) if vecs else 1
        out = np.zeros((len(texts), dim), dtype=np.float32)
        out[idx] = np.asarray(vecs, dtype=np.float32)
        return _normalize(out)


class Memo:  # embed each distinct text once per model, so the organizer's repeated calls aren't timed twice
    def __init__(self, inner):
        self.inner, self.name, self.c = inner, inner.name, {}

    def embed(self, texts):
        miss = [t for t in dict.fromkeys(texts) if t not in self.c]
        if miss:
            for t, v in zip(miss, self.inner.embed(miss)):
                self.c[t] = v
        return np.stack([self.c[t] for t in texts]) if texts else np.zeros((0, 1), np.float32)


variants = [
    ("bge-small 512", "BAAI/bge-small-en-v1.5", None),
    ("bge-small 256", "BAAI/bge-small-en-v1.5", cut_tokens),
    ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2", None),
    ("arctic-embed-xs", "snowflake/snowflake-arctic-embed-xs", None),
    ("potion-base-8M", "minishlab/potion-base-8M", None),
]
rows = []
for label, model, pre in variants:
    fe = FE(model, pre)
    fe.embed(bodies[:32]); fe.secs = 0.0  # warm-up, not timed
    t0 = time.perf_counter()
    fe.embed(bodies)
    body_secs = fe.secs
    emb = Memo(fe)
    plans = organize_presets(docs, prefs, embed=emb)
    res = {}
    for lvl, key in (("top", "coarse"), ("conservative", "fine")):
        asg = leaf_assignment(plans["conservative"], level=1 if lvl == "top" else None)
        ids = [d.id for d in docs if d.id in asg]
        lab = {d.id: d.labels[key] for d in docs}
        ours = scores([asg[i] for i in ids], [lab[i] for i in ids])
        res[f"{lvl}~{key}"] = (ours["ami"], ours["k_pred"])
    print(f"{label:18s} bodies {len(bodies) / body_secs:6.1f} texts/s ({body_secs:5.1f} s)  "
          f"top~coarse AMI {res['top~coarse'][0]:.3f} (k={res['top~coarse'][1]})  "
          f"cons~fine AMI {res['conservative~fine'][0]:.3f} (k={res['conservative~fine'][1]})", flush=True)
peak = peak_rss()
print(f"peak memory {peak / 2**30:.2f} GB" if peak else "")
