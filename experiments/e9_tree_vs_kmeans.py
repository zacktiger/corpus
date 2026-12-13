"""Step 2 evidence: k-means seed variance and tree variants at the harness's matched levels. Core notes only."""
import sys, time
from dataclasses import replace
import numpy as np
from sklearn.cluster import KMeans
import scipy.cluster.hierarchy as sch

import corpus.organize.hierarchy as H
from corpus.eval import datasets as ds
from corpus.eval.metrics import scores
from corpus.organize import Levels, Prefs, get_embedder
from corpus.organize.core import _Context

_orig_linkage = H.linkage


def euclid_ward(y, method="ward", **kw):
    if method == "ward":
        y = np.sqrt(2.0 * np.clip(y, 0, None))
    return _orig_linkage(y, method=method, **kw)


def level_labels(ctx):
    """doc index -> piece index at each level (core notes only)."""
    out = []
    for level in ctx.levels:
        lab = {}
        for k, (_, p) in enumerate(level):
            for i in p.docs:
                lab[int(i)] = k
        out.append(lab)
    return out


def parents(ctx):
    return [[pa for pa, _ in level] for level in ctx.levels]


def refine(ctx, iters=10):
    """Top-down constrained Lloyd: at each level, reassign each note among the children of its (refined) parent."""
    V = ctx.vecs
    labs = level_labels(ctx)
    par = parents(ctx)
    core = sorted(labs[0])
    new = []
    prev = None
    for li, lab in enumerate(labs):
        cur = dict(lab)
        n_p = len(par[li])
        children_of = {}
        for k, pa in enumerate(par[li]):
            children_of.setdefault(pa, []).append(k)
        if prev is not None:  # notes whose parent changed: move to the nearest child of the new parent
            for i in core:
                if par[li][cur[i]] != prev[i]:
                    cur[i] = children_of[prev[i]][0]
        for _ in range(iters):
            cents = np.zeros((n_p, V.shape[1]))
            cnt = np.zeros(n_p)
            for i in core:
                cents[cur[i]] += V[i]; cnt[cur[i]] += 1
            nrm = np.linalg.norm(cents, axis=1, keepdims=True); nrm[nrm == 0] = 1
            cents /= nrm
            changed = 0
            for i in core:
                pa = par[li][cur[i]] if prev is None else prev[i]
                cands = children_of[pa]
                best = cands[int(np.argmax(cents[cands] @ V[i]))]
                if best != cur[i]:
                    cur[i] = best; changed += 1
            if not changed:
                break
        new.append(cur)
        prev = cur
    return new


def kmeans_range(X, gold, k, seeds=10):
    a = []
    for s in range(seeds):
        km = KMeans(n_clusters=k, n_init=3, random_state=s).fit_predict(X)
        a.append(scores(list(km), gold)["ami"])
    return np.mean(a), np.min(a), np.max(a), a[0]


def run(name, docs, emb, matched, prefs):
    print(f"\n=== {name} ({len(docs)} docs)", flush=True)
    variants = {"ward (current)": None, "average": "average", "ward on euclid": "euclid"}
    results = {}
    for vname, how in variants.items():
        t0 = time.perf_counter()
        H.linkage = euclid_ward if how == "euclid" else _orig_linkage
        p = replace(prefs, linkage="average") if how == "average" else prefs
        ctx = _Context(docs, p, emb)
        H.linkage = _orig_linkage
        labs = level_labels(ctx)
        sets = {vname: labs}
        if how is None:
            sets["ward + refine"] = refine(ctx)
            base_ctx = ctx
        for sname, L in sets.items():
            row = []
            for lvl, key in matched:
                li = 0 if lvl == "top" else {"conservative": 1, "balanced": 2, "liberal": 3}[lvl]
                ids = [i for i in sorted(L[li]) if key in ctx.docs[i].labels]
                pred = [L[li][i] for i in ids]
                gold = [ctx.docs[i].labels[key] for i in ids]
                row.append((lvl, key, len(set(pred)), scores(pred, gold)["ami"]))
            results[sname] = row
        print(f"  {vname}: {time.perf_counter() - t0:.1f}s", flush=True)
    ctx = base_ctx
    labs = level_labels(ctx)
    for (lvl, key) in matched:
        li = 0 if lvl == "top" else {"conservative": 1, "balanced": 2, "liberal": 3}[lvl]
        ids = [i for i in sorted(labs[li]) if key in ctx.docs[i].labels]
        gold = [ctx.docs[i].labels[key] for i in ids]
        k = len(set(labs[li][i] for i in ids))
        m, lo, hi, s0 = kmeans_range(ctx.vecs[ids], gold, k)
        print(f"  {lvl}~{key} k={k}: k-means AMI seed0 {s0:.3f}, 10 seeds mean {m:.3f} [min {lo:.3f}, max {hi:.3f}]")
        for sname, row in results.items():
            r = [x for x in row if x[0] == lvl and x[1] == key][0]
            print(f"      {sname:16s} AMI {r[3]:.3f}  (k={r[2]})")


which = sys.argv[1:] or ["synthetic", "dbpedia", "20ng"]
if "synthetic" in which:
    docs = ds.synthetic(seed=0)
    run("synthetic", docs, get_embedder("hashing"), [("top", "coarse"), ("balanced", "fine")], Prefs(departure="rebuild"))
if "dbpedia" in which:
    docs = ds.dbpedia(n=5000, seed=0); n = len(docs)
    lv = Levels(level2=max(4, n // 70), level3=max(3, n // 219), level4=max(2, n // 600), top_fraction=1 / 9, max_size=10**9)
    emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / "dbpedia-bge-small.npz")
    run("DBpedia", docs, emb, [("top", "l1"), ("conservative", "l2"), ("balanced", "l3")], Prefs(levels=lv))
if "20ng" in which:
    docs = ds.newsgroups(); n = len(docs)
    lv = Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180), top_fraction=1 / 7, max_size=10**9)
    emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / "20ng-bge-small.npz")
    run("20NG", docs, emb, [("top", "coarse"), ("conservative", "fine")], Prefs(levels=lv))
