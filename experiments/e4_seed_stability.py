"""E4: what makes the organizer unstable across seeds, and what fixes it?

For each variant, build the Balanced plan with seeds 0, 1, 2 and report the mean ARI over the 3 pairs
(the seed-stability gate compares seeds 0 and 1), plus AMI against gold at one matched level, time and
peak memory. The seed is only used to build micro-clusters (above Prefs.direct_limit notes), so the
variants change how micro-clusters are built.

Run: python experiments/e4_seed_stability.py [dbpedia] [20ng]
"""
import sys, time
from dataclasses import replace
from itertools import combinations

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score

import corpus.organize.core as core
from corpus.eval import datasets as ds
from corpus.eval.metrics import leaf_assignment, scores
from corpus.memory import guard, peak_rss
from corpus.organize import Levels, Prefs, get_embedder

_orig_micro = core.micro_units


def micro_with(algo: str, n_init: int):
    """A micro_units replacement: same grouping rules, different k-means."""
    def micro_units(vecs, groups, micro_size, direct_limit, seed):
        total = sum(len(g) for g in groups)
        if total <= direct_limit:
            return [np.array([i]) for g in groups for i in g]
        units = []
        for g in groups:
            g = np.asarray(g)
            k = max(1, round(len(g) / micro_size))
            if k == 1 or len(g) <= micro_size:
                units.append(g)
                continue
            if algo == "minibatch":
                km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=n_init, batch_size=2048)
            else:
                km = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
            lab = km.fit_predict(vecs[g])
            units += [g[lab == c] for c in range(k) if (lab == c).any()]
        return units
    return micro_units


def run(name, docs, emb, base, gold_level, gold_key, variants, seeds=(0, 1, 2)):
    print(f"\n=== {name} ({len(docs)} notes); quality = AMI {gold_level} vs '{gold_key}'", flush=True)
    print(f"  {'variant':34s} {'ARI mean':>8s} {'ARI min':>8s} {'AMI':>6s} {'units':>6s} {'s/build':>8s}", flush=True)
    for label, prefs_change, micro in variants:
        guard("e4")
        core.micro_units = micro or _orig_micro
        assigns, amis, secs, units = [], [], [], 0
        for s in seeds:
            p = replace(base, seed=s, **prefs_change)
            t0 = time.perf_counter()
            ctx = core._Context(docs, p, emb)
            plan = core._plan_from_levels(ctx, "balanced")
            secs.append(time.perf_counter() - t0)
            units = len(ctx.trees[0][1].unit_docs)
            a = leaf_assignment(plan)
            assigns.append(a)
            lvl_plan = plan if gold_level == "balanced" else core._plan_from_levels(ctx, gold_level)
            g = leaf_assignment(lvl_plan)
            by_id = {d.id: d for d in docs}
            ids = [d for d in g if gold_key in by_id[d].labels]
            amis.append(scores([g[d] for d in ids], [by_id[d].labels[gold_key] for d in ids])["ami"])
        aris = []
        for x, y in combinations(assigns, 2):
            common = sorted(set(x) & set(y))
            aris.append(adjusted_rand_score([x[d] for d in common], [y[d] for d in common]))
        core.micro_units = _orig_micro
        print(f"  {label:34s} {np.mean(aris):8.3f} {min(aris):8.3f} {np.mean(amis):6.3f} {units:6d} {np.mean(secs):8.1f}",
              flush=True)


variants = [
    ("micro 4, minibatch n_init 3 (now)", {}, None),
    ("micro 2, minibatch n_init 3", {"micro_size": 2}, None),
    ("micro 8, minibatch n_init 3", {"micro_size": 8}, None),
    ("micro 16, minibatch n_init 3", {"micro_size": 16}, None),
    ("micro 32, minibatch n_init 3", {"micro_size": 32}, None),
    ("micro 4, minibatch n_init 10", {}, micro_with("minibatch", 10)),
    ("micro 4, full k-means n_init 3", {}, micro_with("kmeans", 3)),
    ("micro 16, full k-means n_init 3", {"micro_size": 16}, micro_with("kmeans", 3)),
]
which = [a for a in sys.argv[1:] if a != "followup"] or ([] if "followup" in sys.argv[1:] else ["dbpedia", "20ng"])
t_all = time.perf_counter()
if "dbpedia" in which:
    docs = ds.dbpedia(n=5000, seed=0); n = len(docs)
    lv = Levels(level2=max(4, n // 70), level3=max(3, n // 219), level4=max(2, n // 600), top_fraction=1 / 9, max_size=10**9)
    emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / "dbpedia-bge-small.npz")
    run("DBpedia", docs, emb, Prefs(levels=lv), "balanced", "l3",
        variants + [("no micro-clusters (direct)", {"direct_limit": 10**9}, None)])
if "20ng" in which:
    docs = ds.newsgroups(); n = len(docs)
    lv = Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180), top_fraction=1 / 7, max_size=10**9)
    emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / "20ng-bge-small.npz")
    run("20NG", docs, emb, Prefs(levels=lv), "conservative", "fine", variants)
peak = peak_rss()
print(f"\nwall {time.perf_counter() - t_all:.0f} s, peak memory {peak / 2**30:.2f} GB" if peak else "")


# --- Follow-up (run with argument "followup"): is the instability in the method or in the data? -------
def followup():
    import random
    from sklearn.cluster import KMeans as KM

    def ari_common(x, y):
        common = sorted(set(x) & set(y))
        return adjusted_rand_score([x[d] for d in common], [y[d] for d in common])

    sets = []
    d = ds.dbpedia(n=5000, seed=0); n = len(d)
    lv = Levels(level2=max(4, n // 70), level3=max(3, n // 219), level4=max(2, n // 600), top_fraction=1 / 9, max_size=10**9)
    sets.append(("DBpedia", d, get_embedder("bge-small", cache=ds.CACHE / "embeddings" / "dbpedia-bge-small.npz"), Prefs(levels=lv)))
    d = ds.newsgroups(); n = len(d)
    lv = Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180), top_fraction=1 / 7, max_size=10**9)
    sets.append(("20NG", d, get_embedder("bge-small", cache=ds.CACHE / "embeddings" / "20ng-bge-small.npz"), Prefs(levels=lv)))
    for name, docs, emb, base in sets:
        guard("e4 followup")
        ctx = core._Context(docs, base, emb)
        plan = core._plan_from_levels(ctx, "balanced")
        a = leaf_assignment(plan)
        ids = sorted(a)
        idx = [ctx.index[i] for i in ids]
        k = len(set(a.values()))
        labs = [KM(n_clusters=k, n_init=3, random_state=s).fit_predict(ctx.vecs[idx]) for s in range(3)]
        km = [adjusted_rand_score(labs[i], labs[j]) for i, j in combinations(range(3), 2)]
        print(f"\n=== {name}: flat k-means at the Balanced k={k}, ARI across seeds 0-2: mean {np.mean(km):.3f} min {min(km):.3f}")
        # Perturbation: drop 10% of notes (3 different draws); ARI on the notes both plans share.
        variants = [("micro 4 (now)", {})] + ([("no micro-clusters (direct)", {"direct_limit": 10**9})] if name == "DBpedia" else [])
        for label, change in variants:
            full = leaf_assignment(core._plan_from_levels(core._Context(docs, replace(base, **change), emb), "balanced"))
            r = []
            for s in range(3):
                keep = set(random.Random(100 + s).sample([x.id for x in docs], int(0.9 * len(docs))))
                sub = [x for x in docs if x.id in keep]
                part = leaf_assignment(core._plan_from_levels(core._Context(sub, replace(base, **change), emb), "balanced"))
                r.append(ari_common(full, part))
            print(f"  {label:28s} drop 10% of notes, ARI on the rest: mean {np.mean(r):.3f} min {min(r):.3f}")
        rk = []
        for s in range(3):
            keep = sorted(random.Random(100 + s).sample(range(len(idx)), int(0.9 * len(idx))))
            lab_full = KM(n_clusters=k, n_init=3, random_state=0).fit_predict(ctx.vecs[idx])
            lab_sub = KM(n_clusters=k, n_init=3, random_state=0).fit_predict(ctx.vecs[[idx[i] for i in keep]])
            rk.append(adjusted_rand_score(lab_full[keep], lab_sub))
        print(f"  {'flat k-means (same seed)':28s} drop 10% of notes, ARI on the rest: mean {np.mean(rk):.3f} min {min(rk):.3f}")


if "followup" in sys.argv[1:]:
    followup()
