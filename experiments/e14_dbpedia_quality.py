"""E14: why is DBpedia quality at Balanced below even the worst k-means seed?

Same data, levels and Prefs as `corpus eval organize --dataset dbpedia`. Every row is scored with AMI
against the gold level the harness matches (top~l1, conservative~l2, balanced~l3), on the core notes
(the ones that are clustered; journal, duplicates, title-only and outliers left out), at the k our plan
has at that level. Rows:

  ours, seeds 0-9         the organizer as it is; the seed only changes the micro-clusters
  k-means on notes        flat k-means, seeds 0-9, n_init 3 (the harness baseline)
  k-means on units        k-means on the seed-0 micro-cluster centroids, weighted by size
  flat cut of our tree    the seed-0 tree cut once, globally, at k (undo the k-1 highest merges)
  direct tree, nested     the organizer with no micro-clusters (tree on notes), nested cuts as now
  direct tree, flat cut   that tree cut globally at k
  k-means inside parents  k-means inside each of our parent-level folders, with as many parts as
                          we made there: same nesting and same counts as ours, k-means inside

Also: the harness-scored seed-0 numbers (all placed notes) as a check against eval/results, folder
size statistics, the largest Balanced folders with their gold mix, and how the cut that made the
largest one went.

Run: python experiments/e14_dbpedia_quality.py [OUT.json]
"""
import json, sys, time
from collections import Counter
from dataclasses import replace

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score as ami_score

import corpus.organize.core as core
from corpus.eval import datasets as ds
from corpus.eval.metrics import leaf_assignment
from corpus.eval.run import _kmeans_scores
from corpus.memory import MemoryLow, describe, guard, peak_rss
from corpus.organize import Levels, Prefs, get_embedder
from corpus.organize.hierarchy import level_targets

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

SEEDS = range(10)
GOLD = ["l1", "l2", "l3"]
NAMES = ["top~l1", "conservative~l2", "balanced~l3"]


def levels_for(n: int) -> Levels:  # same as cli._run_eval for dbpedia
    return Levels(level2=max(4, n // 70), level3=max(3, n // 219), level4=max(2, n // 600), top_fraction=1 / 9,
                  max_size=10**9)


def level_labels(ctx) -> list[np.ndarray]:
    """Piece index per core note (in ctx.core order) at levels 1-3."""
    pos = {int(i): j for j, i in enumerate(ctx.core)}
    out = []
    for lvl in ctx.levels[:3]:
        lab = np.full(len(ctx.core), -1)
        for k, (_, p) in enumerate(lvl):
            lab[[pos[int(i)] for i in p.docs]] = k
        out.append(lab)
    return out


def parents(ctx, li: int) -> np.ndarray:
    return np.array([parent for parent, _ in ctx.levels[li]])


def flat_cut(tree, k: int, n_docs: int, pos: dict) -> np.ndarray:
    frontier = [tree.root]
    while len(frontier) < k:
        cand = [x for x in frontier if tree.children[x, 0] >= 0]
        if not cand:
            break
        x = max(cand, key=lambda n: (tree.height[n], tree.size[n], n))
        frontier.remove(x)
        frontier.extend(int(c) for c in tree.children[x])
    lab = np.full(n_docs, -1)
    for k_, x in enumerate(frontier):
        lab[[pos[int(i)] for i in tree.docs(x)]] = k_
    return lab


def size_stats(lab: np.ndarray, target: int) -> dict:
    s = np.array(sorted(Counter(lab.tolist()).values()))
    big = s[s > 3 * target]
    return {"k": len(s), "median": float(np.median(s)), "p90": float(np.percentile(s, 90)), "max": int(s.max()),
            "share_in_over_3x_target": round(float(big.sum() / s.sum()), 3), "n_over_3x": int(len(big)),
            "under_3": int((s < 3).sum())}


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    print(describe(), flush=True)
    t_all = time.perf_counter()
    docs = ds.dbpedia(n=5000, seed=0)
    lv = levels_for(len(docs))
    base = Prefs(levels=lv)
    emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / "dbpedia-bge-small.npz")
    res: dict = {"timings": {}}

    # ours, seeds 0-9
    guard("e14")
    t0 = time.perf_counter()
    ctx0 = core._Context(docs, base, emb)
    res["timings"]["build_seed0_s"] = round(time.perf_counter() - t0, 1)
    core_idx = ctx0.core
    gold = [np.array([ctx0.docs[i].labels[g] for i in core_idx]) for g in GOLD]
    x = ctx0.vecs[core_idx]
    lab0 = level_labels(ctx0)
    ks = [len(set(l.tolist())) for l in lab0]
    targets = level_targets(len(core_idx), lv, 3)
    print(f"{len(docs)} notes, core {len(core_idx)}, units {len(ctx0.trees[0][1].unit_docs)}, "
          f"pieces per level {ks}, size targets {targets}, build {res['timings']['build_seed0_s']} s", flush=True)

    # Check against the harness: seed 0, all placed notes.
    sorted_docs = ctx0.docs
    idx_of = {d.id: i for i, d in enumerate(sorted_docs)}
    check = {}
    for name, g in zip(NAMES, GOLD):
        lvl = name.split("~")[0]
        plan = core._plan_from_levels(ctx0, "conservative" if lvl == "top" else lvl)
        assign = leaf_assignment(plan, level=1 if lvl == "top" else None)
        o, km = _kmeans_scores(sorted_docs, ctx0.vecs, idx_of, assign, g, 0)
        check[name] = (round(o["ami"], 3), round(km["ami"], 3), round(km["ami_min"], 3), round(km["ami_max"], 3))
    res["harness_check"] = check
    print(f"harness check (ours, k-means mean, min, max): {check}", flush=True)

    rows: dict[str, list] = {}
    ours = [[ami_score(gold[li], lab0[li]) for li in range(3)]]
    t0 = time.perf_counter()
    for s in SEEDS[1:]:
        guard("e14")
        c = core._Context(docs, replace(base, seed=s), emb)
        ll = level_labels(c)
        assert np.array_equal(c.core, core_idx)  # outliers don't depend on the seed
        ours.append([ami_score(gold[li], ll[li]) for li in range(3)])
        del c
    res["timings"]["ours_9_more_seeds_s"] = round(time.perf_counter() - t0, 1)
    rows["ours, seeds 0-9"] = ours

    t0 = time.perf_counter()
    rows["k-means on notes, seeds 0-9"] = [
        [ami_score(gold[li], KMeans(n_clusters=ks[li], n_init=3, random_state=s).fit_predict(x)) for li in range(3)]
        for s in SEEDS]
    res["timings"]["kmeans_notes_s"] = round(time.perf_counter() - t0, 1)

    tree = ctx0.trees[0][1]
    pos = {int(i): j for j, i in enumerate(core_idx)}
    unit_of = np.zeros(len(core_idx), dtype=int)
    for u, members in enumerate(tree.unit_docs):
        unit_of[[pos[int(i)] for i in members]] = u
    cent = np.stack([ctx0.vecs[m].mean(axis=0) for m in tree.unit_docs])
    w = np.array([len(m) for m in tree.unit_docs])
    rows["k-means on units (seed-0 units), seeds 0-9"] = [
        [ami_score(gold[li], KMeans(n_clusters=ks[li], n_init=3, random_state=s).fit_predict(cent, sample_weight=w)[unit_of])
         for li in range(3)] for s in SEEDS]

    flat = [flat_cut(tree, ks[li], len(core_idx), pos) for li in range(3)]
    rows["flat cut of our tree (seed 0)"] = [[ami_score(gold[li], flat[li]) for li in range(3)]]

    guard("e14")
    t0 = time.perf_counter()
    cd = core._Context(docs, replace(base, direct_limit=10**9), emb)
    res["timings"]["direct_build_s"] = round(time.perf_counter() - t0, 1)
    assert np.array_equal(cd.core, core_idx)
    ld = level_labels(cd)
    rows["direct tree (no micro-clusters), nested cuts"] = [[ami_score(gold[li], ld[li]) for li in range(3)]]
    res["direct_pieces"] = [len(set(l.tolist())) for l in ld]
    posd = {int(i): j for j, i in enumerate(cd.core)}
    rows["direct tree, flat cut at our k"] = [
        [ami_score(gold[li], flat_cut(cd.trees[0][1], ks[li], len(core_idx), posd)) for li in range(3)]]

    # k-means inside our parent folders, as many parts as we made there.
    inside = []
    for s in SEEDS:
        row = [float("nan")]
        for li in (1, 2):
            par = parents(ctx0, li)
            lab = np.full(len(core_idx), -1)
            nxt = 0
            for pk in range(len(ctx0.levels[li - 1])):
                m = np.flatnonzero(lab0[li - 1] == pk)
                n_parts = int((par == pk).sum())
                if n_parts <= 1:
                    lab[m] = nxt
                else:
                    lab[m] = nxt + KMeans(n_clusters=n_parts, n_init=3, random_state=s).fit_predict(x[m])
                nxt += max(n_parts, 1)
            row.append(ami_score(gold[li], lab))
        inside.append(row)
    rows["k-means inside our parent folders, seeds 0-9"] = inside

    print("\nAMI per level (mean [min, max] over seeds where there are several):")
    print(f"  {'row':48s} {'top~l1':>22s} {'cons~l2':>22s} {'bal~l3':>22s}")
    res["rows"] = {}
    for name, vals in rows.items():
        a = np.array(vals, dtype=float)
        cells = []
        for li in range(3):
            col = a[:, li]
            if np.isnan(col).all():
                cells.append(f"{'-':>22s}")
            elif len(col) > 1:
                cells.append(f"{col.mean():.3f} [{col.min():.3f},{col.max():.3f}]".rjust(22))
            else:
                cells.append(f"{col[0]:.3f}".rjust(22))
        res["rows"][name] = a.tolist()
        print(f"  {name:48s} " + " ".join(cells), flush=True)

    # Folder sizes at each level: ours, k-means seed 0, flat cut.
    print("\nFolder sizes (core notes):")
    res["sizes"] = {}
    for li in range(3):
        km0 = KMeans(n_clusters=ks[li], n_init=3, random_state=0).fit_predict(x)
        for name, lab in (("ours", lab0[li]), ("k-means", km0), ("flat cut", flat[li])):
            st = size_stats(lab, targets[li])
            res["sizes"][f"{NAMES[li]} {name}"] = st
            print(f"  {NAMES[li]:16s} {name:9s} {st}", flush=True)

    # Largest Balanced folders and their gold mix.
    print("\nLargest Balanced folders (seed 0):")
    big = Counter(lab0[2].tolist()).most_common(6)
    res["largest"] = []
    for k, size in big:
        m = lab0[2] == k
        g3 = Counter(gold[2][m].tolist())
        g2 = Counter(gold[1][m].tolist())
        par = parents(ctx0, 2)[k]
        siblings = int((parents(ctx0, 2) == par).sum())
        e = {"name": ctx0.names[2][k][0], "size": int(size), "l3_classes": len(g3),
             "top_l3": g3.most_common(3), "top_l2": g2.most_common(2),
             "parent_size": int((lab0[1] == par).sum()), "siblings": siblings}
        res["largest"].append(e)
        print(f"  {e}", flush=True)

    # How was the largest Balanced folder cut? Replay split_piece on its parent.
    k_big = big[0][0]
    par = parents(ctx0, 2)[k_big]
    piece = ctx0.levels[1][par][1]
    want = int(np.ceil(len(piece.docs) / targets[2]))
    frontier = list(piece.nodes)
    while len(frontier) < want:
        cand = [n for n in frontier if tree.children[n, 0] >= 0]
        if not cand:
            break
        n = max(cand, key=lambda q: (tree.height[q], tree.size[q], q))
        frontier.remove(n)
        frontier.extend(int(c) for c in tree.children[n])
    sizes = sorted((int(tree.size[n]) for n in frontier), reverse=True)
    res["largest_cut"] = {"parent_size": len(piece.docs), "asked_for": want, "parts_before_merge_tiny": sizes,
                          "tiny_parts": sum(1 for s in sizes if s < lv.min_size),
                          "parts_after": int((parents(ctx0, 2) == par).sum())}
    print(f"\nCut of the largest folder's parent: {res['largest_cut']}", flush=True)

    peak = peak_rss()
    res["wall_s"] = round(time.perf_counter() - t_all)
    res["peak_gb"] = round(peak / 2**30, 2) if peak else None
    print(f"\ntimings {res['timings']}; wall {res['wall_s']} s, peak memory {res['peak_gb']} GB")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    try:
        main()
    except MemoryLow as e:
        print(e, file=sys.stderr)
        sys.exit(3)
