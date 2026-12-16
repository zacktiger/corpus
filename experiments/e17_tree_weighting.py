"""E17: is the tree a chain, and does weighting micro-clusters by size fix it?

Today `hierarchy.build_tree` runs SciPy Ward on a distance matrix between micro-cluster centroids, so
every micro-cluster counts as one point whether it holds 1 note or 8. This script:

  Part 1 (chain check, seed 0, no gates): for today's tree, two weighted-Ward trees and (DBpedia only)
  the direct tree, the share of big nodes whose smaller child holds under 5% of the node ("peels"), and
  the path down from the parent of the largest Balanced folder.

  Part 2 (gates): the same `evaluate` call as the CLI, with `core.build_tree` swapped for
    V1  weighted Ward on today's distance (1 - cosine of normalised centroids, with folder/link shrink)
    V2  exact Ward: Euclidean distance between raw centroids (means of note vectors), same shrink.
  The organizer default is not changed: the function is swapped in for this script only.

Weighted Ward is a nearest-neighbour chain with Lance-Williams updates on squared distances. The start
distance between units of n_i and n_j notes is 2 n_i n_j / (n_i + n_j) * e^2 (SciPy's convention: two
single points start at e). `self_test` checks it against SciPy.

Run: python experiments/e17_tree_weighting.py OUT_DIR [--part1-only] [dbpedia] [20ng]
"""
import json, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from sklearn.metrics import adjusted_mutual_info_score as ami_score

import corpus.organize.core as core
import corpus.organize.hierarchy as hierarchy
from corpus.eval import datasets as ds
from corpus.eval.run import evaluate
from corpus.memory import MemoryLow, describe, guard, peak_rss
from corpus.organize import Levels, Prefs, get_embedder
from corpus.organize.hierarchy import Tree, level_targets

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

ORIG_BUILD = core.build_tree
PEEL = 0.05


# ---------------------------------------------------------------- weighted Ward

def unit_distances(vecs, units, folder_ids, link_pairs, folder_weight, link_weight, raw: bool):
    """As hierarchy.build_tree's distance, but raw=True uses Euclidean distance between raw centroids."""
    m = len(units)
    sizes = np.array([len(u) for u in units], dtype=np.int64)
    cent = np.stack([vecs[u].mean(axis=0) for u in units]).astype(np.float64)
    if raw:
        sq = (cent * cent).sum(1)
        d = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2 * cent @ cent.T, 0.0, None))
    else:
        norms = np.linalg.norm(cent, axis=1, keepdims=True)
        norms[norms == 0] = 1
        cent = cent / norms
        d = np.clip(1.0 - cent @ cent.T, 0.0, 2.0)
    if folder_weight > 0:
        n_f = int(folder_ids.max()) + 1 if len(folder_ids) else 1
        prof = np.zeros((m, n_f))
        for i, u in enumerate(units):
            np.add.at(prof[i], folder_ids[u], 1.0)
        prof /= sizes[:, None]
        d *= 1.0 - folder_weight * (prof @ prof.T)
    if link_weight > 0 and len(link_pairs):
        unit_of = np.full(vecs.shape[0], -1, dtype=np.int64)
        for i, u in enumerate(units):
            unit_of[u] = i
        cnt = np.zeros((m, m))
        a, b = unit_of[link_pairs[:, 0]], unit_of[link_pairs[:, 1]]
        inside = (a >= 0) & (b >= 0)
        np.add.at(cnt, (a[inside], b[inside]), 1.0)
        np.add.at(cnt, (b[inside], a[inside]), 1.0)
        d *= 1.0 - link_weight * np.minimum(1.0, cnt / np.minimum.outer(sizes, sizes))
    np.fill_diagonal(d, 0.0)
    return d, sizes


def ward_nn_chain(e: np.ndarray, w: np.ndarray) -> list[tuple[int, int, float]]:
    """Ward on m weighted points given their distances e. Returns merges (node_a, node_b, height) in
    the order found; node ids are 0..m-1 for points and m+i for merge i, so children precede parents."""
    m = len(w)
    size = w.astype(np.float64).copy()
    D = 2.0 * np.outer(size, size) / (size[:, None] + size[None, :]) * (e.astype(np.float64) ** 2)
    np.fill_diagonal(D, np.inf)
    active = np.ones(m, bool)
    node = np.arange(m)  # node id currently held by each slot
    merges: list[tuple[int, int, float]] = []
    chain: list[int] = []
    for _ in range(m - 1):
        while True:
            if not chain:
                chain.append(int(np.flatnonzero(active)[0]))
            x = chain[-1]
            y = int(np.argmin(D[x]))
            if len(chain) > 1 and D[x, chain[-2]] <= D[x, y]:
                y = chain[-2]  # prefer the previous chain element on ties, so the chain terminates
            if len(chain) > 1 and y == chain[-2]:
                break
            chain.append(y)
        chain.pop(); chain.pop()
        dxy = D[x, y]
        merges.append((int(node[x]), int(node[y]), float(np.sqrt(dxy))))
        sx, sy = size[x], size[y]
        sk = size
        new = ((sk + sx) * D[x] + (sk + sy) * D[y] - sk * dxy) / (sk + sx + sy)
        new[~active] = np.inf
        new[x] = new[y] = np.inf
        D[y] = new; D[:, y] = new
        D[x] = np.inf; D[:, x] = np.inf
        active[x] = False
        size[y] = sx + sy
        node[y] = m + len(merges) - 1
    return merges


def tree_from_merges(units, merges) -> Tree:
    m = len(units)
    sizes = np.array([len(u) for u in units], dtype=np.int64)
    n_nodes = 2 * m - 1
    children = np.full((n_nodes, 2), -1, dtype=np.int64)
    size = np.zeros(n_nodes, dtype=np.int64)
    height = np.zeros(n_nodes)
    size[:m] = sizes
    for i, (a, b, h) in enumerate(merges):
        children[m + i] = (a, b)
        size[m + i] = size[a] + size[b]
        height[m + i] = h
    return Tree(units, children, size, n_nodes - 1, height)


def make_build(raw: bool):
    def build_tree(vecs, units, folder_ids, link_pairs, folder_weight, link_weight, method):
        assert method == "ward"
        m = len(units)
        if m == 1:
            sizes = np.array([len(u) for u in units], dtype=np.int64)
            return Tree(units, np.full((1, 2), -1), sizes, 0, np.zeros(1))
        e, sizes = unit_distances(vecs, units, folder_ids, link_pairs, folder_weight, link_weight, raw)
        return tree_from_merges(units, ward_nn_chain(e, sizes))
    return build_tree


VARIANTS = {"today": ORIG_BUILD, "V1 weighted": make_build(False), "V2 exact": make_build(True)}


def self_test() -> None:
    from scipy.spatial.distance import pdist, squareform
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 5))
    e = squareform(pdist(x))
    ours = sorted(h for _, _, h in ward_nn_chain(e, np.ones(60)))
    ref = sorted(linkage(x, method="ward")[:, 2])
    assert np.allclose(ours, ref), "unit weights differ from SciPy"
    w = rng.integers(1, 6, size=25)
    pts = rng.normal(size=(25, 4))
    rep = np.repeat(pts, w, axis=0)
    ref = sorted(h for h in linkage(rep, method="ward")[:, 2] if h > 1e-9)
    ours = sorted(h for _, _, h in ward_nn_chain(squareform(pdist(pts)), w))
    assert np.allclose(ours, ref), "weighted differs from SciPy on copied points"
    print("self-test passed: unit weights and copied points match SciPy Ward", flush=True)


# ---------------------------------------------------------------- chain check

def peel_stats(tree: Tree, min_size: int) -> dict:
    m = len(tree.unit_docs)
    bal = []
    for v in range(m, len(tree.size)):
        if tree.size[v] >= min_size:
            a, b = tree.children[v]
            bal.append(min(tree.size[a], tree.size[b]) / tree.size[v])
    bal = np.array(bal)
    return {"big_nodes": int(len(bal)), "peel_share": round(float((bal < PEEL).mean()), 3),
            "under_10pct": round(float((bal < 0.10).mean()), 3), "median_balance": round(float(np.median(bal)), 3)}


def unit_sizes(tree: Tree) -> dict:
    s = np.array([len(u) for u in tree.unit_docs])
    return {"units": int(len(s)), "share_1_note": round(float((s == 1).mean()), 3),
            "share_1_2": round(float((s <= 2).mean()), 3), "median": float(np.median(s)), "max": int(s.max())}


def chain_path(tree: Tree, start: int, steps: int) -> list[dict]:
    """Follow the larger child down from `start`; at each split record what is peeled off."""
    out, v = [], start
    for _ in range(steps):
        if tree.children[v, 0] < 0:
            break
        a, b = (int(c) for c in tree.children[v])
        big, small = (a, b) if tree.size[a] >= tree.size[b] else (b, a)
        units_under = _units_under(tree, small)
        out.append({"size": int(tree.size[v]), "peeled": int(tree.size[small]), "peeled_units": units_under,
                    "height": round(float(tree.height[v]), 4)})
        v = big
    return out


def _units_under(tree: Tree, node: int) -> int:
    n, stack = 0, [node]
    while stack:
        x = stack.pop()
        if tree.children[x, 0] < 0:
            n += 1
        else:
            stack.extend(int(c) for c in tree.children[x])
    return n


def level_labels(ctx, li: int) -> np.ndarray:
    pos = {int(i): j for j, i in enumerate(ctx.core)}
    lab = np.full(len(ctx.core), -1)
    for k, (_, p) in enumerate(ctx.levels[li]):
        lab[[pos[int(i)] for i in p.docs]] = k
    return lab


def part1(key, docs, lv, emb, gold_keys, res) -> None:
    prefs = Prefs(levels=lv)
    t3 = level_targets(len(docs), lv, 3)[2]
    variants = dict(VARIANTS)
    out = res.setdefault(key, {})
    for name, fn in list(variants.items()) + ([("direct (no micro-clusters)", ORIG_BUILD)] if key == "dbpedia" else []):
        guard("e17")
        core.build_tree = fn
        p = prefs if not name.startswith("direct") else Prefs(levels=lv, direct_limit=10**9)
        t0 = time.perf_counter()
        ctx = core._Context(docs, p, emb)
        secs = time.perf_counter() - t0
        core.build_tree = ORIG_BUILD
        tree = ctx.trees[0][1]
        row = {"build_s": round(secs, 1), "peels (nodes >= 2x Balanced target)": peel_stats(tree, 2 * t3),
               "unit_sizes": unit_sizes(tree)}
        sizes = []
        for li in range(3):
            c = Counter(level_labels(ctx, li).tolist())
            s = np.array(sorted(c.values()))
            sizes.append({"k": len(s), "median": float(np.median(s)), "max": int(s.max())})
        row["folders per level"] = sizes
        if gold_keys:
            core_idx = ctx.core
            row["AMI nested"] = [round(ami_score([ctx.docs[i].labels[g] for i in core_idx], level_labels(ctx, li)), 3)
                                 for li, g in enumerate(gold_keys)]
        # Path down from the parent of the largest Balanced folder.
        lab3 = level_labels(ctx, 2)
        k_big, n_big = Counter(lab3.tolist()).most_common(1)[0]
        par = ctx.levels[2][k_big][0]
        piece = ctx.levels[1][par][1]
        start = max(piece.nodes, key=lambda n: tree.size[n])
        path = chain_path(tree, start, 15)
        row["largest Balanced folder"] = {"size": int(n_big), "parent_size": int(len(piece.docs)),
                                          "parent_nodes": len(piece.nodes),
                                          "first_15_splits_peeling_under_5pct":
                                              sum(1 for s in path if s["peeled"] < PEEL * s["size"]),
                                          "path": path}
        out[name] = row
        print(f"\n[{key}] {name}: build {secs:.1f} s", flush=True)
        for k_, v_ in row.items():
            if k_ != "largest Balanced folder":
                print(f"  {k_}: {v_}", flush=True)
        lb = row["largest Balanced folder"]
        print(f"  largest Balanced folder {lb['size']} notes, parent {lb['parent_size']} "
              f"({lb['parent_nodes']} tree nodes); of the first {len(path)} splits down from it, "
              f"{lb['first_15_splits_peeling_under_5pct']} peel off under 5%", flush=True)
        print("  path (node size -> notes peeled off [units]):", ", ".join(
            f"{s['size']}->{s['peeled']}[{s['peeled_units']}]" for s in path), flush=True)
        del ctx


# ---------------------------------------------------------------- main

def datasets(which):
    runs = []
    if "dbpedia" in which:
        db = ds.dbpedia(n=5000, seed=0); n = len(db)
        lv = Levels(level2=max(4, n // 70), level3=max(3, n // 219), level4=max(2, n // 600), top_fraction=1 / 9,
                    max_size=10**9)
        runs.append(("dbpedia", "DBpedia Classes", db, lv, [("top", "l1"), ("conservative", "l2"), ("balanced", "l3")],
                     ["l1", "l2", "l3"]))
    if "20ng" in which:
        ng = ds.newsgroups(); n = len(ng)
        lv = Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180), top_fraction=1 / 7,
                    max_size=10**9)
        runs.append(("20ng", "20 Newsgroups", ng, lv, [("top", "coarse"), ("conservative", "fine")], ["coarse", "fine"]))
    return runs


def main():
    args = sys.argv[1:]
    out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
    part1_only = "--part1-only" in args
    which = [a for a in args[1:] if not a.startswith("--")] or ["dbpedia", "20ng"]
    print(describe(), flush=True)
    self_test()
    t_all = time.perf_counter()
    res: dict = {"timings": {}}
    runs = datasets(which)

    for key, name, docs, lv, matched, gold_keys in runs:
        emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / f"{key}-bge-small.npz")
        t0 = time.perf_counter()
        part1(key, docs, lv, emb, gold_keys, res)
        res["timings"][f"part1_{key}_s"] = round(time.perf_counter() - t0)
    (out / "part1.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    if part1_only:
        print(f"\nwall {time.perf_counter() - t_all:.0f} s, peak {peak_rss() / 2**30:.2f} GB")
        return

    for vname in ("V1 weighted", "V2 exact"):
        for key, name, docs, lv, matched, gold_keys in runs:
            guard("e17")
            emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / f"{key}-bge-small.npz")
            core.build_tree = VARIANTS[vname]
            t0 = time.perf_counter()
            try:
                rep = evaluate(f"{name} ({vname} Ward)", docs, emb, matched, levels=lv, prefs=Prefs(), seed=0)
            finally:
                core.build_tree = ORIG_BUILD
            secs = time.perf_counter() - t0
            rep.details["wall_s"] = round(secs)
            tag = f"{key}-{vname.split()[0]}"
            (out / f"{tag}.md").write_text(rep.markdown(), encoding="utf-8")
            (out / f"{tag}.json").write_text(rep.to_json(), encoding="utf-8")
            res["timings"][f"gates_{tag}_s"] = round(secs)
            print(f"\n## {tag}: {sum(not g.passed for g in rep.gates if not g.info)} gated failures, {secs:.0f} s",
                  flush=True)
            print(rep.markdown(), flush=True)
            print("leaf sizes:", rep.details.get("leaf_sizes"), flush=True)
    (out / "part1.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    peak = peak_rss()
    print(f"\nwall {time.perf_counter() - t_all:.0f} s" + (f", peak memory {peak / 2**30:.2f} GB" if peak else ""))


if __name__ == "__main__":
    try:
        main()
    except MemoryLow as e:
        print(e, file=sys.stderr)
        sys.exit(3)
