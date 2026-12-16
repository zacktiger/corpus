"""E13: where does the 20NG plan move when 10% of notes are dropped?

The robustness gate (eval/run.py `_robustness`) builds the Balanced plan on all notes and on a random
90%, and compares them with ARI on the notes both share. This script repeats that with the same drops
and the same Prefs, but splits the rebuild into its stages so each one's share of the movement shows:

  A   full rebuild, as the gate does: new micro-clusters, new tree, new cuts
  A9  as A, but with level sizes recomputed for the smaller corpus (as the CLI would for n = 90%),
      so the cuts aim for the same folder counts as the full plan
  B   fixed units: the full run's micro-clusters, minus the dropped notes; new tree, new cuts
  C   fixed tree: the full run's tree, minus the dropped notes (empty units pruned); new cuts only

Notes that are core in the subset but were not core in the full run (an outlier there, for example)
join their most similar unit in B and C; their count is printed.

Every comparison is made at every level (1 = top, 2 = Conservative, 3 = Balanced, 4 = Liberal) on the
core notes both runs cluster, next to flat k-means at the same k with the same drops. Also printed:
the gate's own number (Balanced plan, all placed notes) as a check against eval/results, and seed 0 vs
seed 1 with no drop.

Run: python experiments/e13_robustness_breakdown.py [OUT.json] [--limit N]   (--limit: a smoke test on N posts)
"""
import json, random, sys, time
from collections import Counter
from dataclasses import replace

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import corpus.organize.core as core
from corpus.eval import datasets as ds
from corpus.eval.metrics import leaf_assignment
from corpus.memory import MemoryLow, describe, guard, peak_rss
from corpus.organize import Levels, Prefs, get_embedder
from corpus.organize.hierarchy import Tree

try:  # keep the machine usable while this runs
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

_micro, _build = core.micro_units, core.build_tree
DRAWS, SEED = 3, 0
stats: dict = {}


def levels_for(n: int) -> Levels:  # same as cli._run_eval for 20ng
    return Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180), top_fraction=1 / 7,
                  max_size=10**9)


def ari(a: dict, b: dict) -> float:
    common = sorted(set(a) & set(b))
    return float(adjusted_rand_score([a[d] for d in common], [b[d] for d in common]))


def moved(a: dict, b: dict) -> float:
    """Share of shared notes outside the full-run folder that best matches their new folder."""
    common = sorted(set(a) & set(b))
    best = Counter()
    for f, n in Counter((b[d], a[d]) for d in common).items():
        best[f[0]] = max(best[f[0]], n)
    return 1 - sum(best.values()) / len(common)


def level_assign(ctx) -> list[dict]:
    return [{ctx.ids[i]: k for k, (_, p) in enumerate(lvl) for i in p.docs} for lvl in ctx.levels]


def build(docs, prefs, emb, units_fn=None, tree_fn=None):
    core.micro_units = units_fn or _micro
    core.build_tree = tree_fn or _build
    try:
        guard("e13")
        t0 = time.perf_counter()
        ctx = core._Context(docs, prefs, emb)
        secs = time.perf_counter() - t0
    finally:
        core.micro_units, core.build_tree = _micro, _build
    return ctx, secs


def map_units(unit_ids, sub_ids, groups, vecs, keep_empty: bool):
    """The full run's units in the subset's indices; subset-only core notes join their nearest unit."""
    pos = {d: i for i, d in enumerate(sub_ids)}
    core_set = {int(i) for g in groups for i in g}
    units = [np.array(sorted(pos[d] for d in u if d in pos and pos[d] in core_set), dtype=int) for u in unit_ids]
    covered = {int(i) for u in units for i in u}
    extra = sorted(core_set - covered)
    live = [k for k, u in enumerate(units) if len(u)]
    if extra:
        cent = np.stack([vecs[units[k]].mean(axis=0) for k in live])
        cent /= np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-12)
        add: dict[int, list[int]] = {}
        for i in extra:
            add.setdefault(live[int(np.argmax(cent @ vecs[i]))], []).append(i)
        for k, xs in add.items():
            units[k] = np.array(sorted(list(units[k]) + xs), dtype=int)
    stats.update(extra=len(extra), emptied=len(units) - len(live))
    return units if keep_empty else [u for u in units if len(u)]


def prune_tree(tree: Tree, units: list[np.ndarray]) -> Tree:
    """`tree` with each unit's documents replaced by `units` (aligned); empty units and their
    one-child parents removed. Merge heights are kept, so the cut order is the full run's."""
    m, n_nodes = len(tree.unit_docs), len(tree.children)
    new = np.full(n_nodes, -1, dtype=np.int64)
    leaves = [i for i in range(m) if len(units[i])]
    new[leaves] = np.arange(len(leaves))
    mm, rows, hts = len(leaves), [], []
    for x in range(m, n_nodes):  # scipy merge ids grow, so children come before parents
        a, b = new[tree.children[x]]
        if a < 0 or b < 0:
            new[x] = max(a, b)
        else:
            new[x] = mm + len(rows)
            rows.append((a, b))
            hts.append(tree.height[x])
    n = mm + len(rows)
    children = np.full((n, 2), -1, dtype=np.int64)
    size, height = np.zeros(n, dtype=np.int64), np.zeros(n)
    size[:mm] = [len(units[i]) for i in leaves]
    for j, (a, b) in enumerate(rows):
        children[mm + j] = (a, b)
        size[mm + j] = size[a] + size[b]
        height[mm + j] = hts[j]
    return Tree([units[i] for i in leaves], children, size, int(new[tree.root]), height)


def kmeans_levels(ctx, ks) -> list[dict]:
    idx = ctx.core
    return [{ctx.ids[i]: int(c) for i, c in
             zip(idx, KMeans(n_clusters=k, n_init=3, random_state=SEED).fit_predict(ctx.vecs[idx]))} for k in ks]


def gold_of(docs):
    return {d.id: d.labels["fine"] for d in docs}


def example(full_ctx, full_lv, sub_ctx, sub_lv, gold, level=3, n=3):
    """The full run's largest folders at `level` and where their notes went."""
    li = level - 1
    sizes = Counter(full_lv[li].values())
    out = []
    for k, size in sizes.most_common(n):
        notes = [d for d, f in full_lv[li].items() if f == k and d in sub_lv[li]]
        dest = Counter(sub_lv[li][d] for d in notes).most_common(3)
        g = Counter(gold[d] for d in notes).most_common(1)[0]
        out.append({"folder": full_ctx.names[li][k][0], "size": size, "shared": len(notes),
                    "gold_top": f"{g[0]} {g[1]}",
                    "went_to": [(sub_ctx.names[li][j][0], c) for j, c in dest]})
    return out


def main():
    args = sys.argv[1:]
    limit = int(args.pop(args.index("--limit") + 1)) if "--limit" in args else None
    args = [a for a in args if a != "--limit"]
    out_path = args[0] if args else None
    print(describe(), flush=True)
    t_all = time.perf_counter()
    docs = ds.newsgroups(limit=limit)
    gold = gold_of(docs)
    emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / "20ng-bge-small.npz")
    base = replace(Prefs(levels=levels_for(len(docs))), seed=SEED)
    res: dict = {"draws": []}

    full, secs = build(docs, base, emb)
    full_lv = level_assign(full)
    tree = full.trees[0][1]
    unit_ids = [[full.ids[i] for i in u] for u in tree.unit_docs]
    ks = [len(lvl) for lvl in full.levels]
    full_bal = leaf_assignment(core._plan_from_levels(full, "balanced"))
    km_full = kmeans_levels(full, ks)
    res["full"] = {"core": len(full.core), "units": len(unit_ids), "pieces": ks, "secs": round(secs, 1),
                   "level1_sizes": sorted((len(p.docs) for _, p in full.levels[0]), reverse=True)}
    print(f"full: {len(docs)} notes, core {len(full.core)}, units {len(unit_ids)}, pieces per level {ks}, "
          f"level-1 sizes {res['full']['level1_sizes']}, {secs:.0f} s", flush=True)

    s1, secs = build(docs, replace(base, seed=SEED + 1), emb)
    s1_lv = level_assign(s1)
    res["seed1"] = {"ari": [ari(full_lv[i], s1_lv[i]) for i in range(4)],
                    "moved": [moved(full_lv[i], s1_lv[i]) for i in range(4)],
                    "pieces": [len(l) for l in s1.levels], "secs": round(secs, 1)}
    print(f"seed 1, no drop: ARI per level {np.round(res['seed1']['ari'], 3).tolist()}, {secs:.0f} s", flush=True)
    del s1

    for s in range(DRAWS):
        kept = set(random.Random(SEED + 100 + s).sample([d.id for d in docs], int(0.9 * len(docs))))
        sub = [d for d in docs if d.id in kept]
        sub_ids = sorted(kept)
        draw = {"draw": s}

        def units_B(vecs, groups, *_):
            return map_units(unit_ids, sub_ids, groups, vecs, keep_empty=False)

        def units_C(vecs, groups, *_):
            return map_units(unit_ids, sub_ids, groups, vecs, keep_empty=True)

        def tree_C(vecs, units, *_):
            return prune_tree(tree, units)

        variants = [("A", base, None, None), ("A9", replace(base, levels=levels_for(len(sub))), None, None),
                    ("B", base, units_B, None), ("C", base, units_C, tree_C)]
        for name, prefs, ufn, tfn in variants:
            stats.clear()
            ctx, secs = build(sub, prefs, emb, ufn, tfn)
            lv = level_assign(ctx)
            v = {"ari": [ari(full_lv[i], lv[i]) for i in range(4)],
                 "moved": [moved(full_lv[i], lv[i]) for i in range(4)],
                 "pieces": [len(l) for l in ctx.levels], "units": len(ctx.trees[0][1].unit_docs),
                 "core": len(ctx.core), "secs": round(secs, 1), **stats,
                 "core_lost": len((set(full.ids[i] for i in full.core) & kept) - set(ctx.ids[i] for i in ctx.core)),
                 "core_gained": len(set(ctx.ids[i] for i in ctx.core) - set(full.ids[i] for i in full.core))}
            if name == "A":
                v["gate_ari"] = ari(full_bal, leaf_assignment(core._plan_from_levels(ctx, "balanced")))
                km = kmeans_levels(ctx, ks)
                draw["kmeans"] = {"ari": [ari(km_full[i], km[i]) for i in range(4)],
                                  "moved": [moved(km_full[i], km[i]) for i in range(4)]}
            if s == 0 and name in ("A", "C"):
                v["example"] = example(full, full_lv, ctx, lv, gold)
            draw[name] = v
            print(f"draw {s} {name:3s}: ARI per level {np.round(v['ari'], 3).tolist()}, moved "
                  f"{np.round(v['moved'], 3).tolist()}, pieces {v['pieces']}, units {v['units']}, "
                  f"core {v['core']} (lost {v['core_lost']}, gained {v['core_gained']}), "
                  f"extra {stats.get('extra', '-')}, emptied units {stats.get('emptied', '-')}, "
                  + (f"gate ARI {v['gate_ari']:.3f}, " if "gate_ari" in v else "") + f"{secs:.0f} s", flush=True)
            del ctx
        print(f"draw {s} k-means: ARI per level {np.round(draw['kmeans']['ari'], 3).tolist()}", flush=True)
        res["draws"].append(draw)

    print("\nMean over draws, ARI per level (1 top, 2 Conservative, 3 Balanced, 4 Liberal):")
    for name in ("A", "A9", "B", "C", "kmeans"):
        m = np.mean([d[name]["ari"] for d in res["draws"]], axis=0)
        mv = np.mean([d[name]["moved"] for d in res["draws"]], axis=0)
        print(f"  {name:6s} ARI {np.round(m, 3).tolist()}  moved {np.round(mv, 3).tolist()}")
    print(f"  seed 1 ARI {np.round(res['seed1']['ari'], 3).tolist()}  moved {np.round(res['seed1']['moved'], 3).tolist()}")
    print(f"  gate check (Balanced plan, A): {np.round([d['A']['gate_ari'] for d in res['draws']], 3).tolist()}")
    for name in ("A", "C"):
        print(f"\nExample, draw 0, {name}: the full run's three largest Balanced folders")
        for e in res["draws"][0][name]["example"]:
            print(f"  {e['folder']!r} ({e['size']} notes, {e['shared']} kept; most common group {e['gold_top']}) "
                  f"-> {e['went_to']}")
    peak = peak_rss()
    res["wall_s"] = round(time.perf_counter() - t_all)
    res["peak_gb"] = round(peak / 2**30, 2) if peak else None
    print(f"\nwall {res['wall_s']} s, peak memory {res['peak_gb']} GB")
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    try:
        main()
    except MemoryLow as e:  # same contract as `corpus eval`: exit code 3 means free some RAM and rerun
        print(e, file=sys.stderr)
        sys.exit(3)
