"""E15: the full stage-0 gate suite with a size-target cut that doesn't count tiny parts.

Today `hierarchy.split_piece` undoes a piece's highest merges until it has k = ceil(size / target)
parts, then attaches parts under `min_size` notes to their nearest sibling. When the highest merges
only peel off single outlying notes, those parts count toward k, get attached back, and the big
remainder is never split (experiments.md E14: a 323-note parent asked for 15 parts and ended with 4,
one of them 302 notes).

The variant here changes one thing: it keeps undoing merges until k parts have at least `min_size`
notes, and never splits a part that is already below `min_size`. Everything after (the max-size loop,
attaching tiny parts) is unchanged. The organizer default is not changed: the function is swapped in
for this script only. Today's numbers are the committed eval/results.

Run: python experiments/e15_cut_ignores_tiny.py OUT_DIR [dbpedia] [20ng]
"""
import json, sys, time
from pathlib import Path

import numpy as np

import corpus.organize.hierarchy as hierarchy
from corpus.eval import datasets as ds
from corpus.eval.run import evaluate
from corpus.memory import MemoryLow, describe, guard, peak_rss
from corpus.organize import Levels, Prefs, get_embedder
from corpus.organize.hierarchy import Piece, _merge_tiny

try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

calls = {"pieces": 0, "extra_splits": 0}


def split_piece(tree, piece, target, min_size, max_size, vecs):
    """As hierarchy.split_piece, but parts under min_size don't count toward k and aren't split."""
    k = int(np.ceil(len(piece.docs) / max(target, 1)))
    if k <= 1 and len(piece.docs) <= max_size:
        return [piece]
    frontier = list(piece.nodes)
    splittable = lambda x: tree.children[x, 0] >= 0

    def split(x):
        frontier.remove(x)
        frontier.extend(int(c) for c in tree.children[x])

    calls["pieces"] += 1
    plain = 0  # splits today's rule would have made
    while len(frontier) < k:
        cand = [x for x in frontier if splittable(x)]
        if not cand:
            break
        split(max(cand, key=lambda n: (tree.height[n], tree.size[n], n)))
        plain += 1
    while sum(1 for x in frontier if tree.size[x] >= min_size) < k:
        cand = [x for x in frontier if splittable(x) and tree.size[x] >= min_size]
        if not cand:
            break
        split(max(cand, key=lambda n: (tree.height[n], tree.size[n], n)))
        calls["extra_splits"] += 1
    while True:
        cand = [x for x in frontier if splittable(x) and tree.size[x] > max_size]
        if not cand:
            break
        split(max(cand, key=lambda n: (tree.size[n], n)))

    frontier.sort()
    parts = [Piece([x], np.sort(tree.docs(x))) for x in frontier]
    out = _merge_tiny(parts, min_size, vecs)
    return out if len(out) > 1 else [piece]


def main():
    args = sys.argv[1:]
    out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
    which = args[1:] or ["dbpedia", "20ng"]
    print(describe(), flush=True)
    hierarchy.split_piece = split_piece  # cut_levels looks the name up in its own module

    runs = []
    if "dbpedia" in which:
        db = ds.dbpedia(n=5000, seed=0); n = len(db)
        lv = Levels(level2=max(4, n // 70), level3=max(3, n // 219), level4=max(2, n // 600), top_fraction=1 / 9,
                    max_size=10**9)
        runs.append(("dbpedia", "DBpedia Classes", db, lv, [("top", "l1"), ("conservative", "l2"), ("balanced", "l3")]))
    if "20ng" in which:
        ng = ds.newsgroups(); n = len(ng)
        lv = Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180), top_fraction=1 / 7,
                    max_size=10**9)
        runs.append(("20ng", "20 Newsgroups", ng, lv, [("top", "coarse"), ("conservative", "fine")]))

    t_all = time.perf_counter()
    for key, name, docs, lv, matched in runs:
        guard("e15")
        calls.update(pieces=0, extra_splits=0)
        emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / f"{key}-bge-small.npz")
        t0 = time.perf_counter()
        rep = evaluate(f"{name} (cut ignores tiny parts)", docs, emb, matched, levels=lv, prefs=Prefs(), seed=0)
        secs = time.perf_counter() - t0
        rep.details["e15_calls"] = dict(calls)
        rep.details["wall_s"] = round(secs)
        (out / f"{key}.md").write_text(rep.markdown(), encoding="utf-8")
        (out / f"{key}.json").write_text(rep.to_json(), encoding="utf-8")
        print(f"\n## {key}: {sum(not g.passed for g in rep.gates if not g.info)} gated failures, {secs:.0f} s, "
              f"pieces split {calls['pieces']}, extra splits {calls['extra_splits']}", flush=True)
        print(rep.markdown(), flush=True)
        print("leaf sizes:", rep.details.get("leaf_sizes"), flush=True)
    peak = peak_rss()
    print(f"\nwall {time.perf_counter() - t_all:.0f} s" + (f", peak memory {peak / 2**30:.2f} GB" if peak else ""))


if __name__ == "__main__":
    try:
        main()
    except MemoryLow as e:
        print(e, file=sys.stderr)
        sys.exit(3)
