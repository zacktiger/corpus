"""Command line: `corpus organize` (run the organizer on a features file) and `corpus eval organize`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .eval.datasets import CACHE


def _load_items(path: str):
    from .organize.types import DocFeatures

    with open(path, encoding="utf-8") as f:
        return [DocFeatures.from_dict(json.loads(line)) for line in f if line.strip()]


def cmd_organize(args) -> int:
    from .organize import Plan, Prefs, get_embedder, organize, organize_presets

    items = _load_items(args.items)
    emb = get_embedder(args.embedder, cache=args.cache)
    prefs = Prefs(granularity=args.preset, departure=args.departure, replan=args.replan, seed=args.seed)
    prior = Plan.from_json(Path(args.prior).read_text(encoding="utf-8")) if args.prior else None
    pins = json.loads(Path(args.pins).read_text(encoding="utf-8")) if args.pins else None
    out = Path(args.out)
    if args.all_presets:
        plans = organize_presets(items, prefs, prior=prior, pins=pins, embed=emb)
        out.mkdir(parents=True, exist_ok=True)
        for g, plan in plans.items():
            (out / f"plan-{g}.json").write_text(plan.to_json(), encoding="utf-8")
        print(f"wrote {len(plans)} plans to {out}")
    else:
        plan = organize(items, prefs, prior=prior, pins=pins, embed=emb)
        out.write_text(plan.to_json(), encoding="utf-8")
        print(f"wrote {out}: {len(plan.folders)} folders, {len(plan.homes())} documents")
    if hasattr(emb, "save"):
        emb.save()
    return 0


def cmd_eval(args) -> int:
    from .eval import datasets as ds
    from .eval.run import evaluate, save
    from .organize import Levels, get_embedder

    from .memory import MemoryLow, describe, guard, peak_rss

    print(describe(), flush=True)
    try:
        guard("startup")
    except MemoryLow as e:
        print(e, file=sys.stderr)
        return 3
    cache = CACHE / "embeddings" / f"{args.dataset}-{args.embedder}.npz"
    emb = get_embedder(args.embedder, cache=None if args.embedder == "hashing" else cache, progress=True)
    try:
        return _run_eval(args, emb, ds, evaluate, save, Levels, peak_rss)
    except MemoryLow as e:
        print(e, file=sys.stderr)
        return 3


def _run_eval(args, emb, ds, evaluate, save, Levels, peak_rss) -> int:
    if args.dataset == "synthetic":
        docs = ds.synthetic(seed=args.seed)
        # Quality vs k-means is gated on 20NG and DBpedia only (design §9). The synthetic set tests the
        # plumbing (nesting, determinism, daily notes, junk titles); it rewards methods that fail on real
        # text (experiments.md E9), so its quality rows are reported, not gated.
        rep = evaluate("Synthetic", docs, emb, [("top", "coarse"), ("balanced", "fine")], seed=args.seed,
                       gate_quality=False)
    elif args.dataset == "20ng":
        docs = ds.newsgroups(limit=args.limit)
        n = len(docs)
        # Calibrate level sizes to the gold hierarchy: ~7 top folders (prefixes), ~20 leaves (groups).
        lv = Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180),
                    top_fraction=1 / 7, max_size=10**9)
        rep = evaluate("20 Newsgroups", docs, emb, [("top", "coarse"), ("conservative", "fine")], levels=lv,
                       seed=args.seed)
    elif args.dataset == "dbpedia":
        docs = ds.dbpedia(n=args.limit or 5000, seed=args.seed)
        n = len(docs)
        # ~9 top folders (l1), ~70 conservative leaves (l2), ~219 balanced leaves (l3).
        lv = Levels(level2=max(4, n // 70), level3=max(3, n // 219), level4=max(2, n // 600),
                    top_fraction=1 / 9, max_size=10**9)
        rep = evaluate("DBpedia Classes", docs, emb,
                       [("top", "l1"), ("conservative", "l2"), ("balanced", "l3")], levels=lv, seed=args.seed)
    else:
        print(f"unknown dataset {args.dataset}", file=sys.stderr)
        return 2
    if hasattr(emb, "save"):
        emb.save()
    peak = peak_rss()
    if peak:
        rep.details["peak_memory_gb"] = round(peak / 2**30, 2)
    save(rep, args.out)
    print(rep.markdown())
    if peak:
        print(f"peak memory: {peak / 2**30:.2f} GB")
    return 0 if rep.passed else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="corpus")
    sub = ap.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("organize", help="plan folders for a JSONL file of document features")
    o.add_argument("items", help="JSONL, one DocFeatures object per line")
    o.add_argument("--preset", default="balanced", choices=["conservative", "balanced", "liberal"])
    o.add_argument("--departure", default="blend", choices=["keep", "blend", "rebuild"])
    o.add_argument("--all-presets", action="store_true", help="write one plan per preset into OUT (a directory)")
    o.add_argument("--prior", help="previous plan.json: keep existing placements, place new files")
    o.add_argument("--replan", action="store_true", help="with --prior: reorganize everything")
    o.add_argument("--pins", help="JSON object {doc_id: folder_id}")
    o.add_argument("--embedder", default="bge-small", choices=["bge-small", "hashing"])
    o.add_argument("--cache", help="embedding cache file (.npz)")
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("-o", "--out", default="plan.json")
    o.set_defaults(fn=cmd_organize)

    e = sub.add_parser("eval", help="run evaluation gates")
    e.add_argument("target", choices=["organize"])
    e.add_argument("--dataset", default="synthetic", choices=["synthetic", "20ng", "dbpedia"])
    e.add_argument("--embedder", default=None, choices=["bge-small", "hashing"])
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default="eval/results")
    e.set_defaults(fn=cmd_eval)

    args = ap.parse_args(argv)
    if args.cmd == "eval" and args.embedder is None:
        args.embedder = "hashing" if args.dataset == "synthetic" else "bge-small"
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
