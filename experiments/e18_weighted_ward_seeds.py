"""E18: do E17's weighted-Ward gains hold over organizer seeds 0-9?

For each seed and each tree builder (today's SciPy Ward, E17's V1 size-weighted Ward) this builds the
presets and scores AMI at the matched levels exactly as `evaluate` does, plus the robustness ARI with
the harness's three drop draws fixed at eval seed 0 (so the k-means bars don't move). The k-means bars
are read from eval/results; they don't depend on the organizer. Only the organizer seed varies.
The organizer default is not changed: V1 is swapped in for this script only.

Run: python experiments/e18_weighted_ward_seeds.py OUT_DIR [dbpedia] [20ng] [--seeds N]
"""
import json, random, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).parent))
import e17_tree_weighting as e17  # noqa: E402

import corpus.organize.core as core  # noqa: E402
from corpus.eval import datasets as ds  # noqa: E402
from corpus.eval.metrics import leaf_assignment, scores  # noqa: E402
from corpus.eval.run import ROBUSTNESS_DRAWS  # noqa: E402
from corpus.memory import MemoryLow, describe, guard, peak_rss  # noqa: E402
from corpus.organize import Prefs, get_embedder  # noqa: E402
from corpus.organize.core import organize, organize_presets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILDERS = {"today": e17.ORIG_BUILD, "V1": e17.VARIANTS["V1 weighted"]}
RESULTS = {"dbpedia": "dbpedia-classes", "20ng": "20-newsgroups"}


def bars(key: str) -> dict:
    d = json.loads((ROOT / "eval" / "results" / f"{RESULTS[key]}.json").read_text(encoding="utf-8"))
    out = {k: v["kmeans"]["ami"] for k, v in d["details"]["quality"].items()}
    out["robustness"] = float(np.mean(d["details"]["robustness"]["kmeans"]))
    out["_committed_ours"] = {k: v["ours"]["ami"] for k, v in d["details"]["quality"].items()}
    out["_committed_ours"]["robustness"] = d["details"]["robustness"]["ours"]
    return out


def one_run(docs, base: Prefs, emb, matched) -> dict:
    """Quality and robustness for one organizer seed, scored as in eval.run.evaluate (eval seed 0)."""
    plans = organize_presets(docs, base, embed=emb)
    qplans = plans
    if base.departure != "rebuild" and any(d.folder for d in docs):
        qplans = organize_presets(docs, replace(base, departure="rebuild"), embed=emb)
    sorted_docs = sorted(docs, key=lambda d: d.id)
    idx_of = {d.id: i for i, d in enumerate(sorted_docs)}
    row = {}
    for level, key in matched:
        plan = qplans["conservative" if level == "top" else level]
        assign = leaf_assignment(plan, level=1 if level == "top" else None)
        ids = [d for d in assign if d in idx_of and key in sorted_docs[idx_of[d]].labels]
        row[f"{level}~{key}"] = scores([assign[d] for d in ids], [sorted_docs[idx_of[d]].labels[key] for d in ids])["ami"]
    full = leaf_assignment(plans["balanced"])
    ordered = sorted(docs, key=lambda d: d.id)
    rob = []
    for s in range(ROBUSTNESS_DRAWS):
        kept = set(random.Random(0 + 100 + s).sample([d.id for d in docs], int(0.9 * len(docs))))
        sub = [d for d in ordered if d.id in kept]
        part = leaf_assignment(organize(sub, replace(base, granularity="balanced"), embed=emb))
        common = sorted(set(full) & set(part))
        rob.append(float(adjusted_rand_score([full[d] for d in common], [part[d] for d in common])))
    row["robustness"] = float(np.mean(rob))
    row["robustness_draws"] = rob
    row["balanced_k"] = len(set(full.values()))
    return row


def summarize(key, res, bar):
    print(f"\n### {key}: mean [min, max] over seeds; wins = seeds where V1 > today; clears = seeds >= k-means bar")
    cols = [c for c in bar if not c.startswith("_")]
    seeds = sorted(set(res["today"]) & set(res["V1"]))
    summary = {}
    for c in cols:
        t = np.array([res["today"][s][c] for s in seeds]); v = np.array([res["V1"][s][c] for s in seeds])
        summary[c] = {"bar": round(bar[c], 4),
                      "today": [round(t.mean(), 4), round(t.min(), 4), round(t.max(), 4)],
                      "V1": [round(v.mean(), 4), round(v.min(), 4), round(v.max(), 4)],
                      "V1_wins": int((v > t).sum()), "seeds": len(seeds),
                      "today_clears": int((t >= bar[c]).sum()), "V1_clears": int((v >= bar[c]).sum())}
        s_ = summary[c]
        print(f"  {c:20s} bar {bar[c]:.3f} | today {t.mean():.3f} [{t.min():.3f},{t.max():.3f}] clears {s_['today_clears']}/{len(seeds)}"
              f" | V1 {v.mean():.3f} [{v.min():.3f},{v.max():.3f}] clears {s_['V1_clears']}/{len(seeds)} | V1 wins {s_['V1_wins']}/{len(seeds)}",
              flush=True)
    return summary


def main():
    args = sys.argv[1:]
    out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
    n_seeds = int(args[args.index("--seeds") + 1]) if "--seeds" in args else 10
    which = [a for a in args[1:] if a in ("dbpedia", "20ng")] or ["dbpedia", "20ng"]
    print(describe(), flush=True)
    e17.self_test()
    t_all = time.perf_counter()
    all_res = {}
    for key, name, docs, lv, matched, _ in e17.datasets(which):
        bar = bars(key)
        emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / f"{key}-bge-small.npz")
        base = Prefs(levels=lv)
        res = {"today": {}, "V1": {}, "timings_s": {}}
        all_res[key] = res
        for s in range(n_seeds):
            for vname, fn in BUILDERS.items():
                guard("e18")
                core.build_tree = fn
                t0 = time.perf_counter()
                try:
                    row = one_run(docs, replace(base, seed=s), emb, matched)
                finally:
                    core.build_tree = e17.ORIG_BUILD
                secs = time.perf_counter() - t0
                res[vname][s] = row
                res["timings_s"][f"{vname} seed {s}"] = round(secs, 1)
                print(f"[{key}] seed {s} {vname:5s} {secs:5.0f} s  " +
                      "  ".join(f"{k} {v:.4f}" for k, v in row.items() if isinstance(v, float)) +
                      f"  draws {[round(x, 4) for x in row['robustness_draws']]}  k {row['balanced_k']}", flush=True)
            if s == 0:
                c = bar["_committed_ours"]
                print(f"  check vs eval/results (today, seed 0): {({k: round(v, 4) for k, v in c.items() if k != 'robustness'})}"
                      f" robustness draws {[round(x, 4) for x in c['robustness']]}", flush=True)
            (out / "e18.json").write_text(json.dumps(all_res, indent=1, default=str), encoding="utf-8")
        res["summary"] = summarize(key, res, bar)
        (out / "e18.json").write_text(json.dumps(all_res, indent=1, default=str), encoding="utf-8")
    peak = peak_rss()
    print(f"\nwall {time.perf_counter() - t_all:.0f} s" + (f", peak memory {peak / 2**30:.2f} GB" if peak else ""))


if __name__ == "__main__":
    try:
        main()
    except MemoryLow as e:
        print(e, file=sys.stderr)
        sys.exit(3)
