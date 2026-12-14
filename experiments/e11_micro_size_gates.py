"""E11: the full stage-0 gate suite with bigger micro-clusters.

E4 found micro-clusters of 8+ notes scored higher AMI on DBpedia than today's 4. This runs the same
`evaluate` the CLI runs (same levels, same matched gold), changing only Prefs.micro_size. Size 4 is the
committed eval/results. The organizer default is not changed.

Run: python experiments/e11_micro_size_gates.py OUT_DIR [sizes...]   (default sizes 8 16 32)
"""
import json, sys, time
from pathlib import Path

from corpus.eval import datasets as ds
from corpus.eval.run import evaluate
from corpus.memory import guard, peak_rss
from corpus.organize import Levels, Prefs, get_embedder

try:  # keep the machine usable while this runs
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
sizes = [int(s) for s in sys.argv[2:]] or [8, 16, 32]

ng = ds.newsgroups(); n = len(ng)
ng_lv = Levels(level2=max(4, n // 20), level3=max(3, n // 60), level4=max(2, n // 180), top_fraction=1 / 7, max_size=10**9)
db = ds.dbpedia(n=5000, seed=0); n = len(db)
db_lv = Levels(level2=max(4, n // 70), level3=max(3, n // 219), level4=max(2, n // 600), top_fraction=1 / 9, max_size=10**9)
runs = [
    ("dbpedia", "DBpedia Classes", db, db_lv, [("top", "l1"), ("conservative", "l2"), ("balanced", "l3")]),
    ("20ng", "20 Newsgroups", ng, ng_lv, [("top", "coarse"), ("conservative", "fine")]),
]
t_all = time.perf_counter()
for m in sizes:
    for key, name, docs, lv, matched in runs:
        guard("e11")
        emb = get_embedder("bge-small", cache=ds.CACHE / "embeddings" / f"{key}-bge-small.npz")
        t0 = time.perf_counter()
        rep = evaluate(f"{name} (micro_size {m})", docs, emb, matched, levels=lv, prefs=Prefs(micro_size=m), seed=0)
        secs = time.perf_counter() - t0
        (out / f"{key}-micro{m}.md").write_text(rep.markdown(), encoding="utf-8")
        (out / f"{key}-micro{m}.json").write_text(json.dumps(rep.details, indent=1, default=str), encoding="utf-8")
        print(f"\n## {key} micro_size {m}: {'all gates pass' if rep.passed else 'some gates fail'}, {secs:.0f} s", flush=True)
        for g in rep.gates:
            if any(w in g.name for w in ("Quality", "Robustness", "Seed", "Speed", "Nesting", "Monotonic", "_Unsorted", "blend")):
                res = ("info" if g.info else ("PASS" if g.passed else "FAIL"))
                print(f"  {res:5s} {g.name[:60]:60s} {g.value}", flush=True)
peak = peak_rss()
print(f"\nwall {time.perf_counter() - t_all:.0f} s" + (f", peak memory {peak / 2**30:.2f} GB" if peak else ""))
