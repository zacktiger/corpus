"""Stage-0 evaluation: run every organizer gate on one dataset and report pass/fail.

Gates and thresholds come from docs/product-design.md section 9. Thresholds were fixed before the
first run and are not tuned to pass.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from ..organize.core import organize, organize_presets
from ..organize.embed import Embedder
from ..organize.naming import MAX_NAME
from ..organize.titles import doc_vectors
from ..organize.types import PRESETS, DocFeatures, Levels, Prefs
from .datasets import corrupt_titles
from .metrics import (
    is_special,
    leaf_assignment,
    moved_share,
    nesting_violations,
    scores,
    topic_leaf_count,
)


@dataclass
class Gate:
    name: str
    passed: bool
    value: str
    threshold: str
    info: bool = False  # reported, not gated: it never fails the run


@dataclass
class Report:
    dataset: str
    n_docs: int
    embedder: str
    gates: list[Gate] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def add(self, name: str, passed: bool, value, threshold: str, info: bool = False) -> None:
        self.gates.append(Gate(name, bool(passed), str(value), threshold, info))

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.gates if not g.info)

    def markdown(self) -> str:
        lines = [f"### {self.dataset}  ({self.n_docs} documents, embedder `{self.embedder}`)", "",
                 "| Gate | Result | Value | Threshold |", "|---|---|---|---|"]
        for g in self.gates:
            if g.info:  # reported only; does not fail the run
                result = "info (meets)" if g.passed else "info (misses)"
            else:
                result = "PASS" if g.passed else "**FAIL**"
            lines.append(f"| {g.name} | {result} | {g.value} | {g.threshold} |")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps({"dataset": self.dataset, "n_docs": self.n_docs, "embedder": self.embedder,
                           "passed": self.passed, "gates": [g.__dict__ for g in self.gates],
                           "details": self.details}, indent=1, default=float)


KMEANS_SEEDS = 10


def _kmeans_scores(docs, vecs, idx_of, assign: dict[str, str], gold_key: str, seed: int = 0) -> tuple[dict, dict, dict]:
    """Our scores, and k-means scores on the same documents and vectors.

    The bar is k-means at the gold k (the number of reference categories among the scored documents),
    not at our k. Owner decision 2026-12-17 (experiments.md E15): compared at our own k, a method could
    pass by choosing a folder count where k-means does badly. k-means at our k is still returned, as info.

    k-means alone varies a lot with its seed (on the synthetic set, AMI 0.923-0.956 over 10 seeds;
    experiments.md E9), so each baseline is the mean over KMEANS_SEEDS seeds, not a single draw.
    Each k-means dict holds the mean of every score plus the AMI range across seeds.
    """
    ids = [d for d in assign if d in idx_of]
    gold = [docs[idx_of[d]].labels[gold_key] for d in ids]
    ours = scores([assign[d] for d in ids], gold)
    x = vecs[[idx_of[d] for d in ids]]

    def baseline(k: int) -> dict:
        runs = [scores(list(KMeans(n_clusters=k, n_init=3, random_state=seed + s).fit_predict(x)), gold)
                for s in range(KMEANS_SEEDS)]
        km = {key: float(np.mean([r[key] for r in runs])) for key in runs[0]}
        km["ami_min"] = min(r["ami"] for r in runs)
        km["ami_max"] = max(r["ami"] for r in runs)
        km["seeds"] = KMEANS_SEEDS
        km["k"] = k
        return km

    at_gold = baseline(max(2, len(set(gold))))
    k_ours = max(2, len(set(assign[d] for d in ids)))
    at_ours = at_gold if k_ours == at_gold["k"] else baseline(k_ours)
    return ours, at_gold, at_ours


ROBUSTNESS_DRAWS = 3


def robustness_k(n_docs: int, levels: Levels) -> int:
    """The k-means k for the robustness gate: the folder count the Balanced level aims for
    (documents / level-3 target size). Fixed by the settings, so it doesn't move with our own folder
    count (owner decision 2026-12-17, experiments.md E15)."""
    return max(2, round(n_docs / max(levels.level3, 1)))


def _robustness(docs, base: Prefs, embed, full_plan, seed: int = 0) -> tuple[list[float], list[float]]:
    """ARI between the plan on all documents and the plan on a random 90%, on the documents they share.

    Returns one value per draw for the organizer (balanced preset) and for flat k-means with the same
    drops, at robustness_k(). This is the stability a user feels: how much the rest moves when notes
    come or go.
    """
    from sklearn.metrics import adjusted_rand_score

    full = leaf_assignment(full_plan)
    k = robustness_k(len(docs), base.levels)
    ordered = sorted(docs, key=lambda d: d.id)

    def kmeans_labels(subset):
        v, _, _ = doc_vectors(subset, embed, base.title_mode, base.title_weight)
        keep = [i for i, d in enumerate(subset) if d.id in full]  # same documents the organizer clusters
        lab = KMeans(n_clusters=min(k, len(keep)), n_init=3, random_state=seed).fit_predict(v[keep])
        return {subset[i].id: int(c) for i, c in zip(keep, lab)}

    km_full = kmeans_labels(ordered)
    ours, km = [], []
    for s in range(ROBUSTNESS_DRAWS):
        kept = set(random.Random(seed + 100 + s).sample([d.id for d in docs], int(0.9 * len(docs))))
        sub = [d for d in ordered if d.id in kept]
        part = leaf_assignment(organize(sub, replace(base, granularity="balanced"), embed=embed))
        common = sorted(set(full) & set(part))
        ours.append(float(adjusted_rand_score([full[d] for d in common], [part[d] for d in common])))
        km_sub = kmeans_labels(sub)
        common = sorted(set(km_full) & set(km_sub))
        km.append(float(adjusted_rand_score([km_full[d] for d in common], [km_sub[d] for d in common])))
    return ours, km


def _section_placement(docs: list[DocFeatures], plan) -> tuple[float, int]:
    """Share of labelled daily-note sections linked to a folder whose majority label matches."""
    homes = plan.homes()
    by_id = {d.id: d for d in docs}
    majority: dict[str, str] = {}
    groups: dict[str, list[str]] = {}
    for d, f in homes.items():
        lab = by_id[d].labels.get("fine")
        if lab and not is_special(f):
            groups.setdefault(f, []).append(lab)
    for f, labs in groups.items():
        majority[f] = Counter(labs).most_common(1)[0][0]
    links = {(m.doc_id, m.section): m.folder_id for m in plan.members if m.role == "link"}
    total = ok = 0
    for d in docs:
        if d.labels.get("kind") != "daily":
            continue
        for s_idx, s in enumerate(d.sections):
            if not s.label:
                continue
            total += 1
            f = links.get((d.id, s_idx))
            ok += int(f is not None and majority.get(f) == s.label)
    return (ok / total if total else 1.0), total


def evaluate(
    name: str,
    docs: list[DocFeatures],
    embed: Embedder,
    matched: list[tuple[str, str]],
    levels: Levels | None = None,
    prefs: Prefs | None = None,
    title_sample: int | None = 6000,
    seed: int = 0,
    gate_quality: bool = True,
) -> Report:
    """`matched` pairs a plan level with a gold label key, e.g. [("top", "coarse"), ("conservative", "fine")].
    "top" means level-1 folders; a preset name means that preset's leaf folders."""
    from ..memory import guard

    base = prefs or Prefs()
    if levels is not None:
        base = replace(base, levels=levels)
    rep = Report(name, len(docs), getattr(embed, "name", "?"))

    # Warm the embedding cache, then time the organizer itself.
    organize_presets(docs, base, embed=embed)
    t0 = time.perf_counter()
    plans = organize_presets(docs, base, embed=embed)
    secs = time.perf_counter() - t0
    per10k = secs * 10_000 / max(len(docs), 1)
    rep.add("Speed: all three presets, per 10k documents (cached vectors)", per10k < 120, f"{per10k:.1f} s",
            "< 120 s")

    guard("evaluation")
    # Structure: nesting and monotonic folder counts.
    counts = {g: topic_leaf_count(plans[g]) for g in PRESETS}
    nest = nesting_violations(plans["balanced"], plans["conservative"]) + nesting_violations(
        plans["liberal"], plans["balanced"])
    rep.add("Nesting: finer folders sit inside one coarser folder", nest == 0, f"{nest} violations", "0")
    mono = counts["conservative"] < counts["balanced"] < counts["liberal"]
    rep.add("Monotonic: folder count C < B < L", mono,
            f"{counts['conservative']} < {counts['balanced']} < {counts['liberal']}", "strict")
    sizes = {}
    for g in PRESETS:
        c = Counter(f for f in plans[g].homes().values() if not is_special(f))
        v = sorted(c.values())
        sizes[g] = {"leaves": len(v), "median": float(np.median(v)) if v else 0, "max": max(v) if v else 0}
    rep.details["leaf_sizes"] = sizes

    # Names.
    bad = []
    for g in PRESETS:
        sib: dict = {}
        for f in plans[g].folders:
            sib.setdefault(f.parent, []).append(f.name.lower())
            if len(f.name) > MAX_NAME or any(ch in f.name for ch in '<>:"/\\|?*'):
                bad.append(f.name)
        bad += [n for names in sib.values() for n, c in Counter(names).items() if c > 1]
    rep.add("Folder names: <= 40 chars, legal, unique among siblings", not bad, f"{len(bad)} bad", "0")

    unsorted = sum(1 for f in plans["balanced"].homes().values() if f == "f_unsorted") / max(len(docs), 1)
    rep.add("_Unsorted share", unsorted <= 0.10, f"{unsorted:.1%}", "<= 10%")

    guard("evaluation")
    # Determinism: same input in another order gives a byte-identical plan.
    shuffled = list(docs)
    random.Random(seed + 7).shuffle(shuffled)
    again = organize_presets(shuffled, base, embed=embed)
    same = all(again[g].to_json() == plans[g].to_json() for g in PRESETS)
    rep.add("Deterministic: shuffled input gives byte-identical plans", same, same, "True")

    guard("evaluation")
    # Seed stability.
    other = organize(docs, replace(base, seed=seed + 1, granularity="balanced"), embed=embed)
    a, b = leaf_assignment(plans["balanced"]), leaf_assignment(other)
    common = sorted(set(a) & set(b))
    from sklearn.metrics import adjusted_rand_score

    ari = adjusted_rand_score([a[d] for d in common], [b[d] for d in common]) if common else 1.0
    # Reported, not gated (owner decision 2026-12-14, experiments.md E4): flat k-means itself only
    # reaches 0.38-0.53 across seeds on DBpedia/20NG, and a build with no randomness scores 1.0 without
    # being robust. Robustness below is the gate.
    rep.add("Seed stability (ARI, balanced, seeds 0 vs 1)", ari >= 0.9, f"{ari:.3f}", ">= 0.9 (reported only)",
            info=True)

    guard("evaluation")
    # Robustness: drop 10% of documents, rebuild, and compare on the documents both plans share.
    # Same drops for flat k-means at the folder count Balanced aims for; we must be at least as robust.
    ours_r, km_r = _robustness(docs, base, embed, plans["balanced"], seed)
    k_rob = robustness_k(len(docs), base.levels)
    rep.details["robustness"] = {"ours": ours_r, "kmeans": km_r, "kmeans_k": k_rob,
                                 "ours_k": topic_leaf_count(plans["balanced"])}
    rep.add(f"Robustness: drop 10% of documents, ARI on the rest (balanced, mean of {len(ours_r)} draws)",
            np.mean(ours_r) >= np.mean(km_r),
            f"{np.mean(ours_r):.3f} (k={topic_leaf_count(plans['balanced'])}) vs k-means {np.mean(km_r):.3f} (k={k_rob})",
            ">= flat k-means at the Balanced target k")

    guard("evaluation")
    # Churn: add 10% new documents to an applied plan.
    rng = random.Random(seed)
    held = set(rng.sample([d.id for d in docs], max(1, len(docs) // 10)))
    old_docs = [d for d in docs if d.id not in held]
    p0 = organize(old_docs, replace(base, granularity="balanced"), embed=embed)
    p1 = organize(docs, replace(base, granularity="balanced"), prior=p0, embed=embed)
    churn = moved_share(p0, p1)
    rep.add("Churn: +10% new files (incremental) moves existing files", churn <= 0.05, f"{churn:.1%}", "<= 5%")
    p2 = organize(docs, replace(base, granularity="balanced", replan=True), prior=p0, embed=embed)
    rep.details["replan_moved_share"] = moved_share(p0, p2)

    # Departure = blend must re-home misfiled documents and keep correctly filed ones.
    if any(d.folder for d in docs) and matched[0][1] in docs[0].labels:
        key = matched[0][1]
        top = leaf_assignment(plans["balanced"], level=1)
        lab = {d.id: d.labels.get(key) for d in docs}
        folder_major = {}
        for f in {d.folder for d in docs}:
            c = Counter(lab[d.id] for d in docs if d.folder == f and lab[d.id] is not None)
            if c:
                folder_major[f] = c.most_common(1)[0][0]
        top_major = {f: Counter(lab[d] for d in top if top[d] == f and lab[d]).most_common(1)[0][0]
                     for f in set(top.values())}
        ids = [d.id for d in docs if d.id in top and lab[d.id] is not None]
        stray = [i for i in ids if folder_major.get(next(x.folder for x in docs if x.id == i)) != lab[i]]
        loyal = [i for i in ids if i not in set(stray)]
        re = sum(top_major[top[i]] == lab[i] for i in stray) / max(len(stray), 1)
        kept = sum(top_major[top[i]] == lab[i] for i in loyal) / max(len(loyal), 1)
        if base.departure == "blend":
            rep.add("Blend re-homes misfiled documents", re >= 0.9, f"{re:.0%} of {len(stray)}", ">= 90%")
            rep.add("Blend keeps correctly filed documents", kept >= 0.95, f"{kept:.0%} of {len(loyal)}", ">= 95%")

    # Quality at matched levels, against k-means with the same k on the same vectors. k-means sees
    # only content, so the comparison uses departure = rebuild (no pull from existing folders).
    if base.departure != "rebuild" and any(d.folder for d in docs):
        plans = organize_presets(docs, replace(base, departure="rebuild"), embed=embed)
    vecs, _, _ = doc_vectors(sorted(docs, key=lambda d: d.id), embed, base.title_mode, base.title_weight)
    sorted_docs = sorted(docs, key=lambda d: d.id)
    idx_of = {d.id: i for i, d in enumerate(sorted_docs)}
    quality = {}
    for level, key in matched:
        plan = plans["conservative" if level == "top" else level]
        assign = leaf_assignment(plan, level=1 if level == "top" else None)
        assign = {d: f for d, f in assign.items() if key in sorted_docs[idx_of[d]].labels}
        ours, km, km_ours_k = _kmeans_scores(sorted_docs, vecs, idx_of, assign, key, seed)
        quality[f"{level}~{key}"] = {"ours": ours, "kmeans": km, "kmeans_at_our_k": km_ours_k}
        rep.add(f"Quality {level} vs gold '{key}': AMI (our k={ours['k_pred']}) vs k-means mean of {km['seeds']} "
                f"seeds at gold k={km['k']}",
                ours["ami"] >= km["ami"],
                f"{ours['ami']:.3f} vs {km['ami']:.3f} (k-means range {km['ami_min']:.3f}-{km['ami_max']:.3f})",
                ">= k-means mean at gold k" if gate_quality else
                ">= k-means mean at gold k (reported only: design section 9 gates quality on 20NG and DBpedia)",
                info=not gate_quality)
    rep.details["quality"] = quality

    # Section placement for multi-topic daily notes (only datasets that have them).
    if any(d.labels.get("kind") == "daily" for d in docs):
        share, total = _section_placement(docs, plans["balanced"])
        rep.add("Daily-note sections linked to the right folder", share >= 0.8, f"{share:.1%} of {total}", ">= 80%")

    guard("evaluation")
    # Title vs body: on a sample, with 30% junk titles vs clean.
    fine_level, fine_key = matched[-1]
    sample = docs if not title_sample or len(docs) <= title_sample else \
        random.Random(seed).sample(docs, title_sample)
    junk = corrupt_titles(sample, 0.3, seed)
    title_res = {}
    for mode in ("blend", "concat", "gated_concat", "body"):
        row = {}
        for label, data in (("clean", sample), ("junk", junk)):
            pl = organize(data, replace(base, title_mode=mode, granularity=fine_level if fine_level != "top"
                                        else "conservative"), embed=embed)
            asg = leaf_assignment(pl, level=1 if fine_level == "top" else None)
            ids = [d.id for d in data if d.id in asg and fine_key in d.labels]
            lab = {d.id: d.labels.get(fine_key) for d in data}
            row[label] = scores([asg[i] for i in ids], [lab[i] for i in ids])
        title_res[mode] = row
    rep.details["title_modes"] = title_res
    default = base.title_mode
    drop = title_res[default]["clean"]["pair_f1"] - title_res[default]["junk"]["pair_f1"]
    rep.add(f"Junk-title robustness ({default}): pair-F1 lost with 30% junk titles", drop <= 0.03,
            f"{drop * 100:.1f} pts", "<= 3 pts")
    # Titles must not hurt: the default title mode is at least as good as ignoring titles.
    if default != "body":
        d, bo = title_res[default]["junk"]["pair_f1"], title_res["body"]["junk"]["pair_f1"]
        rep.add(f"Titles help: {default} >= body-only (pair-F1, 30% junk)", d >= bo - 0.005,
                f"{d:.3f} vs {bo:.3f}", ">= body-only (0.5 pt tolerance)")
    rep.add("Title modes, AMI clean / 30% junk", True,
            "; ".join(f"{m} {r['clean']['ami']:.3f}/{r['junk']['ami']:.3f}" for m, r in title_res.items()),
            "reported only", info=True)
    return rep


def save(report: Report, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = report.dataset.lower().replace(" ", "-")
    (out / f"{slug}.json").write_text(report.to_json(), encoding="utf-8")
    (out / f"{slug}.md").write_text(report.markdown() + "\n", encoding="utf-8")
