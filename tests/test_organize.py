"""Organizer behaviour on the committed synthetic corpus. Uses the hashing embedder: no downloads."""

import builtins
import random
from dataclasses import replace

import numpy as np
import pytest

from corpus.eval.datasets import synthetic
from corpus.eval.metrics import is_special, leaf_assignment, moved_share, nesting_violations, topic_leaf_count
from corpus.organize import HashingEmbedder, Plan, Prefs, organize, organize_presets
from corpus.organize.core import JOURNAL_ID, UNSORTED_ID, _Context
from corpus.organize.naming import MAX_NAME

EMB = HashingEmbedder()


@pytest.fixture(scope="module")
def docs():
    return synthetic(docs_per_fine=25, n_daily=12, n_dups=8, seed=3)


@pytest.fixture(scope="module")
def plans(docs):
    return organize_presets(docs, Prefs(), embed=EMB)


def test_presets_nest_and_grow(plans):
    assert nesting_violations(plans["balanced"], plans["conservative"]) == 0
    assert nesting_violations(plans["liberal"], plans["balanced"]) == 0
    c, b, l = (topic_leaf_count(plans[g]) for g in ("conservative", "balanced", "liberal"))
    assert c < b < l


def test_deterministic_under_shuffle(docs, plans):
    shuffled = list(docs)
    random.Random(1).shuffle(shuffled)
    again = organize_presets(shuffled, Prefs(), embed=EMB)
    for g in plans:
        assert again[g].to_json() == plans[g].to_json()


def test_plan_json_roundtrip(plans):
    p = plans["balanced"]
    assert Plan.from_json(p.to_json()).to_json() == p.to_json()


def test_every_document_has_exactly_one_home(docs, plans):
    for plan in plans.values():
        homes = [m.doc_id for m in plan.members if m.role == "home"]
        assert sorted(homes) == sorted(d.id for d in docs)
        ids = {f.id for f in plan.folders}
        assert all(m.folder_id in ids for m in plan.members)


def test_daily_notes_go_to_journal_by_year(docs, plans):
    homes = plans["balanced"].homes()
    for d in docs:
        if d.labels.get("kind") == "daily":
            assert homes[d.id] == f"{JOURNAL_ID}_{d.date[:4]}"


def test_daily_note_sections_are_linked_to_topic_folders(docs, plans):
    links = [m for m in plans["balanced"].members if m.role == "link"]
    daily = {d.id for d in docs if d.labels.get("kind") == "daily"}
    assert sum(1 for m in links if m.doc_id in daily) >= len(daily) * 2


def test_duplicates_live_with_their_canonical_copy(docs, plans):
    homes = plans["liberal"].homes()
    for d in docs:
        if d.dup_of:
            assert homes[d.id] == homes[d.dup_of]


def test_empty_and_outlier_documents(docs, plans):
    homes = plans["balanced"].homes()
    by_kind = {}
    for d in docs:
        by_kind.setdefault(d.labels.get("kind"), []).append(d.id)
    assert all(homes[i] == UNSORTED_ID for i in by_kind["empty"])
    # A document with no body but an informative title is placed by its title.
    assert all(not is_special(homes[i]) for i in by_kind["empty-titled"])
    outliers_unsorted = sum(homes[i] == UNSORTED_ID for i in by_kind["outlier"])
    assert outliers_unsorted >= len(by_kind["outlier"]) - 1


def test_folder_names_are_short_legal_and_unique(plans):
    for plan in plans.values():
        siblings = {}
        for f in plan.folders:
            assert 0 < len(f.name) <= MAX_NAME
            assert not any(ch in f.name for ch in '<>:"/\\|?*')
            siblings.setdefault(f.parent, []).append(f.name.lower())
        for names in siblings.values():
            assert len(names) == len(set(names))


def test_leaf_folders_respect_size_bounds(plans):
    p = Prefs().levels
    for plan in plans.values():
        sizes = {}
        for f in plan.homes().values():
            if not is_special(f):
                sizes[f] = sizes.get(f, 0) + 1
        assert max(sizes.values()) <= p.max_size
        assert min(sizes.values()) >= p.min_size


def test_keep_fixes_top_level_folders(docs):
    plan = organize(docs, Prefs(departure="keep", granularity="liberal"), embed=EMB)
    top = leaf_assignment(plan, level=1)
    by_id = {d.id: d for d in docs}
    names = {f.id: f for f in plan.folders}
    for doc_id, top_id in top.items():
        f = names[top_id]
        src_top = by_id[doc_id].folder.split("/")[0]
        if f.name_source == "source-folder":
            assert f.name == src_top
        else:  # files at the source root are organized among themselves
            assert src_top == ""


def test_full_folder_pull_makes_every_source_folder_a_subtree(docs):
    ctx = _Context(docs, Prefs(departure="rebuild", folder_weight=1.0), EMB)
    (_, tree), = ctx.trees
    clades = set()
    for node in range(len(tree.size)):
        clades.add(frozenset(tree.docs(node).tolist()))
    for f in {ctx.docs[i].folder for i in ctx.core}:
        members = frozenset(int(i) for i in ctx.core if ctx.docs[i].folder == f)
        assert members in clades, f"folder {f!r} is not a subtree"


def test_pins_are_honoured(docs, plans):
    base = plans["balanced"]
    leaves = sorted({f for f in base.homes().values() if not is_special(f)})
    homes = base.homes()
    movers = [d.id for d in docs if homes[d.id] == leaves[0]][:3]
    pins = {d: leaves[-1] for d in movers}
    plan = organize(docs, Prefs(replan=True), prior=base, pins=pins, embed=EMB)
    new_homes = plan.homes()
    assert all(new_homes[d] == leaves[-1] for d in movers)
    assert plan.meta["orphaned_pins"] == []


def test_incremental_run_keeps_existing_files_in_place(docs):
    old = [d for d in docs if int(d.id[1:]) % 10 != 0]
    p0 = organize(old, Prefs(), embed=EMB)
    p1 = organize(docs, Prefs(), prior=p0, embed=EMB)
    assert moved_share(p0, p1) == 0.0
    homes = p1.homes()
    assert set(homes) == {d.id for d in docs}
    new = [d for d in docs if d.id not in p0.homes()]
    placed = sum(not is_special(homes[d.id]) for d in new if "fine" in d.labels)
    assert placed >= 0.8 * sum("fine" in d.labels for d in new)


def test_replan_keeps_folder_ids_and_names(docs, plans):
    base = plans["balanced"]
    again = organize(docs, Prefs(replan=True), prior=base, embed=EMB)
    assert {f.id for f in again.folders} == {f.id for f in base.folders}
    assert moved_share(base, again) == 0.0


def test_organize_does_no_file_io(docs, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("organize() must not open files")

    monkeypatch.setattr(builtins, "open", forbidden)
    organize(docs[:120], Prefs(), embed=EMB)


def test_large_corpus_uses_micro_clusters_and_stays_nested():
    rng = np.random.default_rng(0)
    from corpus.organize.types import DocFeatures, Section

    centers = rng.normal(size=(30, 16))
    big = []
    for i in range(5000):
        c = i % 30
        words = " ".join(f"w{c}x{int(abs(v) * 10) % 40}" for v in rng.normal(size=40))
        big.append(DocFeatures(id=f"b{i:05d}", title=f"topic {c} note", sections=[Section(words)]))
    plans = organize_presets(big, replace(Prefs(), direct_limit=2000), embed=EMB)
    assert nesting_violations(plans["liberal"], plans["balanced"]) == 0
    assert nesting_violations(plans["balanced"], plans["conservative"]) == 0


def test_title_only_notes_nest_across_presets(docs):
    # Notes with an empty body but an informative title are placed after clustering. They must still
    # nest: Liberal inside Balanced inside Conservative (20NG had 115 violations before this was fixed).
    from corpus.organize.types import DocFeatures

    # Titles that mix two topics from different areas, like vague real subject lines: the nearest
    # coarse folder and the nearest fine folder can then disagree, which is what broke nesting.
    topical = [d for d in docs if "fine" in d.labels and d.title[:1].islower()]
    by_area: dict[str, list] = {}
    for d in topical:
        by_area.setdefault(d.labels["coarse"], []).append(d)
    areas = sorted(by_area)
    extra = []
    for k in range(40):
        a, b = by_area[areas[k % len(areas)]], by_area[areas[(k + 1) % len(areas)]]
        title = a[k % len(a)].title + " " + b[(3 * k) % len(b)].title
        extra.append(DocFeatures(id=f"t{k:03d}", title=title, sections=[], folder=""))
    plans = organize_presets(docs + extra, Prefs(), embed=EMB)
    homes = plans["liberal"].homes()
    assert sum(not is_special(homes[d.id]) for d in extra) >= 30  # most are placed, not unsorted
    assert nesting_violations(plans["liberal"], plans["balanced"]) == 0
    assert nesting_violations(plans["balanced"], plans["conservative"]) == 0
