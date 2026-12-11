"""Evaluation datasets with known hierarchies: a committed synthetic generator, 20 Newsgroups, DBpedia.

Public data is downloaded to ~/.cache/corpus/datasets on first use. Nothing here reads the user's files.
"""

from __future__ import annotations

import csv
import random
import re
import urllib.request
from pathlib import Path

from ..organize.types import DocFeatures, Section

CACHE = Path.home() / ".cache" / "corpus"
JUNK_TITLES = ["Untitled", "Untitled {n}", "Document{n}", "scan_{n:04d}", "New Note", "IMG_{n:04d}",
               "Notes", "Draft ({n})", "Copy of Document{n}"]


def junk_title(rng: random.Random) -> str:
    return rng.choice(JUNK_TITLES).format(n=rng.randint(1, 9999))


def corrupt_titles(docs: list[DocFeatures], share: float, seed: int = 0) -> list[DocFeatures]:
    """Replace `share` of titles with default names like 'Untitled 12' or 'scan_0412'."""
    rng = random.Random(seed)
    out = []
    for d in docs:
        if rng.random() < share:
            d = DocFeatures(**{**d.__dict__, "title": junk_title(rng), "title_source": "filename"})
        out.append(d)
    return out


# --- synthetic --------------------------------------------------------------------------------
_SYL = ["ka", "lo", "mi", "ra", "ten", "vo", "zu", "pel", "dra", "nok", "sil", "bru", "fen", "gar", "hol",
        "jix", "mur", "pra", "quo", "sta", "tri", "vel", "wor", "yan", "zel", "cor", "dum", "lin", "rov", "sap"]


def _word(rng: random.Random, used: set[str]) -> str:
    while True:
        w = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 3)))
        if w not in used:
            used.add(w)
            return w


def synthetic(
    n_coarse: int = 4,
    n_fine: int = 3,
    docs_per_fine: int = 40,
    n_daily: int = 30,
    n_dups: int = 15,
    n_outliers: int = 6,
    junk_share: float = 0.3,
    folder_noise: float = 0.15,
    seed: int = 0,
) -> list[DocFeatures]:
    """A corpus with a 2-level gold hierarchy (coarse -> fine) and every awkward case the organizer
    must handle: junk titles, multi-topic daily notes, duplicates, empty bodies, outliers, links and
    source folders that mostly (not always) follow the coarse topic."""
    rng = random.Random(seed)
    used: set[str] = set()
    filler = [_word(rng, used) for _ in range(300)]
    coarse_words = {c: [_word(rng, used) for _ in range(25)] for c in range(n_coarse)}
    fine_words = {(c, f): [_word(rng, used) for _ in range(30)] for c in range(n_coarse) for f in range(n_fine)}
    coarse_name = {c: f"Area{chr(65 + c)}" for c in range(n_coarse)}

    def text(c: int, f: int, n_words: int) -> str:
        words = []
        for _ in range(n_words):
            r = rng.random()
            pool = fine_words[(c, f)] if r < 0.40 else coarse_words[c] if r < 0.60 else filler
            words.append(rng.choice(pool))
        return " ".join(words)

    docs: list[DocFeatures] = []
    k = 0
    for c in range(n_coarse):
        for f in range(n_fine):
            for _ in range(docs_per_fine):
                k += 1
                title = " ".join(rng.sample(fine_words[(c, f)], rng.randint(2, 3)))
                if rng.random() < junk_share:
                    title = junk_title(rng)
                if rng.random() < folder_noise:
                    folder = rng.choice([coarse_name[rng.randrange(n_coarse)], ""])
                else:
                    folder = coarse_name[c]
                docs.append(DocFeatures(
                    id=f"d{k:04d}", title=title,
                    sections=[Section(text(c, f, rng.randint(80, 250)), label=f"{c}.{f}")],
                    folder=folder, labels={"coarse": str(c), "fine": f"{c}.{f}"},
                ))
    # Links between documents on the same fine topic.
    by_fine: dict[str, list[DocFeatures]] = {}
    for d in docs:
        by_fine.setdefault(d.labels["fine"], []).append(d)
    for group in by_fine.values():
        for d in group:
            if rng.random() < 0.3:
                d.links.append(rng.choice(group).id)
    # Daily notes: three long sections on different fine topics under a date title.
    topics = sorted(fine_words)
    for i in range(n_daily):
        k += 1
        picks = rng.sample(topics, 3)
        secs = [Section(text(c, f, rng.randint(160, 220)), heading=f"Part {j + 1}", label=f"{c}.{f}")
                for j, (c, f) in enumerate(picks)]
        date = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        docs.append(DocFeatures(id=f"d{k:04d}", title=date, sections=secs, folder="Daily", date=date,
                                labels={"kind": "daily"}))
    # Duplicates of existing documents.
    originals = [d for d in docs if "fine" in d.labels]
    for d in rng.sample(originals, n_dups):
        k += 1
        docs.append(DocFeatures(id=f"d{k:04d}", title=d.title + " (2)", sections=list(d.sections),
                                folder=d.folder, dup_of=d.id, labels=dict(d.labels) | {"kind": "dup"}))
    # Outliers: only filler words.
    for _ in range(n_outliers):
        k += 1
        docs.append(DocFeatures(id=f"d{k:04d}", title=junk_title(rng),
                                sections=[Section(" ".join(rng.choice(filler) for _ in range(60)))],
                                labels={"kind": "outlier"}))
    # Empty bodies: one with a junk title, one with a good title.
    k += 1
    docs.append(DocFeatures(id=f"d{k:04d}", title="Untitled", sections=[], labels={"kind": "empty"}))
    k += 1
    c, f = topics[0]
    docs.append(DocFeatures(id=f"d{k:04d}", title=" ".join(fine_words[(c, f)][:3]), sections=[],
                            labels={"kind": "empty-titled", "fine": f"{c}.{f}", "coarse": str(c)}))
    return docs


# --- 20 Newsgroups ------------------------------------------------------------------------------
def newsgroups(limit: int | None = None, seed: int = 0) -> list[DocFeatures]:
    """20 Newsgroups (18,846 posts). Subject lines become titles; group names give a 2-level gold
    hierarchy (coarse = 'comp', 'rec', ... ; fine = the 20 groups)."""
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.datasets._twenty_newsgroups import (
        strip_newsgroup_footer,
        strip_newsgroup_header,
        strip_newsgroup_quoting,
    )

    raw = fetch_20newsgroups(subset="all", remove=(), data_home=str(CACHE / "datasets"))
    docs = []
    order = list(range(len(raw.data)))
    if limit:
        random.Random(seed).shuffle(order)
        order = sorted(order[:limit])
    for i in order:
        text = raw.data[i]
        m = re.search(r"^Subject:\s*(.*)$", text, flags=re.MULTILINE)
        subject = (m.group(1).strip() if m else "") or "Untitled"
        body = strip_newsgroup_quoting(strip_newsgroup_footer(strip_newsgroup_header(text))).strip()
        group = raw.target_names[raw.target[i]]
        docs.append(DocFeatures(
            id=f"ng{i:05d}", title=subject, sections=[Section(body[:4000])] if body else [],
            labels={"coarse": group.split(".")[0], "fine": group},
        ))
    return docs


# --- DBpedia Classes ----------------------------------------------------------------------------
DBPEDIA_URL = "https://huggingface.co/datasets/DeveloperOats/DBPedia_Classes/resolve/main/DBPEDIA_val.csv"


def dbpedia(n: int = 5000, seed: int = 0) -> list[DocFeatures]:
    """DBpedia Classes, a 3-level hierarchy (9 / 70 / 219 classes). A seeded sample of `n` rows from the
    validation split. The title is the entity name (text before the first ' (' or ' is ' / ' was ')."""
    path = CACHE / "datasets" / "DBPEDIA_val.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DBPEDIA_URL, path)
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(seed)
    rows = rng.sample(rows, min(n, len(rows)))
    docs = []
    for k, r in enumerate(rows):
        text = r["text"].strip()
        m = re.match(r"(.{3,80}?)(\s\(|\sis\s|\swas\s|\sare\s|,)", text)
        title = m.group(1).strip() if m else " ".join(text.split()[:4])
        docs.append(DocFeatures(
            id=f"db{k:05d}", title=title, sections=[Section(text)],
            labels={"l1": r["l1"], "l2": r["l2"], "l3": r["l3"]},
        ))
    return docs
