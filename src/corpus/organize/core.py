"""organize(): documents + preferences in, a folder plan out. Pure: no file or network I/O."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .embed import Embedder, HashingEmbedder
from .hierarchy import Piece, build_tree, cut_levels, level_targets, micro_units
from .naming import Vocabulary, ctfidf_keywords, name_from_keywords, safe_name
from .titles import doc_vectors, is_junk_title, normalize_title
from .types import (
    DEPARTURE_WEIGHT,
    PRESET_LEVELS,
    PRESETS,
    DocFeatures,
    Folder,
    Member,
    Plan,
    Prefs,
)

ALGO_VERSION = "0.1"
JOURNAL_ID = "f_journal"
UNSORTED_ID = "f_unsorted"
_DATE_IN_TITLE = re.compile(r"(\d{4})[-_. ]?(\d{2})[-_. ]?(\d{2})")


def journal_year(doc: DocFeatures) -> str | None:
    """Dated notes (daily notes) go to Journal/YYYY by rule. A note counts as dated when it carries a
    date and its title is only a date or a default name."""
    if doc.date:
        return doc.date[:4]
    t = normalize_title(doc.title)
    m = _DATE_IN_TITLE.search(t)
    if m and is_junk_title(t):
        return m.group(1)
    return None


def _fid(doc_ids: list[str]) -> str:
    h = hashlib.blake2b(",".join(sorted(doc_ids)).encode(), digest_size=5).hexdigest()
    return "f_" + h


def _r(x: float) -> float:
    return float(round(float(x), 4))


class _Context:
    """Everything computed once per corpus and shared by all presets."""

    def __init__(self, items: list[DocFeatures], prefs: Prefs, embed: Embedder):
        self.prefs = prefs
        self.docs = sorted(items, key=lambda d: d.id)
        self.ids = [d.id for d in self.docs]
        self.index = {d: i for i, d in enumerate(self.ids)}
        self.vecs, self.section_vecs, self.title_info = doc_vectors(
            self.docs, embed, prefs.title_mode, prefs.title_weight
        )
        self.embedder_name = getattr(embed, "name", type(embed).__name__)
        n = len(self.docs)
        self.vocab = Vocabulary(
            [
                ((normalize_title(d.title) + " ") if self.title_info["gate"][i] else "") + d.body
                for i, d in enumerate(self.docs)
            ]
        )

        # Type rules first: journal notes and duplicates are placed by rule, not by clustering.
        self.journal: dict[int, str] = {}
        self.dups: dict[int, int] = {}
        for i, d in enumerate(self.docs):
            y = journal_year(d)
            if y:
                self.journal[i] = y
            elif d.dup_of and d.dup_of in self.index and d.dup_of != d.id:
                self.dups[i] = self.index[d.dup_of]
        # Resolve duplicate chains to their final canonical copy.
        for i in list(self.dups):
            seen, j = {i}, self.dups[i]
            while j in self.dups and j not in seen:
                seen.add(j)
                j = self.dups[j]
            self.dups[i] = j

        empty = ~self.vecs.any(axis=1)
        no_body = np.array([not d.body.strip() for d in self.docs], dtype=bool)
        # Empty body but an informative title: placed by title after clustering, not clustered.
        self.title_only = {i for i in range(n) if no_body[i] and not empty[i]
                           and i not in self.journal and i not in self.dups}
        candidates = np.array(
            [i for i in range(n) if i not in self.journal and i not in self.dups and not empty[i]
             and i not in self.title_only], dtype=int
        )
        self.outliers = set(np.flatnonzero(empty).tolist()) - set(self.journal) - set(self.dups)
        self.outliers |= self._find_outliers(candidates)
        self.core = np.array([i for i in candidates if i not in self.outliers], dtype=int)

        folders = sorted({d.folder for d in self.docs})
        self.folder_index = {f: k for k, f in enumerate(folders)}
        self.folder_ids = np.array([self.folder_index[d.folder] for d in self.docs], dtype=int)

        links = []
        core_set = set(self.core.tolist())
        for i, d in enumerate(self.docs):
            for t in d.links:
                j = self.index.get(t)
                if j is not None and j != i and i in core_set and j in core_set:
                    links.append((i, j))
        self.link_pairs = np.array(sorted(set(links)), dtype=int).reshape(-1, 2)

        self.levels = self._build_levels()
        self.names = self._name_levels()
        self.title_only_piece = self._place_title_only()

    # --- notes with an empty body ---------------------------------------------------------------
    def _place_title_only(self) -> dict[int, int]:
        """Place each title-only note once, at the nearest piece of the finest level.

        Every preset then uses that piece's ancestor at its own depth, so title-only notes nest like
        clustered ones. (Placing them separately per preset broke nesting: 115 violations on 20NG.)
        """
        if not self.title_only or not self.levels or not self.levels[-1]:
            return {}
        finest = self.levels[-1]
        groups = {k: [int(i) for i in piece.docs] for k, (_, piece) in enumerate(finest)}
        keys, cents, _ = _leaf_stats(self.vecs, groups)
        out = {}
        for i in sorted(self.title_only):
            ok = _allowed_leaves(self.docs, keys, groups, self.docs[i], self.prefs.departure)
            out[i] = keys[int(np.argmax(np.where(ok, cents @ self.vecs[i], -np.inf)))]
        return out

    def ancestor_piece(self, piece: int, depth: int) -> int:
        """Index at level `depth` (1-based) of the ancestor of a piece at the finest level."""
        li = len(self.levels) - 1
        while li > depth - 1:
            piece = self.levels[li][piece][0]
            li -= 1
        return piece

    # --- outliers ------------------------------------------------------------------------------
    def _find_outliers(self, idx: np.ndarray) -> set[int]:
        """Tukey outliers on mean similarity to the 3 nearest neighbours, capped at outlier_cap."""
        if len(idx) < 20:
            return set()
        score = knn_score(self.vecs[idx], self.vecs[idx], exclude_self=True)
        floor = tukey_floor(score)
        cand = np.flatnonzero(score < floor)
        cap = int(self.prefs.outlier_cap * len(idx))
        cand = cand[np.argsort(score[cand], kind="stable")][:cap]
        return set(idx[cand].tolist())

    # --- hierarchy ------------------------------------------------------------------------------
    def folder_weight(self) -> float:
        p = self.prefs
        return p.folder_weight if p.folder_weight is not None else DEPARTURE_WEIGHT[p.departure]

    def _build_levels(self):
        p = self.prefs
        core = self.core
        if len(core) == 0:
            self.trees = []
            return [[] for _ in range(4)]
        fw = self.folder_weight()

        def tree_for(doc_idx: np.ndarray):
            if fw > 0:
                groups = [doc_idx[self.folder_ids[doc_idx] == f] for f in np.unique(self.folder_ids[doc_idx])]
            else:
                groups = [doc_idx]
            units = micro_units(self.vecs, groups, p.micro_size, p.direct_limit, p.seed)
            return build_tree(self.vecs, units, self.folder_ids, self.link_pairs, fw, p.link_weight, p.linkage)

        if p.departure == "keep":
            tops: dict[str, list[int]] = {}
            for i in core:
                tops.setdefault(self.docs[i].folder.split("/")[0], []).append(int(i))
            trees = [(name or "", tree_for(np.array(members))) for name, members in sorted(tops.items())]
        else:
            trees = [(None, tree_for(core))]
        self.trees = trees
        targets = level_targets(len(core), p.levels, 4)
        return cut_levels(trees, targets, p.levels.min_size, p.levels.max_size, self.vecs)

    def _name_levels(self) -> list[list[tuple[str, list[str], str]]]:
        """(name, keywords, name_source) for every piece at every level, independent of preset."""
        names: list[list[tuple[str, list[str], str]]] = []
        for li, level in enumerate(self.levels):
            out: list[tuple[str, list[str], str] | None] = [None] * len(level)
            by_parent: dict[int, list[int]] = {}
            for k, (parent, _) in enumerate(level):
                by_parent.setdefault(parent, []).append(k)
            for parent, ks in sorted(by_parent.items()):
                groups = [level[k][1].docs for k in ks]
                exclude = []
                for k in ks:
                    words: set[str] = set()
                    pi, lj = level[k][0], li - 1
                    while lj >= 0 and pi >= 0:
                        words |= {w.lower() for w in names[lj][pi][1][:3]}
                        pi, lj = self.levels[lj][pi][0], lj - 1
                    exclude.append(words)
                kws = ctfidf_keywords(self.vocab, groups, exclude=exclude)
                taken: set[str] = set()
                for k, kw in zip(ks, kws):
                    if li == 0 and self.prefs.departure == "keep":
                        fixed = self.trees[k][0]
                        nm = safe_name(fixed) if fixed else name_from_keywords(kw, taken)
                        src = "source-folder" if fixed else "keywords"
                    else:
                        nm, src = name_from_keywords(kw, taken), "keywords"
                    taken.add(nm)
                    out[k] = (nm, kw, src)
            names.append(out)  # type: ignore[arg-type]
        return names


def knn_score(queries: np.ndarray, pool: np.ndarray, k: int = 3, exclude_self: bool = False) -> np.ndarray:
    """Mean similarity of each query to its k most similar documents in `pool`."""
    k = max(1, min(k, pool.shape[0] - int(exclude_self)))
    out = np.zeros(queries.shape[0])
    for s in range(0, queries.shape[0], 2048):
        sims = queries[s : s + 2048] @ pool.T
        if exclude_self:
            for r in range(sims.shape[0]):
                sims[r, s + r] = -np.inf
        out[s : s + 2048] = np.partition(sims, -k, axis=1)[:, -k:].mean(axis=1)
    return out


def tukey_floor(score: np.ndarray) -> float:
    q1, q3 = np.percentile(score, [25, 75])
    return float(q1 - 1.5 * (q3 - q1))


def _allowed_leaves(docs: list[DocFeatures], leaf_ids: list[str], groups: dict[str, list[int]],
                    doc: DocFeatures, departure: str) -> np.ndarray:
    """Under departure = keep, a file may only join leaves inside its own top-level source folder."""
    mask = np.ones(len(leaf_ids), dtype=bool)
    if departure != "keep":
        return mask
    top = doc.folder.split("/")[0]
    mask = np.array([all(docs[i].folder.split("/")[0] == top for i in groups[f]) for f in leaf_ids])
    return mask if mask.any() else np.ones(len(leaf_ids), dtype=bool)


def _leaf_stats(vecs: np.ndarray, groups: dict[str, list[int]]):
    """Centroid and 10th-percentile member similarity for each leaf folder."""
    ids, cents, floors = [], [], []
    for fid, members in sorted(groups.items()):
        if not members:
            continue
        v = vecs[members]
        c = v.mean(axis=0)
        nrm = np.linalg.norm(c)
        c = c / nrm if nrm else c
        sims = v @ c
        ids.append(fid)
        cents.append(c)
        floors.append(float(np.percentile(sims, 10)) if len(sims) > 1 else float(sims.min()) - 0.05)
    if not ids:
        return [], np.zeros((0, vecs.shape[1])), np.zeros(0)
    return ids, np.stack(cents), np.array(floors)


def _plan_from_levels(ctx: _Context, granularity: str) -> Plan:
    p = ctx.prefs
    depth = PRESET_LEVELS[granularity]
    levels = ctx.levels[:depth]
    folders: list[Folder] = []
    members: list[Member] = []
    gate, alpha = ctx.title_info["gate"], ctx.title_info["alpha"]

    # Folder for each piece, collapsing single-child chains (a folder whose only content is one
    # subfolder adds a level without adding information).
    piece_folder: list[list[str]] = []
    for li, level in enumerate(levels):
        child_count: dict[int, int] = {}
        if li + 1 < len(levels):
            for parent, _ in levels[li + 1]:
                child_count[parent] = child_count.get(parent, 0) + 1
        row = []
        for k, (parent, piece) in enumerate(level):
            parent_fid = piece_folder[li - 1][parent] if li > 0 else None
            siblings = sum(1 for pp, _ in level if pp == parent) if li > 0 else 2
            if li > 0 and siblings == 1:
                row.append(parent_fid)  # only child: collapse into parent
                continue
            fid = _fid([ctx.ids[i] for i in piece.docs])
            name, kws, src = ctx.names[li][k]
            folders.append(Folder(fid, name, parent_fid, src, kws, li + 1))
            row.append(fid)
        piece_folder.append(row)

    home: dict[int, str] = {}
    if levels:
        for k, (_, piece) in enumerate(levels[-1]):
            for i in piece.docs:
                home[int(i)] = piece_folder[-1][k]

    # Journal
    if ctx.journal:
        folders.append(Folder(JOURNAL_ID, "Journal", None, "journal", [], 1))
        for year in sorted(set(ctx.journal.values())):
            folders.append(Folder(f"{JOURNAL_ID}_{year}", year, JOURNAL_ID, "journal", [], 2))
        for i, y in ctx.journal.items():
            home[i] = f"{JOURNAL_ID}_{y}"
    if ctx.outliers:
        folders.append(Folder(UNSORTED_ID, "_Unsorted", None, "unsorted", [], 1))
        for i in ctx.outliers:
            home[i] = UNSORTED_ID
    for i, c in ctx.dups.items():
        home[i] = home.get(c, UNSORTED_ID)
        if home[i] == UNSORTED_ID and not any(f.id == UNSORTED_ID for f in folders):
            folders.append(Folder(UNSORTED_ID, "_Unsorted", None, "unsorted", [], 1))

    topic_groups: dict[str, list[int]] = {}
    for i, f in home.items():
        if f != UNSORTED_ID and not f.startswith(JOURNAL_ID) and i not in ctx.dups:
            topic_groups.setdefault(f, []).append(i)
    leaf_ids, cents, floors = _leaf_stats(ctx.vecs, topic_groups)
    cent_of = {fid: cents[k] for k, fid in enumerate(leaf_ids)}
    for i in sorted(ctx.title_only):
        if i in ctx.title_only_piece:  # placed once at the finest level; this preset uses its ancestor
            home[i] = piece_folder[-1][ctx.ancestor_piece(ctx.title_only_piece[i], depth)]
        else:
            home[i] = UNSORTED_ID
            if not any(f.id == UNSORTED_ID for f in folders):
                folders.append(Folder(UNSORTED_ID, "_Unsorted", None, "unsorted", [], 1))

    for i in range(len(ctx.docs)):
        f = home[i]
        if i in ctx.title_only and f != UNSORTED_ID:
            members.append(Member(ctx.ids[i], f, "home", _r(float(ctx.vecs[i] @ cent_of[f])),
                                  "placed by title only (empty body)"))
            continue
        if i in ctx.journal:
            reason, score = "journal: dated note", 1.0
        elif i in ctx.dups:
            reason, score = f"duplicate of {ctx.ids[ctx.dups[i]]}", 1.0
        elif i in ctx.outliers:
            reason, score = "unsorted: low similarity to every other document", 0.0
        else:
            score = float(ctx.vecs[i] @ cent_of[f]) if f in cent_of else 0.0
            if not gate[i]:
                reason = "placed by body (title failed the junk-title gate)"
            elif p.title_mode == "blend":
                reason = f"placed by title and body (title weight {alpha[i]:.2f})"
            else:
                reason = {"concat": "placed by title and body, embedded together",
                          "gated_concat": "placed by title and body, embedded together",
                          "body": "placed by body (titles not used)"}.get(p.title_mode, f"placed by {p.title_mode}")
        members.append(Member(ctx.ids[i], f, "home", _r(score), reason))

    # Links: long sections of multi-section documents whose nearest folder is not their home.
    if len(leaf_ids):
        for i, d in enumerate(ctx.docs):
            if len(d.sections) < 2:
                continue
            for s_idx, s in enumerate(d.sections):
                if len(s.text.split()) < p.link_min_words:
                    continue
                v = ctx.section_vecs[i][s_idx]
                if not v.any():
                    continue
                sims = cents @ v
                k = int(np.argmax(sims))
                if leaf_ids[k] != home[i] and sims[k] >= floors[k]:
                    members.append(
                        Member(ctx.ids[i], leaf_ids[k], "link", _r(sims[k]),
                               f"section {s_idx + 1} ({s.heading or 'untitled'}) is about this folder", s_idx)
                    )

    meta = {
        "algo_version": ALGO_VERSION,
        "embedder": ctx.embedder_name,
        "prefs": {k: v for k, v in asdict(p).items() if k != "levels"} | {"levels": asdict(p.levels)},
        "counts": {
            "documents": len(ctx.docs),
            "clustered": int(len(ctx.core)),
            "journal": len(ctx.journal),
            "duplicates": len(ctx.dups),
            "unsorted": len(ctx.outliers),
        },
    }
    return Plan(granularity, p.departure, folders, members, meta)


# --- prior plans: stable ids, pins, incremental placement -------------------------------------
def _descendant_docs(plan: Plan) -> dict[str, set[str]]:
    children: dict[str | None, list[str]] = {}
    for f in plan.folders:
        children.setdefault(f.parent, []).append(f.id)
    direct: dict[str, set[str]] = {f.id: set() for f in plan.folders}
    for m in plan.members:
        if m.role == "home":
            direct.setdefault(m.folder_id, set()).add(m.doc_id)
    out: dict[str, set[str]] = {}

    def walk(fid: str) -> set[str]:
        s = set(direct.get(fid, set()))
        for c in children.get(fid, []):
            s |= walk(c)
        out[fid] = s
        return s

    for root in children.get(None, []):
        walk(root)
    return out


def _match_prior(plan: Plan, prior: Plan) -> Plan:
    """Carry folder ids and names over from the prior plan by Jaccard overlap + Hungarian matching."""
    new_sets, old_sets = _descendant_docs(plan), _descendant_docs(prior)
    special = {JOURNAL_ID, UNSORTED_ID}
    new_ids = [f.id for f in plan.folders if f.id not in special and not f.id.startswith(JOURNAL_ID)]
    old_ids = [f.id for f in prior.folders if f.id not in special and not f.id.startswith(JOURNAL_ID)]
    if not new_ids or not old_ids:
        return plan
    j = np.zeros((len(new_ids), len(old_ids)))
    for a, nid in enumerate(new_ids):
        for b, oid in enumerate(old_ids):
            inter = len(new_sets[nid] & old_sets[oid])
            if inter:
                j[a, b] = inter / len(new_sets[nid] | old_sets[oid])
    rows, cols = linear_sum_assignment(-j)
    old_by_id = prior.folder_map()
    rename: dict[str, str] = {}
    names: dict[str, tuple[str, str]] = {}
    for a, b in zip(rows, cols):
        if j[a, b] >= 0.5:
            rename[new_ids[a]] = old_ids[b]
            names[old_ids[b]] = (old_by_id[old_ids[b]].name, "prior")
    if not rename:
        return plan
    for f in plan.folders:
        if f.id in rename:
            f.id = rename[f.id]
            f.name, f.name_source = names[f.id]
        if f.parent in rename:
            f.parent = rename[f.parent]
    for m in plan.members:
        m.folder_id = rename.get(m.folder_id, m.folder_id)
    return plan


def _apply_pins(plan: Plan, pins: dict[str, str]) -> Plan:
    folders = plan.folder_map()
    orphaned = []
    for m in plan.members:
        if m.role == "home" and m.doc_id in pins:
            target = pins[m.doc_id]
            if target in folders:
                m.folder_id, m.reason, m.score = target, "pinned by user", 1.0
            else:
                orphaned.append(m.doc_id)
    plan.meta["orphaned_pins"] = sorted(orphaned)
    return plan


def _incremental(items: list[DocFeatures], prefs: Prefs, prior: Plan, embed: Embedder) -> Plan:
    """Keep every existing document where it is; place new documents into existing folders."""
    docs = sorted(items, key=lambda d: d.id)
    ids = [d.id for d in docs]
    index = {d: i for i, d in enumerate(ids)}
    vecs, _, info = doc_vectors(docs, embed, prefs.title_mode, prefs.title_weight)
    prior_home = prior.homes()
    folders = {f.id: Folder(**asdict(f)) for f in prior.folders}
    parents = {f.parent for f in folders.values()}
    leaves = [f for f in folders if f not in parents and f != UNSORTED_ID and not f.startswith(JOURNAL_ID)]

    groups = {f: [index[d] for d, h in prior_home.items() if h == f and d in index] for f in leaves}
    leaf_ids, cents, floors = _leaf_stats(vecs, groups)
    # A new file goes to _Unsorted only if a full run would call it an outlier: the same Tukey rule
    # on similarity to its 3 nearest already-placed documents.
    placed = np.array(sorted(i for f in leaf_ids for i in groups[f]), dtype=int)
    floor = tukey_floor(knn_score(vecs[placed], vecs[placed], exclude_self=True)) if len(placed) >= 20 else -1.0
    members: list[Member] = [
        Member(**asdict(m)) for m in prior.members if m.doc_id in index and m.folder_id in folders
    ]
    have_home = {m.doc_id for m in members if m.role == "home"}
    for i, d in enumerate(docs):
        if d.id in have_home:
            continue
        y = journal_year(d)
        if y:
            if JOURNAL_ID not in folders:
                folders[JOURNAL_ID] = Folder(JOURNAL_ID, "Journal", None, "journal", [], 1)
            yid = f"{JOURNAL_ID}_{y}"
            if yid not in folders:
                folders[yid] = Folder(yid, y, JOURNAL_ID, "journal", [], 2)
            members.append(Member(d.id, yid, "home", 1.0, "journal: dated note (new since last run)"))
            continue
        if d.dup_of and d.dup_of in prior_home:
            members.append(Member(d.id, prior_home[d.dup_of], "home", 1.0,
                                  f"duplicate of {d.dup_of} (new since last run)"))
            continue
        target, score = UNSORTED_ID, 0.0
        if len(leaf_ids) and vecs[i].any():
            ok = _allowed_leaves(docs, leaf_ids, groups, d, prior.departure)
            sims = np.where(ok, cents @ vecs[i], -np.inf)
            k = int(np.argmax(sims))
            title_only = not d.body.strip()
            if title_only or knn_score(vecs[i : i + 1], vecs[placed])[0] >= floor:
                target, score = leaf_ids[k], float(sims[k])
        if target == UNSORTED_ID and UNSORTED_ID not in folders:
            folders[UNSORTED_ID] = Folder(UNSORTED_ID, "_Unsorted", None, "unsorted", [], 1)
        why = "nearest existing folder" if target != UNSORTED_ID else "no existing folder is close enough"
        if not info["gate"][i]:
            why += "; placed by body (title failed the junk-title gate)"
        members.append(Member(d.id, target, "home", _r(score), why + " (new since last run)"))

    used = {m.folder_id for m in members}
    keep: set[str] = set()
    for fid in used:
        cur: str | None = fid
        while cur is not None and cur in folders:
            keep.add(cur)
            cur = folders[cur].parent
    plan = Plan(prior.granularity, prior.departure, [f for f in folders.values() if f.id in keep], members,
                dict(prior.meta) | {"mode": "incremental"})
    return plan


# --- public API -----------------------------------------------------------------------------
def organize_presets(
    items: list[DocFeatures],
    prefs: Prefs | None = None,
    prior: Plan | None = None,
    pins: dict[str, str] | None = None,
    embed: Embedder | None = None,
) -> dict[str, Plan]:
    """Plans for all three granularity presets, computed from one shared hierarchy."""
    prefs = prefs or Prefs()
    embed = embed or HashingEmbedder()
    ctx = _Context(items, prefs, embed)
    out = {}
    for g in PRESETS:
        plan = _plan_from_levels(ctx, g)
        if prior is not None:
            plan = _match_prior(plan, prior)
        out[g] = _apply_pins(plan, pins or {})
    return out


def organize(
    items: list[DocFeatures],
    prefs: Prefs | None = None,
    prior: Plan | None = None,
    pins: dict[str, str] | None = None,
    embed: Embedder | None = None,
) -> Plan:
    """Plan a folder structure for `items`.

    Without a prior plan, or with prefs.replan, the whole corpus is organized from scratch (folder
    ids and names are carried over from the prior plan where folders match). With a prior plan,
    existing documents stay where they are and new ones join the nearest existing folder.
    """
    prefs = prefs or Prefs()
    embed = embed or HashingEmbedder()
    if prior is not None and not prefs.replan:
        return _apply_pins(_incremental(items, prefs, prior, embed), pins or {})
    ctx = _Context(items, prefs, embed)
    plan = _plan_from_levels(ctx, prefs.granularity)
    if prior is not None:
        plan = _match_prior(plan, prior)
    return _apply_pins(plan, pins or {})
