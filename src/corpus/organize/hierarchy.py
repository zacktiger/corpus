"""One hierarchy, cut at several levels.

Documents (or, for large corpora, small micro-clusters of documents) are merged bottom-up into a
binary tree. Each level of the folder hierarchy is produced by descending that tree inside the
previous level's pieces, so every level refines the one above it. Granularity presets only choose
how many levels to show, which is why a liberal folder always sits inside a balanced one, and a
balanced one inside a conservative one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


@dataclass
class Tree:
    """A binary merge tree over units. Nodes < n_units are units; node n_units + i is merge row i."""

    unit_docs: list[np.ndarray]  # document indices in each unit
    children: np.ndarray  # (n_nodes, 2), -1 for units
    size: np.ndarray  # number of documents under each node
    root: int
    height: np.ndarray | None = None  # merge distance of each node; 0 for units

    def docs(self, node: int) -> np.ndarray:
        out, stack = [], [node]
        while stack:
            x = stack.pop()
            if self.children[x, 0] < 0:
                out.append(self.unit_docs[x])
            else:
                stack.extend(self.children[x])
        return np.concatenate(out) if out else np.zeros(0, int)


def micro_units(vecs: np.ndarray, groups: list[np.ndarray], micro_size: int, direct_limit: int, seed: int):
    """Split documents into units. Small corpora: one unit per document. Large: k-means micro-clusters
    computed inside each group (source folder), so units never mix folders when folders matter."""
    total = sum(len(g) for g in groups)
    if total <= direct_limit:
        return [np.array([i]) for g in groups for i in g]
    from sklearn.cluster import MiniBatchKMeans

    units: list[np.ndarray] = []
    for g in groups:
        k = max(1, round(len(g) / micro_size))
        if k == 1 or len(g) <= micro_size:
            units.append(np.asarray(g))
            continue
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=2048)
        lab = km.fit_predict(vecs[g])
        for c in range(k):
            members = np.asarray(g)[lab == c]
            if len(members):
                units.append(members)
    return units


def build_tree(
    vecs: np.ndarray,
    units: list[np.ndarray],
    folder_ids: np.ndarray,
    link_pairs: np.ndarray,
    folder_weight: float,
    link_weight: float,
    method: str,
) -> Tree:
    """Merge units into one binary tree.

    Distances are cosine distances between unit centroids, shrunk when units share a source folder
    (departure control) or link to each other (wikilinks):
        d' = d * (1 - link_weight * linkfrac) * (1 - folder_weight * samefolderfrac)

    With Ward, units are weighted by their number of documents (`weighted_ward`), so a micro-cluster
    of 8 notes counts as 8, not 1. When every unit is one document (corpora up to `direct_limit`) the
    weights are all 1, and SciPy's Ward is used, which gives the same tree. Size weighting was adopted
    on 2026-12-19 after experiments.md E17 and E18 (owner decision).
    """
    m = len(units)
    sizes = np.array([len(u) for u in units], dtype=np.int64)
    if m == 1:
        return Tree(units, np.full((1, 2), -1), sizes, 0, np.zeros(1))

    cent = np.stack([vecs[u].mean(axis=0) for u in units])
    norms = np.linalg.norm(cent, axis=1, keepdims=True)
    norms[norms == 0] = 1
    cent = cent / norms
    d = np.clip(1.0 - cent @ cent.T, 0.0, 2.0).astype(np.float64)

    if folder_weight > 0:
        n_f = int(folder_ids.max()) + 1 if len(folder_ids) else 1
        prof = np.zeros((m, n_f))
        for i, u in enumerate(units):
            np.add.at(prof[i], folder_ids[u], 1.0)
        prof /= sizes[:, None]
        same = prof @ prof.T
        d *= 1.0 - folder_weight * same

    if link_weight > 0 and len(link_pairs):
        unit_of = np.full(vecs.shape[0], -1, dtype=np.int64)
        for i, u in enumerate(units):
            unit_of[u] = i
        cnt = np.zeros((m, m))
        a, b = unit_of[link_pairs[:, 0]], unit_of[link_pairs[:, 1]]
        inside = (a >= 0) & (b >= 0)  # with departure=keep, links can cross into another tree
        a, b = a[inside], b[inside]
        np.add.at(cnt, (a, b), 1.0)
        np.add.at(cnt, (b, a), 1.0)
        frac = np.minimum(1.0, cnt / np.minimum.outer(sizes, sizes))
        d *= 1.0 - link_weight * frac

    np.fill_diagonal(d, 0.0)
    if method == "ward" and (sizes > 1).any():
        z = weighted_ward(d, sizes)
    else:
        z = linkage(squareform(d, checks=False), method=method)

    n_nodes = 2 * m - 1
    children = np.full((n_nodes, 2), -1, dtype=np.int64)
    size = np.zeros(n_nodes, dtype=np.int64)
    height = np.zeros(n_nodes)
    size[:m] = sizes
    for i, (a, b, h, *_) in enumerate(z):
        children[m + i] = (int(a), int(b))
        size[m + i] = size[int(a)] + size[int(b)]
        height[m + i] = h
    return Tree(units, children, size, n_nodes - 1, height)


def weighted_ward(e: np.ndarray, w: np.ndarray) -> list[tuple[int, int, float]]:
    """Ward linkage on m points with weights w (documents per unit), given their distances e.

    A nearest-neighbour chain with Lance-Williams updates on squared distances. Two units of n_i and
    n_j documents start at 2 n_i n_j / (n_i + n_j) * e_ij^2, SciPy's convention, so two single points
    start at e_ij and unit weights give SciPy's Ward. Returns merges (node_a, node_b, height) in the
    order found. Node ids are 0..m-1 for units and m+i for merge i, so children always precede parents
    (rows are not sorted by height, unlike SciPy).
    """
    m = len(w)
    size = np.asarray(w, dtype=np.float64).copy()
    D = 2.0 * np.outer(size, size) / (size[:, None] + size[None, :]) * (np.asarray(e, dtype=np.float64) ** 2)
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
                y = chain[-2]  # prefer the previous chain element on ties, so the chain ends
            if len(chain) > 1 and y == chain[-2]:
                break
            chain.append(y)
        chain.pop()
        chain.pop()
        dxy = D[x, y]
        merges.append((int(node[x]), int(node[y]), float(np.sqrt(dxy))))
        sx, sy = size[x], size[y]
        new = ((size + sx) * D[x] + (size + sy) * D[y] - size * dxy) / (size + sx + sy)
        new[~active] = np.inf
        new[x] = new[y] = np.inf
        D[y] = new
        D[:, y] = new
        D[x] = np.inf
        D[:, x] = np.inf
        active[x] = False
        size[y] = sx + sy
        node[y] = m + len(merges) - 1
    return merges


@dataclass
class Piece:
    """A group of tree nodes that together form one folder at some level."""

    nodes: list[int]
    docs: np.ndarray


def _centroid(vecs: np.ndarray, docs: np.ndarray) -> np.ndarray:
    c = vecs[docs].mean(axis=0)
    n = np.linalg.norm(c)
    return c / n if n else c


def split_piece(tree: Tree, piece: Piece, target: int, min_size: int, max_size: int,
                vecs: np.ndarray) -> list[Piece]:
    """Cut one piece into about ceil(size / target) folders.

    Like a standard dendrogram cut: the highest merges (the most dissimilar groups) are undone first.
    Pieces still above `max_size` are then split further. Pieces below `min_size` are attached to
    their most similar sibling, so no folder is tiny and every new piece stays inside its parent.
    """
    k = int(np.ceil(len(piece.docs) / max(target, 1)))
    if k <= 1 and len(piece.docs) <= max_size:
        return [piece]
    frontier = list(piece.nodes)
    splittable = lambda x: tree.children[x, 0] >= 0

    def split(x: int) -> None:
        frontier.remove(x)
        frontier.extend(int(c) for c in tree.children[x])

    while len(frontier) < k:
        cand = [x for x in frontier if splittable(x)]
        if not cand:
            break
        split(max(cand, key=lambda n: (tree.height[n], tree.size[n], n)))
    while True:
        cand = [x for x in frontier if splittable(x) and tree.size[x] > max_size]
        if not cand:
            break
        split(max(cand, key=lambda n: (tree.size[n], n)))

    frontier.sort()
    parts = [Piece([x], np.sort(tree.docs(x))) for x in frontier]
    out = _merge_tiny(parts, min_size, vecs)
    return out if len(out) > 1 else [piece]


def cut_levels(
    trees: list[tuple[str | None, Tree]],
    targets: list[int],
    min_size: int,
    max_size: int,
    vecs: np.ndarray,
) -> list[list[tuple[int, Piece]]]:
    """Cut the trees into nested levels.

    `trees` holds (fixed_name, tree) pairs. With one tree and fixed_name None, level 1 is cut from
    it with targets[0]. With several trees (departure = keep), each tree is one fixed level-1 piece
    named after the user's folder.

    Returns, per level, a list of (parent_index_in_previous_level, piece). Level-1 parents are -1.
    """
    levels: list[list[tuple[int, Piece]]] = []
    if len(trees) == 1 and trees[0][0] is None:
        tree = trees[0][1]
        root = Piece([tree.root], np.sort(tree.docs(tree.root)))
        first = split_piece(tree, root, targets[0], min_size, 10**12, vecs)
        levels.append([(-1, p) for p in first])
        owner = [tree] * len(first)
    else:
        levels.append([(-1, Piece([t.root], np.sort(t.docs(t.root)))) for _, t in trees])
        owner = [t for _, t in trees]

    for depth, target in enumerate(targets[1:], start=2):
        nxt: list[tuple[int, Piece]] = []
        nxt_owner = []
        cap = max_size  # every level from 2 down can be a preset's leaf level
        for pi, (_, piece) in enumerate(levels[-1]):
            tree = owner[pi]
            for p in split_piece(tree, piece, target, min_size, cap, vecs):
                nxt.append((pi, p))
                nxt_owner.append(tree)
        levels.append(nxt)
        owner = nxt_owner
    return levels


def _merge_tiny(parts: list[Piece], min_size: int, vecs: np.ndarray) -> list[Piece]:
    main = [p for p in parts if len(p.docs) >= min_size]
    tiny = [p for p in parts if len(p.docs) < min_size]
    if not main:
        merged = np.sort(np.concatenate([p.docs for p in parts]))
        return [Piece([n for p in parts for n in p.nodes], merged)]
    if not tiny:
        return main
    cents = np.stack([_centroid(vecs, p.docs) for p in main])
    extra: dict[int, list[Piece]] = {i: [] for i in range(len(main))}
    for t in tiny:
        extra[int(np.argmax(cents @ _centroid(vecs, t.docs)))].append(t)
    out = []
    for i, p in enumerate(main):
        if extra[i]:
            nodes = p.nodes + [n for t in extra[i] for n in t.nodes]
            docs = np.sort(np.concatenate([p.docs] + [t.docs for t in extra[i]]))
            out.append(Piece(nodes, docs))
        else:
            out.append(p)
    return out


def level_targets(n_docs: int, levels_cfg, depth: int) -> list[int]:
    top = max(int(round(n_docs * levels_cfg.top_fraction)), levels_cfg.level2)
    all_targets = [top, levels_cfg.level2, levels_cfg.level3, levels_cfg.level4]
    return all_targets[:depth]
