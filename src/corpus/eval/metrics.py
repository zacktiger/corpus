"""Metrics for comparing a plan with gold labels, and structural checks on plans."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix

from ..organize.core import JOURNAL_ID, UNSORTED_ID
from ..organize.types import Plan


def is_special(folder_id: str) -> bool:
    return folder_id == UNSORTED_ID or folder_id.startswith(JOURNAL_ID)


def pairwise_prf(pred: list, gold: list) -> tuple[float, float, float]:
    """Precision, recall, F1 over document pairs: a pair is positive when both are in the same group."""
    if len(pred) < 2:
        return 1.0, 1.0, 1.0
    c = contingency_matrix(gold, pred, sparse=True)
    pairs = lambda x: (np.asarray(x, dtype=np.float64) * (np.asarray(x, dtype=np.float64) - 1) / 2).sum()
    tp = pairs(c.data)
    pred_pairs = pairs(np.asarray(c.sum(axis=0)).ravel())
    gold_pairs = pairs(np.asarray(c.sum(axis=1)).ravel())
    p = tp / pred_pairs if pred_pairs else 1.0
    r = tp / gold_pairs if gold_pairs else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return float(p), float(r), float(f)


def scores(pred: list, gold: list) -> dict:
    p, r, f = pairwise_prf(pred, gold)
    return {
        "ami": float(adjusted_mutual_info_score(gold, pred)),
        "ari": float(adjusted_rand_score(gold, pred)),
        "pair_p": p,
        "pair_r": r,
        "pair_f1": f,
        "k_pred": len(set(pred)),
        "k_gold": len(set(gold)),
    }


def ancestor_at(plan: Plan, folder_id: str, level: int) -> str:
    """The folder's ancestor at `level` (1 = top), or the deepest one above it."""
    fm = plan.folder_map()
    chain = []
    cur: str | None = folder_id
    while cur is not None:
        chain.append(cur)
        cur = fm[cur].parent
    chain.reverse()
    return chain[min(level, len(chain)) - 1]


def leaf_assignment(plan: Plan, level: int | None = None) -> dict[str, str]:
    """doc_id -> home folder (or its ancestor at `level`), excluding Journal and _Unsorted."""
    out = {}
    for d, f in plan.homes().items():
        if is_special(f):
            continue
        out[d] = ancestor_at(plan, f, level) if level else f
    return out


def nesting_violations(fine: Plan, coarse: Plan) -> int:
    """Number of fine leaf folders whose documents are spread over more than one coarse leaf folder."""
    f_home, c_home = leaf_assignment(fine), leaf_assignment(coarse)
    groups: dict[str, set[str]] = {}
    for d, f in f_home.items():
        if d in c_home:
            groups.setdefault(f, set()).add(c_home[d])
    return sum(1 for s in groups.values() if len(s) > 1)


def topic_leaf_count(plan: Plan) -> int:
    return len({f for f in plan.homes().values() if not is_special(f)})


def moved_share(before: Plan, after: Plan) -> float:
    """Share of documents present in both plans whose home folder id changed."""
    a, b = before.homes(), after.homes()
    common = [d for d in a if d in b]
    if not common:
        return 0.0
    return sum(1 for d in common if a[d] != b[d]) / len(common)
