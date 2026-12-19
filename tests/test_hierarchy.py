"""Size-weighted Ward (hierarchy.weighted_ward) against SciPy, and the tree build_tree makes with it."""

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform

from corpus.organize.hierarchy import build_tree, weighted_ward


def test_unit_weights_give_scipy_ward_heights():
    x = np.random.default_rng(0).normal(size=(60, 5))
    ours = sorted(h for _, _, h in weighted_ward(squareform(pdist(x)), np.ones(60)))
    assert np.allclose(ours, sorted(linkage(x, method="ward")[:, 2]))


def test_weights_act_like_copied_points():
    rng = np.random.default_rng(1)
    w = rng.integers(1, 6, size=25)
    pts = rng.normal(size=(25, 4))
    ref = sorted(h for h in linkage(np.repeat(pts, w, axis=0), method="ward")[:, 2] if h > 1e-9)
    ours = sorted(h for _, _, h in weighted_ward(squareform(pdist(pts)), w))
    assert np.allclose(ours, ref)


def test_build_tree_with_uneven_units_is_a_valid_tree():
    rng = np.random.default_rng(2)
    vecs = rng.normal(size=(200, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    cuts = np.sort(rng.choice(np.arange(1, 200), size=59, replace=False))
    units = np.split(np.arange(200), cuts)  # 60 units of uneven size
    tree = build_tree(vecs, units, np.zeros(200, int), np.zeros((0, 2), int), 0.3, 0.3, "ward")
    m = len(units)
    assert tree.size[tree.root] == 200
    assert sorted(tree.docs(tree.root).tolist()) == list(range(200))
    for v in range(m, 2 * m - 1):
        a, b = tree.children[v]
        assert a < v and b < v  # children precede parents
        assert tree.height[a] <= tree.height[v] + 1e-12 and tree.height[b] <= tree.height[v] + 1e-12
