from corpus.eval.metrics import pairwise_prf


def test_pairwise_prf_perfect():
    assert pairwise_prf([1, 1, 2, 2], ["a", "a", "b", "b"]) == (1.0, 1.0, 1.0)


def test_pairwise_prf_all_in_one_cluster():
    # 6 predicted pairs, 2 of them correct; 2 gold pairs, both found.
    p, r, f = pairwise_prf([1, 1, 1, 1], ["a", "a", "b", "b"])
    assert (round(p, 3), r) == (0.333, 1.0)
    assert round(f, 3) == 0.5
