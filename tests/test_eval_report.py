from corpus.eval.run import Report


def test_info_rows_never_fail_a_report():
    rep = Report("x", 1, "hashing")
    rep.add("structural", True, 0, "0")
    rep.add("quality, reported only", False, "0.1 vs 0.2", ">= k-means mean", info=True)
    assert rep.passed
    assert "info (misses)" in rep.markdown()
    rep.add("gated", False, 1, "0")
    assert not rep.passed
