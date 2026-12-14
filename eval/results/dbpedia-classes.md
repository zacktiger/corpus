### DBpedia Classes  (5000 documents, embedder `bge-small-en-v1.5`)

| Gate | Result | Value | Threshold |
|---|---|---|---|
| Speed: all three presets, per 10k documents (cached vectors) | PASS | 7.0 s | < 120 s |
| Nesting: finer folders sit inside one coarser folder | PASS | 0 violations | 0 |
| Monotonic: folder count C < B < L | PASS | 75 < 169 < 300 | strict |
| Folder names: <= 40 chars, legal, unique among siblings | PASS | 0 bad | 0 |
| _Unsorted share | PASS | 0.0% | <= 10% |
| Deterministic: shuffled input gives byte-identical plans | PASS | True | True |
| Seed stability (ARI, balanced, seeds 0 vs 1) | info (misses) | 0.372 | >= 0.9 (reported only) |
| Robustness: drop 10% of documents, ARI on the rest (balanced, mean of 3 draws) | PASS | 0.374 vs k-means 0.370 | >= flat k-means |
| Churn: +10% new files (incremental) moves existing files | PASS | 0.0% | <= 5% |
| Quality top vs gold 'l1': AMI vs k-means mean of 10 seeds (k=9) | **FAIL** | 0.331 vs 0.346 (k-means range 0.323-0.359) | >= k-means mean |
| Quality conservative vs gold 'l2': AMI vs k-means mean of 10 seeds (k=75) | **FAIL** | 0.542 vs 0.575 (k-means range 0.561-0.584) | >= k-means mean |
| Quality balanced vs gold 'l3': AMI vs k-means mean of 10 seeds (k=169) | **FAIL** | 0.534 vs 0.550 (k-means range 0.538-0.561) | >= k-means mean |
| Junk-title robustness (blend): pair-F1 lost with 30% junk titles | PASS | -4.0 pts | <= 3 pts |
| Title blend >= concat baseline (pair-F1, 30% junk) | **FAIL** | 0.239 vs 0.280 | >= concat (0.5 pt tolerance) |
