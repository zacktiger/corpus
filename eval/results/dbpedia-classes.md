### DBpedia Classes  (5000 documents, embedder `bge-small-en-v1.5`)

| Gate | Result | Value | Threshold |
|---|---|---|---|
| Speed: all three presets, per 10k documents (cached vectors) | PASS | 7.8 s | < 120 s |
| Nesting: finer folders sit inside one coarser folder | PASS | 0 violations | 0 |
| Monotonic: folder count C < B < L | PASS | 76 < 172 < 294 | strict |
| Folder names: <= 40 chars, legal, unique among siblings | PASS | 0 bad | 0 |
| _Unsorted share | PASS | 0.1% | <= 10% |
| Deterministic: shuffled input gives byte-identical plans | PASS | True | True |
| Seed stability (ARI, balanced, seeds 0 vs 1) | info (misses) | 0.444 | >= 0.9 (reported only) |
| Robustness: drop 10% of documents, ARI on the rest (balanced, mean of 3 draws) | **FAIL** | 0.424 vs k-means 0.426 | >= flat k-means |
| Churn: +10% new files (incremental) moves existing files | PASS | 0.0% | <= 5% |
| Quality top vs gold 'l1': AMI vs k-means mean of 10 seeds (k=10) | **FAIL** | 0.343 vs 0.348 (k-means range 0.339-0.357) | >= k-means mean |
| Quality conservative vs gold 'l2': AMI vs k-means mean of 10 seeds (k=76) | **FAIL** | 0.600 vs 0.613 (k-means range 0.601-0.624) | >= k-means mean |
| Quality balanced vs gold 'l3': AMI vs k-means mean of 10 seeds (k=172) | **FAIL** | 0.634 vs 0.653 (k-means range 0.646-0.660) | >= k-means mean |
| Junk-title robustness (gated_concat): pair-F1 lost with 30% junk titles | PASS | 1.4 pts | <= 3 pts |
| Titles help: gated_concat >= body-only (pair-F1, 30% junk) | **FAIL** | 0.261 vs 0.283 | >= body-only (0.5 pt tolerance) |
| Title modes, AMI clean / 30% junk | info (meets) | blend 0.534/0.566; concat 0.625/0.642; gated_concat 0.634/0.626; body 0.639/0.639 | reported only |
