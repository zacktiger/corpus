### DBpedia Classes  (5000 documents, embedder `bge-small-en-v1.5`)

| Gate | Result | Value | Threshold |
|---|---|---|---|
| Speed: all three presets, per 10k documents (cached vectors) | PASS | 7.2 s | < 120 s |
| Nesting: finer folders sit inside one coarser folder | PASS | 0 violations | 0 |
| Monotonic: folder count C < B < L | PASS | 76 < 172 < 294 | strict |
| Folder names: <= 40 chars, legal, unique among siblings | PASS | 0 bad | 0 |
| _Unsorted share | PASS | 0.1% | <= 10% |
| Deterministic: shuffled input gives byte-identical plans | PASS | True | True |
| Seed stability (ARI, balanced, seeds 0 vs 1) | info (misses) | 0.444 | >= 0.9 (reported only) |
| Robustness: drop 10% of documents, ARI on the rest (balanced, mean of 3 draws) | PASS | 0.424 (k=172) vs k-means 0.374 (k=227) | >= flat k-means at the Balanced target k |
| Churn: +10% new files (incremental) moves existing files | PASS | 0.0% | <= 5% |
| Quality top vs gold 'l1': AMI (our k=10) vs k-means mean of 10 seeds at gold k=9 | **FAIL** | 0.343 vs 0.350 (k-means range 0.337-0.361) | >= k-means mean at gold k |
| Quality conservative vs gold 'l2': AMI (our k=76) vs k-means mean of 10 seeds at gold k=70 | **FAIL** | 0.600 vs 0.618 (k-means range 0.607-0.631) | >= k-means mean at gold k |
| Quality balanced vs gold 'l3': AMI (our k=172) vs k-means mean of 10 seeds at gold k=219 | PASS | 0.634 vs 0.627 (k-means range 0.609-0.638) | >= k-means mean at gold k |
| Junk-title robustness (gated_concat): pair-F1 lost with 30% junk titles | PASS | 1.4 pts | <= 3 pts |
| Titles help: gated_concat >= body-only (pair-F1, 30% junk) | **FAIL** | 0.261 vs 0.283 | >= body-only (0.5 pt tolerance) |
| Title modes, AMI clean / 30% junk | info (meets) | blend 0.534/0.566; concat 0.625/0.642; gated_concat 0.634/0.626; body 0.639/0.639 | reported only |
