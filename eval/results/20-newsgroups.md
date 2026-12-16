### 20 Newsgroups  (18846 documents, embedder `bge-small-en-v1.5`)

| Gate | Result | Value | Threshold |
|---|---|---|---|
| Speed: all three presets, per 10k documents (cached vectors) | PASS | 8.5 s | < 120 s |
| Nesting: finer folders sit inside one coarser folder | PASS | 0 violations | 0 |
| Monotonic: folder count C < B < L | PASS | 22 < 69 < 208 | strict |
| Folder names: <= 40 chars, legal, unique among siblings | PASS | 0 bad | 0 |
| _Unsorted share | PASS | 0.6% | <= 10% |
| Deterministic: shuffled input gives byte-identical plans | PASS | True | True |
| Seed stability (ARI, balanced, seeds 0 vs 1) | info (misses) | 0.394 | >= 0.9 (reported only) |
| Robustness: drop 10% of documents, ARI on the rest (balanced, mean of 3 draws) | **FAIL** | 0.403 (k=69) vs k-means 0.610 (k=60) | >= flat k-means at the Balanced target k |
| Churn: +10% new files (incremental) moves existing files | PASS | 0.0% | <= 5% |
| Quality top vs gold 'coarse': AMI (our k=8) vs k-means mean of 10 seeds at gold k=7 | PASS | 0.553 vs 0.530 (k-means range 0.527-0.554) | >= k-means mean at gold k |
| Quality conservative vs gold 'fine': AMI (our k=22) vs k-means mean of 10 seeds at gold k=20 | **FAIL** | 0.633 vs 0.636 (k-means range 0.629-0.643) | >= k-means mean at gold k |
| Junk-title robustness (gated_concat): pair-F1 lost with 30% junk titles | PASS | 1.0 pts | <= 3 pts |
| Titles help: gated_concat >= body-only (pair-F1, 30% junk) | PASS | 0.381 vs 0.360 | >= body-only (0.5 pt tolerance) |
| Title modes, AMI clean / 30% junk | info (meets) | blend 0.513/0.519; concat 0.580/0.562; gated_concat 0.580/0.554; body 0.503/0.503 | reported only |
