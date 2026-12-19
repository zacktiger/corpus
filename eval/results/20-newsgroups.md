### 20 Newsgroups  (18846 documents, embedder `bge-small-en-v1.5`)

| Gate | Result | Value | Threshold |
|---|---|---|---|
| Speed: all three presets, per 10k documents (cached vectors) | PASS | 8.0 s | < 120 s |
| Nesting: finer folders sit inside one coarser folder | PASS | 0 violations | 0 |
| Monotonic: folder count C < B < L | PASS | 21 < 69 < 210 | strict |
| Folder names: <= 40 chars, legal, unique among siblings | PASS | 0 bad | 0 |
| _Unsorted share | PASS | 0.6% | <= 10% |
| Deterministic: shuffled input gives byte-identical plans | PASS | True | True |
| Seed stability (ARI, balanced, seeds 0 vs 1) | info (misses) | 0.452 | >= 0.9 (reported only) |
| Robustness: drop 10% of documents, ARI on the rest (balanced, mean of 3 draws) | **FAIL** | 0.470 (k=69) vs k-means 0.610 (k=60) | >= flat k-means at the Balanced target k |
| Churn: +10% new files (incremental) moves existing files | PASS | 0.0% | <= 5% |
| Quality top vs gold 'coarse': AMI (our k=8) vs k-means mean of 10 seeds at gold k=7 | PASS | 0.582 vs 0.530 (k-means range 0.527-0.554) | >= k-means mean at gold k |
| Quality conservative vs gold 'fine': AMI (our k=21) vs k-means mean of 10 seeds at gold k=20 | PASS | 0.650 vs 0.636 (k-means range 0.629-0.643) | >= k-means mean at gold k |
| Junk-title robustness (gated_concat): pair-F1 lost with 30% junk titles | PASS | 0.8 pts | <= 3 pts |
| Titles help: gated_concat >= body-only (pair-F1, 30% junk) | PASS | 0.382 vs 0.367 | >= body-only (0.5 pt tolerance) |
| Title modes, AMI clean / 30% junk | info (meets) | blend 0.523/0.556; concat 0.610/0.555; gated_concat 0.581/0.559; body 0.526/0.526 | reported only |
