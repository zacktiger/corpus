### 20 Newsgroups  (18846 documents, embedder `bge-small-en-v1.5`)

| Gate | Result | Value | Threshold |
|---|---|---|---|
| Speed: all three presets, per 10k documents (cached vectors) | PASS | 8.8 s | < 120 s |
| Nesting: finer folders sit inside one coarser folder | PASS | 0 violations | 0 |
| Monotonic: folder count C < B < L | PASS | 23 < 68 < 205 | strict |
| Folder names: <= 40 chars, legal, unique among siblings | PASS | 0 bad | 0 |
| _Unsorted share | PASS | 2.0% | <= 10% |
| Deterministic: shuffled input gives byte-identical plans | PASS | True | True |
| Seed stability (ARI, balanced) | **FAIL** | 0.393 | >= 0.9 |
| Churn: +10% new files (incremental) moves existing files | PASS | 0.0% | <= 5% |
| Quality top vs gold 'coarse': AMI vs k-means mean of 10 seeds (k=8) | **FAIL** | 0.496 vs 0.508 (k-means range 0.482-0.515) | >= k-means mean |
| Quality conservative vs gold 'fine': AMI vs k-means mean of 10 seeds (k=23) | PASS | 0.584 vs 0.579 (k-means range 0.575-0.582) | >= k-means mean |
| Junk-title robustness (blend): pair-F1 lost with 30% junk titles | PASS | -1.0 pts | <= 3 pts |
| Title blend >= concat baseline (pair-F1, 30% junk) | **FAIL** | 0.359 vs 0.372 | >= concat (0.5 pt tolerance) |
