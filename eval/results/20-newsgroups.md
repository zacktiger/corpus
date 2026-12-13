### 20 Newsgroups  (18846 documents, embedder `bge-small-en-v1.5`)

| Gate | Result | Value | Threshold |
|---|---|---|---|
| Speed: all three presets, per 10k documents (cached vectors) | PASS | 10.2 s | < 120 s |
| Nesting: finer folders sit inside one coarser folder | **FAIL** | 115 violations | 0 |
| Monotonic: folder count C < B < L | PASS | 23 < 68 < 205 | strict |
| Folder names: <= 40 chars, legal, unique among siblings | PASS | 0 bad | 0 |
| _Unsorted share | PASS | 2.0% | <= 10% |
| Deterministic: shuffled input gives byte-identical plans | PASS | True | True |
| Seed stability (ARI, balanced) | **FAIL** | 0.395 | >= 0.9 |
| Churn: +10% new files (incremental) moves existing files | PASS | 0.0% | <= 5% |
| Quality top vs gold 'coarse': AMI vs k-means (k=8) | **FAIL** | 0.495 vs 0.515 | >= k-means |
| Quality conservative vs gold 'fine': AMI vs k-means (k=23) | PASS | 0.581 vs 0.581 | >= k-means |
| Junk-title robustness (blend): pair-F1 lost with 30% junk titles | PASS | -1.0 pts | <= 3 pts |
| Title blend >= concat baseline (pair-F1, 30% junk) | **FAIL** | 0.359 vs 0.373 | >= concat (0.5 pt tolerance) |
