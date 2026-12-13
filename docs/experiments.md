# Experiment log

This is where measurements about the organizer go. One entry per question. An entry stays **PLANNED** until it has been run. Results are copied from a run's output, never typed from memory.

Terms used here are defined in [how-it-works.md](how-it-works.md). Run everything with the same seed and embedder unless the entry says otherwise.

## Entry template

```
### E<number>: <short title>            STATUS: PLANNED | RUNNING | DONE | ABANDONED
Date:        YYYY-MM-DD (date of the run, not of planning)
Question:    one sentence. What do I want to know?
Hypothesis:  what I expect, and why, written before running.
Setup:       what changes (the one variable), what stays fixed, the exact command or script, git commit.
Dataset:     synthetic / 20NG / DBpedia (+ sample size and seed)
Metric:      which number decides it (e.g. AMI at the fine level), and the comparison.
Result:      table of numbers, copied from the output file (path to the file).
Timings:     wall time and peak memory, so odd runs stand out.
Learned:     2-4 sentences. Was the hypothesis right? What changes because of it?
```

Rules:
- Change one thing per experiment.
- Write the hypothesis before the run.
- Keep runs that disagree with the hypothesis.
- If a number looks wrong, write that down too. Don't delete it.

---

## Ablations

An *ablation* switches off or swaps one part of the method to see how much that part contributes.

### E1: Title weighting: off vs fixed vs similarity-based            STATUS: PLANNED
Date:        –
Question:    Does weighting the title by how well it finds its own body (similarity-based) beat ignoring the title or giving it a fixed weight?
Hypothesis:  Similarity-based ≥ fixed > off when 30% of titles are junk, because a fixed weight also trusts bad titles that pass the junk filter.
Setup:       Three settings of the title/body blend (how-it-works.md, step 3):
             - off: `title_mode="body"` (exists today)
             - fixed: α = 0.3 for every title that passes the junk gate. **This mode does not exist in the code yet.** Today `blend` always multiplies by the self-retrieval score s. It needs a new `title_mode` (a harness option, not a behaviour change).
             - similarity-based: `title_mode="blend"`, `title_weight=0.3` (the default)
             Also record `concat` and `gated_concat`, which the harness already computes.
             Run each on clean titles and with 30% junk titles (`corrupt_titles(..., 0.3)`).
Dataset:     20NG (all) and DBpedia (5,000, seed 0). Synthetic as a sanity check only, because the hashing embedder does not represent meaning.
Metric:      pair-F1 and AMI at the finest matched level. Main comparison: the 30%-junk column.
Result:      –
Timings:     –
Learned:     –

### E2: Linkage method: Ward vs average vs complete            STATUS: PLANNED
Date:        –
Question:    Which linkage builds the best tree for our cuts?
Hypothesis:  Ward gives the most even folder sizes and the best AMI. Average linkage, which the design names, gives a few large folders plus many small ones.
Setup:       `Prefs.linkage` = "ward" (current default), "average", "complete". The type hint lists only ward and average, but SciPy accepts "complete" too. Everything else stays at defaults.
             Note: the code feeds Ward a distance of `1 − cosine` (further shrunk by folder and link pull). Textbook Ward expects Euclidean distances. Record this in the result, and also try Ward on `sqrt(2·(1 − cos))`, the true Euclidean distance between unit vectors (needs a one-line harness option).
Dataset:     synthetic, 20NG, DBpedia
Metric:      AMI at every matched level; median and largest leaf size; seed-stability ARI.
Result:      –
Timings:     –
Learned:     –

### E3: Folder-pull strength (departure)            STATUS: PLANNED
Date:        –
Question:    How does the pull from existing folders trade "keep my structure" against "fix misfiled notes"?
Hypothesis:  Re-homing of misfiled notes falls steeply somewhere between 0.3 and 0.5. The code comment says 0.5 re-homed only 31% on synthetic. Keeping correctly filed notes is near 100% everywhere.
Setup:       `Prefs.folder_weight` = 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0. Departure "blend" otherwise.
Dataset:     synthetic: the only dataset with source folders. Its folders follow the coarse topic for 85% of notes (`folder_noise=0.15`). 20NG and DBpedia have no folders, so for them a fake folder layout would have to be generated first (planned, not built).
Metric:      share of misfiled notes re-homed; share of correctly filed notes kept; AMI at the fine level.
Result:      –
Timings:     –
Learned:     –

### E4: Micro-cluster size            STATUS: PLANNED
Date:        –
Question:    How small must micro-clusters be before quality stops improving, and what do they cost in memory and time?
Hypothesis:  Size 4 (current) and size 1 (no micro-clusters) give the same AMI within 0.01, and size 16 or more loses quality.
Setup:       `Prefs.micro_size` = 2, 4, 8, 16, 32 with `direct_limit=4000`. Plus one run with `direct_limit` above the corpus size (no micro-clusters) where memory allows.
             Note: the linkage treats each micro-cluster as one point, whatever its size, so Ward's size weighting sees units, not notes. Record this.
Dataset:     20NG (18,846 notes; the only set far above 4,000) and DBpedia (5,000)
Metric:      AMI at every matched level; seed-stability ARI, which only means something when micro-clusters are used; wall time; peak memory.
Result:      –
Timings:     –
Learned:     –

---

## Baselines

A *baseline* is a simple, standard method. If the organizer can't beat it, its extra machinery isn't earning its place.

### E5: Flat k-means at each preset level            STATUS: PLANNED
Date:        –
Question:    At each preset level, does the tree's cut match the gold labels at least as well as flat k-means with the same number of clusters?
Hypothesis:  The tree wins or ties at the coarse levels and may lose at the finest level, where k-means optimizes directly. The synthetic fine-level gate already shows this on Linux.
Setup:       For every preset (conservative, balanced, liberal) and every gold level, run k-means on the same vectors with k = the number of folders we produced. Use 10 seeds, not the 1 the harness uses today, and report mean, min and max. That shows how much k-means varies on its own, which is the step-2 CI question.
             Today the harness compares only at the "matched" levels (20NG: top↔coarse, conservative↔fine; DBpedia: top↔l1, conservative↔l2, balanced↔l3), with one k-means seed and `n_init=3`.
Dataset:     20NG, DBpedia
Metric:      AMI and pair-F1, our score vs the k-means mean and range.
Result:      –
Timings:     –
Learned:     –

### E6: BERTopic defaults at each preset level            STATUS: PLANNED
Date:        –
Question:    Does the organizer beat BERTopic, a popular topic-modelling library, with its default settings?
Hypothesis:  BERTopic gets similar AMI at its own number of topics but puts a large share of notes in its "outlier" topic (−1), which the organizer would have to place.
Setup:       BERTopic is **not installed and not in the harness**. Its documented pipeline is UMAP → HDBSCAN → c-TF-IDF. Give it our precomputed bge-small vectors so both use the same embeddings.
             Check its dependencies before installing; it may pull in PyTorch through sentence-transformers. Keep it in a separate optional extra so the default install stays light (design principle 6).
             Score it twice: as is, and after reducing it to our k (`reduce_topics`), with outliers as their own cluster.
Dataset:     20NG, DBpedia
Metric:      AMI and pair-F1 at each level; share of notes in BERTopic's outlier topic; wall time.
Result:      –
Timings:     –
Learned:     –

---

## Stability

### E7: How many existing notes move when new ones arrive            STATUS: PLANNED
Date:        –
Question:    If I add 10% or 25% new notes, how many notes that were already placed change folder?
Hypothesis:  In incremental mode the answer is 0% by construction (see below). In a full replan it is 5–15% at 10% new notes, and more at 25%.
Setup:       The current "churn" gate holds out 10%, plans the rest, then adds them back in **incremental** mode. Incremental mode never moves an existing note (`_incremental` copies every prior placement), so the gate always reads 0.0%. It tests the code path, not stability.
             The meaningful number is the **replan** move share. The harness already computes it as `details.replan_moved_share`, but it isn't a gate. Measure:
             - incremental, 10% and 25%: expected 0%, as a check
             - replan, 10% and 25%: folder ids carried over by Jaccard + Hungarian matching
             - also: how many of the new notes land in `_Unsorted` in incremental mode
Dataset:     synthetic, 20NG, DBpedia; hold-outs drawn with 3 seeds each
Metric:      share of previously placed notes whose home folder id changed; `_Unsorted` share of new notes.
Result:      –
Timings:     –
Learned:     –

### E9: Why does the synthetic quality gate fail, and can the tree beat k-means?            STATUS: DONE
Date:        2026-12-14
Question:    CI fails "Quality balanced vs gold 'fine'" on synthetic data (0.940 vs k-means 0.958). Is the k-means baseline platform-dependent? Do simple changes to the tree close the gap?
Hypothesis:  (the working assumption going in) k-means differs between Windows and Linux, and refining the tree's folders k-means-style closes most of the gap.
Setup:       `experiments/e9_tree_vs_kmeans.py`, at commit 0cdc7fa. Core notes only, so the numbers differ slightly from the harness, which also scores title-only notes and duplicates. Matched levels as in the harness. k-means: k = our folder count, `n_init=3`, seeds 0–9.
             Variants:
             - ward (current)
             - ward + refine: top-down, reassign each note to the nearest centroid among the children of its parent, 10 rounds per level; nesting preserved
             - average linkage
             - Ward on √(2·(1−cos)), the true Euclidean distance between unit vectors
             Also: the full synthetic gate set with `linkage="average"`.
Dataset:     synthetic (533, hashing embedder), DBpedia (5,000, bge-small), 20NG (18,846, bge-small)
Metric:      AMI at each matched level, ours vs k-means at seed 0 and the 10-seed mean [min, max].
Result:
  Platform: the current code gives 0.940 vs 0.958 **on Windows too**, the same as every CI run (Python 3.11 and 3.13). The earlier local "0.938 vs 0.936" could not be reproduced; where it came from is unclear.

  | Dataset, level | k | k-means seed 0 | k-means 10 seeds: mean [min, max] | ward (current) | ward + refine | average | Ward on Euclid |
  |---|---|---|---|---|---|---|---|
  | synthetic, top~coarse | 6 | 0.897 | 0.896 [0.896, 0.897] | 0.896 | 0.896 | 0.896 | 0.896 |
  | synthetic, balanced~fine | 20 | 0.924 | 0.934 [0.923, 0.956] | 0.941 | 0.941 | 1.000 (k=12) | 0.908 (k=23) |
  | DBpedia, top~l1 | 9 | 0.358 | 0.346 [0.323, 0.359] | 0.331 | **0.362** | 0.000 (k=3) | 0.340 |
  | DBpedia, conservative~l2 | 75 | 0.577 | 0.575 [0.561, 0.584] | 0.542 | 0.550 (k=74) | 0.168 (k=46) | 0.531 (k=74) |
  | DBpedia, balanced~l3 | 169 | 0.560 | 0.550 [0.538, 0.561] | 0.534 | 0.542 (k=150) | 0.427 (k=113) | 0.529 (k=164) |
  | 20NG, top~coarse | 8 | 0.522 | 0.518 [0.515, 0.522] | 0.500 | 0.516 | 0.000 (k=1) | 0.500 |
  | 20NG, conservative~fine | 23 | 0.588 | 0.586 [0.579, 0.593] | 0.586 | 0.577 | 0.002 (k=10) | 0.572 |

  Full synthetic gates with average linkage: all 15 pass. Balanced~fine is 1.000 vs 0.967 at k=12. Balanced has 16 folders instead of 22 and Liberal 21 instead of 37, with a median Liberal folder of 33 notes against 9.
Timings:     synthetic 6 s; DBpedia + 20NG 118 s (cached vectors).
Learned:
  - The hypothesis was wrong about platforms. The baseline is one k-means draw, and on synthetic data k-means alone spans 0.923–0.956 over 10 seeds. Our 0.941 is above the k-means mean but below its luckiest seeds. On real data k-means varies much less (about ±0.01).
  - Average linkage is perfect on synthetic and **collapses on real text**: one or three giant folders (AMI ≈ 0). The synthetic set can reward methods that fail on real data.
  - Refinement helps the top level: on DBpedia it beats every k-means seed, and on 20NG it is within 0.002 of the k-means mean. It helps a little at finer DBpedia levels, but not enough to reach k-means, and slightly hurts 20NG's fine level. It also empties some folders (k drops from 169 to 150).
  - On DBpedia the tree is 0.015–0.033 AMI below k-means at every level, whatever the variant. None of these changes closes that.

### E10: Faster embedding models            STATUS: DONE
Date:        2026-12-14
Question:    Can a faster embedder replace bge-small (512 tokens) without losing organizer quality?
Hypothesis:  (stated before the run) cutting bge-small to 256 tokens is about 2× faster at little cost. MiniLM is faster but a bit worse. Static embeddings are far faster and clearly worse.
Setup:       `experiments/e10_embedder_benchmark.py`, at commit f9d588b. A seeded 1,000-post 20NG sample (977 non-empty bodies). Uncached embedding of the bodies, timed after a 32-text warm-up, batch 16, CPU. Then `organize_presets` with 20NG-scaled levels and AMI of the Conservative plan. One run per model; AMI noise across samples was not measured.
Dataset:     20NG, 1,000 posts, seed 0
Metric:      bodies per second; AMI top~coarse and conservative~fine
Result:

  | Model | Bodies/s | Speed vs bge 512 | AMI top~coarse | AMI cons~fine |
  |---|---|---|---|---|
  | bge-small-en-v1.5, 512 tokens (current) | 5.4 | 1× | 0.491 (k=8) | 0.521 (k=23) |
  | bge-small-en-v1.5, cut to 256 tokens | 12.2 | 2.3× | 0.474 (k=8) | 0.528 (k=23) |
  | all-MiniLM-L6-v2 (256 tokens) | 28.3 | 5.2× | 0.424 (k=7) | 0.465 (k=22) |
  | snowflake-arctic-embed-xs | 11.7 | 2.2× | 0.434 (k=8) | 0.467 (k=22) |
  | potion-base-8M (static) | 4,041 | ~750× | 0.347 (k=8) | 0.370 (k=24) |

Timings:     977 s wall in total, including about 3 minutes downloading three models. Peak 2.73 GB. 5.4 bodies/s for bge-512 matches the full 20NG run (4–7/s).
Learned:
  - The hypothesis held. Cutting bge-small to 256 tokens more than doubles speed with no clear quality loss: −0.017 and +0.007 AMI, which is likely within the noise of one 1,000-post sample (unmeasured).
  - MiniLM and arctic-xs are faster than bge-512 but lose about 0.05–0.07 AMI.
  - The static model is near-instant but loses about 0.15.
  - 20NG posts are long. On short notes the gap between 512 and 256 tokens should shrink further (unmeasured).
  - Next: repeat on 3 samples and on DBpedia before changing anything. The design (§8.2) names bge-small, so a switch is an owner decision.

---

## Structure checks

### E8: Nesting on every dataset and every departure            STATUS: PLANNED
Date:        –
Question:    Is every Liberal folder inside one Balanced folder, and every Balanced folder inside one Conservative folder, everywhere?
Hypothesis:  0 violations for clustered notes, because the levels are cut from one tree, each inside the previous level's pieces (how-it-works.md, step 7). Already known to be false overall: the 2026-12-14 20NG gate run found 115 violations, all caused by title-only notes placed separately per preset. So this experiment should report clustered and title-only notes separately.
Setup:       `nesting_violations(liberal, balanced)`, `nesting_violations(balanced, conservative)` and also `nesting_violations(liberal, conservative)`. Departure keep, blend and rebuild. With and without micro-clusters. The harness gate checks only the first two, at the default departure.
             Note: the check covers topic folders only. Journal and `_Unsorted` are excluded.
Dataset:     synthetic, 20NG, DBpedia
Metric:      number of violating folders (must be 0).
Result:      –
Timings:     –
Learned:     –
