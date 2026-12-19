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

### E4: Micro-clusters and seed stability            STATUS: DONE
Date:        2026-12-14
Question:    Why does the seed-stability gate fail (ARI 0.393 on 20NG, 0.372 on DBpedia, gate ≥ 0.9)? Does changing the micro-clusters fix it, and what does it cost?
Hypothesis:  (written before the run)
             1. The instability comes from the micro-clusters, not the tree. Building directly on notes uses no seed, so it must read 1.000.
             2. Mini-batch k-means is the noisy part. Full k-means or more starts raise ARI a lot; bigger micro-clusters raise it less and cost quality.
Setup:       `experiments/e4_seed_stability.py` (main run, then the `followup` argument), at commit 6a94974.
             - Main run: Balanced plan built with seeds 0, 1 and 2, giving mean and min ARI over the 3 pairs. AMI vs gold at one level (DBpedia balanced~l3, 20NG conservative~fine), mean over seeds. Harness levels; departure blend.
             - Follow-up: (a) flat k-means at the same k, ARI across seeds 0–2. (b) Robustness: drop a random 10% of notes (3 draws), rebuild, and measure ARI on the notes both plans share. Done for the current method, for flat k-means, and on DBpedia also for the direct build.
             The direct build on 20NG wasn't run: its 18k × 18k distance matrix alone needs ~2.6 GB, with 2.5–3.5 GB free.
Dataset:     DBpedia (5,000), 20NG (18,846); cached bge-small vectors
Metric:      ARI across seeds; ARI after dropping 10%; AMI; seconds per build
Result:

  Main run (ARI across seeds 0–2, Balanced leaves):

  | Variant | DBpedia ARI mean (min) | DBpedia AMI | DBpedia units, s/build | 20NG ARI mean (min) | 20NG AMI | 20NG units, s/build |
  |---|---|---|---|---|---|---|
  | micro 4, mini-batch, n_init 3 (current) | 0.384 (0.371) | 0.541 | 1,201, 4.6 s | 0.408 (0.393) | 0.571 | 4,332, 20.8 s |
  | micro 2 | 0.234 (0.217) | 0.501 | 2,136, 7.3 s | 0.379 (0.372) | 0.568 | 8,483, 77.6 s |
  | micro 8 | 0.422 (0.400) | 0.563 | 625, 3.0 s | 0.413 (0.403) | 0.571 | 2,228, 14.4 s |
  | micro 16 | 0.367 (0.351) | 0.561 | 312, 2.5 s | 0.407 (0.394) | 0.571 | 1,122, 11.3 s |
  | micro 32 | 0.374 (0.357) | 0.563 | 156, 2.0 s | 0.437 (0.422) | 0.577 | 561, 9.5 s |
  | micro 4, mini-batch, n_init 10 | 0.319 (0.305) | 0.536 | 1,185, 9.9 s | 0.358 (0.354) | 0.558 | 4,309, 43.4 s |
  | micro 4, full k-means | 0.435 (0.432) | 0.525 | 1,250, 4.4 s | 0.420 (0.398) | 0.565 | 4,489, 43.8 s |
  | micro 16, full k-means | 0.307 (0.306) | 0.504 | 312, 2.5 s | 0.407 (0.403) | 0.573 | 1,122, 17.1 s |
  | no micro-clusters (direct) | 1.000 (1.000) | 0.510 | 5,000, 2.9 s | not run (memory) | | |

  Follow-up:

  | | DBpedia (Balanced k = 169) | 20NG (Balanced k = 68) |
  |---|---|---|
  | flat k-means, ARI across seeds 0–2 | 0.377 (min 0.371) | 0.532 (min 0.512) |
  | drop 10% of notes, ARI on the rest: current method | 0.374 | 0.388 |
  | drop 10%: direct build (no micro-clusters) | 0.516 | not run |
  | drop 10%: flat k-means, same seed | 0.382 | 0.538 |

Timings:     main run 843 s wall, peak 3.92 GB; follow-up 157 s. The script prints its "wall" line before the follow-up section, so ignore that line in follow-up mode.
Learned:
  - **Hypothesis 1 held**, trivially: the direct build has no randomness. Hypothesis 2 was **wrong**. No micro-cluster setting (size 2 to 32, 3 or 10 starts, mini-batch or full k-means) gets above 0.44. More starts made it *worse*.
  - **The ≥ 0.9 target is far above what flat k-means reaches on the same data**: 0.38 on DBpedia and 0.53 on 20NG at these folder counts. At 169 or 68 folders these datasets have no single stable split. The 0.9 was a guess (§9) and looks unreachable for any method with random starts. A deterministic method passes it without being robust.
  - **What a user feels is robustness**: how much the plan changes when notes are added or removed. There, the current method equals k-means on DBpedia (0.374 vs 0.382) but is clearly worse on 20NG (0.388 vs 0.538). The direct build is the most robust on DBpedia (0.516) but scores lower AMI (0.510 vs 0.541).
  - Side finding: micro-clusters of 8 or more notes are faster and score **higher** AMI than size 4. On DBpedia, 0.563 is above the k-means mean of 0.550 at balanced~l3. This is a lead for the quality gate, measured here on 3 seeds only.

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

### E11: Full gate suite at micro-cluster sizes 8, 16, 32            STATUS: DONE
Date:        2026-12-15
Question:    E4 found micro-clusters of 8+ notes scored higher AMI on DBpedia. Does a bigger size pass more stage-0 gates than today's 4?
Hypothesis:  (written before the run) A size wins only if it passes more gates than size 4 and breaks none that pass today. Gains smaller than the k-means seed range are noise.
Setup:       `experiments/e11_micro_size_gates.py`, the same `evaluate` call and levels as the CLI. Only `Prefs.micro_size` changes; seed 0, at commit 09c9762. Size 4 is the committed `eval/results`.
Dataset:     DBpedia (5,000), 20NG (18,846); cached bge-small vectors
Metric:      every gate. Note: the k-means baselines use k = the folder count we produce, so they move with the size too.
Result:      Gated failures (seed ARI is info only):

  | Gate | size 4 (now) | size 8 | size 16 | size 32 |
  |---|---|---|---|---|
  | DBpedia robustness (ours vs k-means) | PASS 0.374 vs 0.370 | PASS 0.412 vs 0.411 | FAIL 0.359 vs 0.373 | FAIL 0.382 vs 0.396 |
  | DBpedia quality top | FAIL 0.331 vs 0.346 | FAIL 0.329 vs 0.346 | FAIL 0.342 vs 0.346 | PASS 0.370 vs 0.338 |
  | DBpedia quality conservative | FAIL 0.542 vs 0.575 | FAIL 0.569 vs 0.573 | FAIL 0.554 vs 0.564 | FAIL 0.552 vs 0.579 |
  | DBpedia quality balanced | FAIL 0.534 vs 0.550 | FAIL 0.570 vs 0.575 | PASS 0.568 vs 0.554 | PASS 0.572 vs 0.564 |
  | DBpedia title blend vs concat | FAIL 0.239 vs 0.280 | FAIL 0.257 vs 0.294 | FAIL 0.310 vs 0.416 | FAIL 0.357 vs 0.403 |
  | 20NG robustness | FAIL 0.388 vs 0.539 | FAIL 0.433 vs 0.579 | FAIL 0.429 vs 0.528 | FAIL 0.454 vs 0.583 |
  | 20NG quality top | FAIL 0.496 vs 0.508 | PASS 0.536 vs 0.508 | FAIL 0.495 vs 0.508 | FAIL 0.505 vs 0.508 |
  | 20NG quality conservative | PASS 0.584 vs 0.579 | FAIL 0.577 vs 0.583 | FAIL 0.580 vs 0.585 | PASS 0.586 vs 0.579 |
  | 20NG title blend vs concat | FAIL 0.359 vs 0.372 | FAIL 0.354 vs 0.391 | FAIL 0.372 vs 0.396 | PASS 0.371 vs 0.370 |
  | **Gated failures (of 14)** | **7** | **7** | **8** | **5** |
  | Folder counts C < B < L, DBpedia | 75 < 169 < 300 | 69 < 128 < 307 | 40 < 172 < 239 | 66 < 147 < **148** |
  | Seed ARI (info), DBpedia / 20NG | 0.372 / 0.393 | 0.430 / 0.403 | 0.364 / 0.394 | 0.357 / 0.433 |

  Nesting 0, `_Unsorted` and names passed at every size.
Timings:     529 s wall for the 6 runs, peak 2.06 GB. Per run: 20NG 158 / 128 / 113 s (size 4: 308 s), DBpedia 50 / 41 / 35 s (size 4: 80 s). Faster as units shrink, as expected; no anomalies.
Learned:
  - **The hypothesis held: no size is a clean win.** Pass/fail flips from size to size, mostly by less than the k-means seed range, so it is noise, not a trend. Example: 20NG quality top passes at 8, fails at 16.
  - **Size 32 has the fewest failures (5), but it caps granularity.** 5,000 / 32 ≈ 156 micro-clusters, and the tree can't make more leaves than units. So DBpedia Liberal stops at 148 folders, next to Balanced's 147; at size 4 it is 300. It would pass by removing the Liberal preset's room to differ.
  - **20NG robustness fails at every size** (0.43–0.45 vs k-means 0.53–0.58). Its cause is not the micro-cluster size. Unclear what it is; the tree and the cuts are the next suspects.
  - Size 8 matches size 4's failure count, runs about 2× faster and raises robustness on both datasets (DBpedia 0.374 → 0.412, 20NG 0.388 → 0.433). That is one seed only.

### E12: Gates at personal-notes scale (300 and 1,000 notes)            STATUS: DONE
Date:        2026-12-16
Question:    Real note collections are hundreds to a few thousand notes. Below 4,000 notes the organizer builds the tree directly on notes (no micro-clusters, no randomness). How does it do on the stage-0 gates at that size?
Hypothesis:  (written before the run) Robustness should be better than at full size, since the direct build had the best robustness in E4. Quality vs k-means: unclear.
Setup:       `corpus eval organize --dataset {20ng,dbpedia} --limit {300,1000}`, plus synthetic (533 notes), at commit 172ca08 with the new default title mode, gated concat. `--limit` draws a random sample (seed 0). Level sizes scale with n, as at full size.
Dataset:     20NG and DBpedia samples; cached bge-small vectors where available
Metric:      every gate
Result:

  | Gate | 20NG 300 | 20NG 1,000 | DBpedia 300 | DBpedia 1,000 |
  |---|---|---|---|---|
  | Robustness, ours vs k-means | **PASS 0.639 vs 0.346** | **PASS 0.502 vs 0.307** | **PASS 0.636 vs 0.328** | **PASS 0.636 vs 0.376** |
  | Quality top | PASS 0.572 vs 0.513 | FAIL 0.523 vs 0.540 | PASS 0.367 vs 0.295 | FAIL 0.336 vs 0.358 |
  | Quality conservative | PASS 0.603 vs 0.508 | FAIL 0.559 vs 0.588 | PASS 0.367 vs 0.336 | PASS 0.512 vs 0.438 |
  | Quality balanced | – | – | PASS 0.385 vs 0.326 | PASS 0.497 vs 0.407 |
  | Junk-title robustness (≤ 3 pts) | FAIL 6.5 | PASS 2.5 | PASS −2.4 | PASS −0.6 |
  | Titles help (≥ body-only) | PASS 0.379 vs 0.369 | PASS 0.371 vs 0.372 | PASS 0.316 vs 0.295 | FAIL 0.374 vs 0.380 |
  | Monotonic C < B < L | PASS 22 < 55 < 61 | PASS 23 < 74 < 177 | **FAIL 59 < 62 < 62** | PASS 75 < 215 < 217 |
  | Nesting, names, `_Unsorted`, determinism, churn, speed | PASS | PASS | PASS | PASS |

  Synthetic: every gated row passes.

  Title modes, AMI clean / 30% junk:

  | Mode | 20NG 300 | 20NG 1,000 | DBpedia 300 | DBpedia 1,000 |
  |---|---|---|---|---|
  | blend | 0.515 / 0.470 | 0.520 / 0.518 | 0.286 / 0.336 | 0.411 / 0.438 |
  | concat | 0.603 / 0.521 | 0.559 / 0.534 | 0.385 / 0.396 | 0.497 / 0.504 |
  | gated concat | 0.603 / 0.524 | 0.559 / 0.524 | 0.385 / 0.405 | 0.497 / 0.495 |
  | body | 0.490 / 0.490 | 0.519 / 0.519 | 0.385 / 0.385 | 0.508 / 0.508 |

Timings:     synthetic 30 s, DBpedia 21 s and 38 s, 20NG 119 s and 272 s; peak 1.2–2.2 GB. 20NG's small runs are slow for their size. Guess: embedding title + body texts that weren't cached; the progress lines were filtered out, so this is unconfirmed.
Learned:
  - **Robustness at this scale is about twice k-means** (0.50–0.64 vs 0.31–0.38) on every sample. The robustness failure is a large-corpus problem, tied to the micro-cluster path above 4,000 notes.
  - **Quality beats k-means at 300 notes on every level of both datasets**, and at 1,000 on DBpedia's finer levels by a wide margin (0.512 vs 0.438, 0.497 vs 0.407). It fails at 1,000 on 20NG (both levels) and on DBpedia's top level. One sample each, so this is mixed, not a win.
  - **Junk-title robustness can fail *because* titles help.** On 20NG at 300 notes, gated concat loses 6.5 points when 30% of titles become junk, but it still beats body-only (0.524 vs 0.490 AMI). The gate measures how much titles are worth as much as it measures fragility. The blend "passed" this gate at full size partly because it barely used titles.
  - **DBpedia 300 fails monotonic** (Balanced 62 = Liberal 62). Likely a harness calibration artifact, unconfirmed: the levels are set from DBpedia's 219 gold classes, which means folders of about 1 note at 300 notes, and the minimum folder size of 3 stops that.
  - Titles on DBpedia (entity names) still don't help: at 1,000 notes gated concat is 0.6 points below body-only.

### E13: Where does the 20NG plan move when 10% of notes are dropped?            STATUS: DONE
Date:        2026-12-16
Question:    The 20NG robustness gate fails (drop 10% of notes, ARI on the rest 0.403 vs flat k-means 0.565). Which levels move, and which stage causes it: the micro-clusters, the Ward tree, or the size cuts?
Hypothesis:  (written before the run) Most of the movement comes from the micro-clusters. Mini-batch k-means with the same seed on 90% of the data draws entirely new units, and changing only the seed (no drop) already gives ARI 0.394, almost the same as the drop's 0.403. So with the full run's units kept fixed (dropped notes removed), ARI should rise well above k-means' 0.565. With the full run's tree kept fixed too (only the cuts redone), it should be near 1. Movement should grow with depth (top level most stable).
Setup:       `experiments/e13_robustness_breakdown.py`, at commit 734ec6c. The gate's exact drops (`random.Random(100 + s)`, s = 0–2), Prefs and 20NG levels. The rebuild on the remaining 90% is split into stages:
             - **A**: full rebuild, as the gate does (new micro-clusters, new tree, new cuts).
             - **A9**: as A, with level sizes recomputed for n = 90%, so the cuts aim for the same folder counts as the full plan.
             - **B**: the full run's micro-clusters kept, minus the dropped notes; new tree, new cuts.
             - **C**: the full run's tree kept, minus the dropped notes (emptied units pruned, merge heights kept); new cuts only.
             - Core notes that weren't core in the full run (13–19 per draw) join their nearest unit in B and C.
             ARI per level on the core notes both runs cluster, next to flat k-means at each level's k (seed 0, `n_init=3`, same drops), and seed 0 vs seed 1 with no drop.
             Check: A's Balanced-plan ARI reproduces the gate exactly (0.404, 0.396, 0.407; eval/results/20-newsgroups.json).
Dataset:     20NG, 18,846 posts (core 18,217; 4,402 units; 8 / 22 / 69 / 208 pieces at levels 1–4); cached bge-small vectors
Metric:      ARI per level (1 top, 2 Conservative, 3 Balanced, 4 Liberal), mean of 3 draws. "Moved" = share of shared notes outside the full-run folder that best matches their new one.
Result:

  | Mean of 3 draws | Top (8) | Conservative (22) | Balanced (69) | Liberal (208) |
  |---|---|---|---|---|
  | A: full rebuild (the gate) | 0.624 | 0.533 | 0.405 | 0.322 |
  | A9: A with level sizes for 90% | 0.624 | 0.523 | 0.397 | 0.319 |
  | B: same micro-clusters, new tree and cuts | 0.795 | 0.672 | 0.596 | 0.659 |
  | C: same tree, new cuts only | 0.992 | 0.996 | 0.953 | 0.966 |
  | flat k-means, same k, same drops | 0.862 | 0.763 | 0.540 | 0.421 |
  | seed 1 vs seed 0, no drop | 0.636 | 0.543 | 0.396 | 0.322 |

  Share of notes that moved, same rows: A 22 / 30 / 45 / 48%; B 10 / 20 / 29 / 25%; C 1 / 0.3 / 5 / 4%; k-means 10 / 16 / 31 / 41%.

  Where Balanced's lost ARI goes (1 − 0.405 = 0.595): new micro-clusters (A → B) 0.191, new tree on the same units (B → C) 0.357, the cuts (C) 0.047.

  Worked example, draw 0. The full run's Balanced folder "Better, Runs, Win" has 677 notes, 608 of them rec.sport.baseball; 617 survive the drop.
  - A (full rebuild): split three ways, 388 into "Braves, Cubs, Win", 150 into "Morris, Average, Player", 54 into "Rule, Bonds, Runner".
  - C (same tree): all 617 stay together in "Better, Runs, Average".
  - The largest folder, "Simms, Board, Video" (715 notes, PC hardware), goes 221 / 135 / 133 under A and stays whole (654) under C.

  Other counts: A builds 3,947–3,968 units on the 90% (B keeps 4,154–4,175: the 4,402 full units minus 227–248 emptied by the drop). A and A9 give the same top-level pieces; A has 62–64 Balanced pieces vs 69 in full, A9 70–71.
Timings:     174 s wall, peak 2.34 GB. Full build 16 s; each A or A9 build 13–17 s, each B or C build 4–6 s (B and C skip the mini-batch k-means, so it takes roughly 10 s of A's time: implied, not timed separately). No anomalies. A 6,000-post smoke run took 44 s, peak 1.72 GB, and showed the same pattern.
Learned:
  - **The cuts are not the problem.** With the tree kept, 95–100% of the structure survives at every level (C).
  - **The hypothesis was half right.** Micro-clusters are part of it: re-drawing them alone, with no notes dropped (seed 1), costs as much as the whole drop (0.396 vs 0.405 at Balanced). But at Balanced the larger share comes from **rebuilding the tree on the same units minus 10% of notes** (0.357 of the 0.595 lost). The Ward tree over ~4,400 units is sensitive to small changes in its input, and new micro-clusters are one large such change. That reading fits all three rows but is an interpretation; which property of the tree causes it is unclear (open question 5, units counted as single points whatever their size, is one suspect, untested).
  - **Keeping the units would already pass at the finer levels** (B vs k-means: Balanced 0.596 vs 0.540, Liberal 0.659 vs 0.421) but not at the coarser ones (top 0.795 vs 0.862, Conservative 0.672 vs 0.763).
  - **Fewer folders on the smaller corpus is not the cause.** A9 matches the full folder counts and scores no better (0.397 vs 0.405).
  - Side note: per-level k-means at Balanced here is 0.540 on core notes; the gate's k-means is 0.565 on all placed notes (it also includes the 514 title-only posts). Why they differ by 0.025 is unclear.

### E14: Why is DBpedia Balanced below even the worst k-means seed?            STATUS: DONE
Date:        2026-12-17
Question:    DBpedia quality at Balanced~l3 is 0.634 AMI, below every one of 10 k-means seeds at the same k (0.646–0.660; eval/results, 2026-12-16). Which stage loses it: the micro-clusters, the Ward tree, the nested size cuts, or the folder sizes they produce?
Hypothesis:  (written before the run)
             1. Part of the gap is one draw against ten: ours is a single seed. Over 10 seeds ours should spread about ±0.01, so some of our seeds may reach the k-means range.
             2. Micro-clusters are not the cause: k-means run on the same units should score about as well as k-means on notes.
             3. Most of the loss is in the tree and the nested cuts. A flat cut of the same tree at k = 172 should land between ours and k-means. k-means forced to stay inside our Conservative folders should land near ours if the nesting is what costs.
             4. Uneven sizes go with it: our largest Balanced folder has 302 notes against a target of 22. Folders above 3× the target should hold a large share of notes and be mixed.
Setup:       `experiments/e14_dbpedia_quality.py`, at commit 0709ef2 (the script is committed with these results). The CLI's DBpedia levels and Prefs (targets 555 / 71 / 22 notes at levels 1–3). AMI on the 4,997 core notes at the k we make (10 / 76 / 172). Rows: ours over seeds 0–9; k-means on notes; k-means on the seed-0 micro-clusters (centroids, weighted by size); a global cut of the seed-0 tree at k (undo the k−1 highest merges); the organizer with no micro-clusters (tree on the 4,997 notes), with today's nested cuts and with a global cut; k-means inside each of our parent folders with as many parts as we made there.
             Checks: the seed-0 harness numbers reproduce eval/results exactly (0.343 / 0.600 / 0.634 vs k-means 0.348 / 0.613 / 0.653). The replay of the largest folder's cut ends in 4 parts, the same as the real cut.
Dataset:     DBpedia, 5,000 abstracts (seed 0); 1,214 micro-clusters at seed 0; cached bge-small vectors
Metric:      AMI at top~l1, conservative~l2, balanced~l3; mean [min, max] where seeds vary
Result:

  | Row | top~l1 (k 10) | conservative~l2 (k 76) | balanced~l3 (k 172) |
  |---|---|---|---|
  | ours, seeds 0–9 | 0.347 [0.320, 0.366] | 0.601 [0.590, 0.610] | 0.636 [0.624, 0.647] |
  | k-means on notes, seeds 0–9 (the baseline) | 0.348 [0.339, 0.357] | 0.613 [0.601, 0.624] | 0.653 [0.646, 0.660] |
  | k-means on our micro-clusters, seeds 0–9 | 0.360 [0.340, 0.390] | 0.611 [0.602, 0.618] | 0.663 [0.659, 0.667] |
  | global cut of our tree (seed 0) | 0.343 | 0.602 | 0.642 |
  | tree on notes (no micro-clusters), nested cuts as now | 0.347 | 0.604 | 0.643 |
  | **tree on notes, global cut at our k** | 0.347 | 0.608 | **0.677** |
  | k-means inside our parent folders, seeds 0–9 | – | 0.611 [0.603, 0.623] | 0.645 [0.640, 0.650] |

  Folder sizes at Balanced (target 22; "big" = over 3× the target, 66 notes):

  | | median | 90th percentile | largest | share of notes in big folders |
  |---|---|---|---|---|
  | ours | 10 | 85 | 302 | 56% (21 folders) |
  | k-means | 28 | 46 | 76 | 1.5% (1 folder) |
  | global cut of our tree | 8 | 87 | 300 | 59% (22 folders; also 21 folders under 3 notes) |

  Worked example: the largest Balanced folder, "Endemic, Young, Small", has 302 notes from 23 l3 classes (Fungus 39, Reptile 37, Crustacean 29, ...); 219 of them are l2 Animal. Its parent (a Conservative folder of 323 notes) asked for ⌈323 / 22⌉ = 15 parts. Undoing that parent's 14 highest merges gave parts of 289, 13, 4, 4, 2, 2 and nine single notes. The 11 parts under 3 notes were attached back to their nearest sibling, leaving 4 folders, one of them 302. The next largest are the same shape: "Team, Played, Final" (242 notes, 31 classes, soccer players, tournaments and managers) and "Team, Competed, Summer" (201, 30 classes).
Timings:     83 s wall, peak 2.34 GB. Seed-0 build 3.8 s, the other 9 seeds 36 s (4 s each), k-means on notes 11 s, tree on notes 3.0 s; in line with E4 (4.6 s and 2.9 s). An earlier attempt stopped at 27 s with exit code 3 (0.9 GB free; Docker Desktop had restarted) and is not used.
Learned:
  - **Hypothesis 1 was wrong: it isn't seed luck.** Seed 0 (0.634) sits at our 10-seed mean (0.636); our best seed (0.647) just reaches k-means' worst (0.646). The gap of about 0.017 is real.
  - **Hypothesis 2 held for k-means:** on our micro-clusters it scores 0.663, above k-means on notes. But the tree does lose to micro-clusters when it is cut globally: 0.642 with them, 0.677 without.
  - **The size-target cut is where the tree loses, by the mechanism in the worked example.** A parent's highest merges first peel off a few outlying notes. Those come back as "tiny" parts, and the big remainder is never split. The result: 56% of notes sit in folders over 3× the target, against 1.5% for k-means. Hypothesis 3 placed most of the loss in the tree and the cuts; that held, but the cuts matter more than the tree.
  - **The tree on notes with a global cut beats k-means at Balanced (0.677 vs 0.653) and nearly ties it above** (0.608 vs 0.613; 0.347 vs 0.348). Global cuts of one tree at 10, 76 and 172 folders nest by construction. So nesting itself isn't the cost (k-means kept inside our parents loses only 0.008); the per-parent size targets are. Caveats: one deterministic run; the global cut leaves tiny folders (21 under 3 notes when cutting our micro-cluster tree; for the tree on notes, not measured); a tree on notes needs an n × n matrix, so this route is not open at 20NG's size (E4: ~2.6 GB); and the design's per-preset size ranges would no longer be what decides the cut.
  - Hypothesis 4 held as a description (56% vs 1.5% of notes in big folders) but unevenness alone doesn't set the score: the global cut of our tree is just as uneven and scores higher (0.642 vs 0.634).

### E15: A size-target cut that doesn't count tiny peeled-off parts            STATUS: DONE
Date:        2026-12-17
Question:    E14 found that a parent asked for k parts often gets them by peeling off a few single notes, which are then attached back, so its big remainder is never split. If tiny parts don't count toward k, do the stage-0 gates improve on 20NG and DBpedia?
Hypothesis:  (written before the run)
             1. DBpedia: the share of notes in Balanced folders over 3× the target falls well below today's 56%, and AMI at Conservative and Balanced rises to or above the k-means mean (0.613, 0.653). The top level barely changes (it has no parent).
             2. 20NG: smaller quality change, since its quality gates already pass narrowly. Robustness changes little, because E13 put most of 20NG's movement in the micro-clusters and the tree, not the cuts.
             3. Folder counts move toward the targets, so k-means baselines move with them (they use our k).
             A variant wins only if it passes more gates than today's code and breaks none that pass today.
Setup:       `experiments/e15_cut_ignores_tiny.py`, at commit 022a0c8 (the script is committed with these results). It swaps `hierarchy.split_piece` for a version that keeps undoing a piece's highest merges until k parts have at least 3 notes (`min_size`), and never splits a part already under 3. Everything else, and the organizer default, is unchanged. The same `evaluate` call and levels as the CLI, seed 0. Today's numbers are the committed eval/results (2026-12-16).
Dataset:     DBpedia (5,000), 20NG (18,846); cached bge-small vectors
Metric:      every gate; a variant wins only if it passes more gates than today and breaks none
Result:

  | Gate | DBpedia today | DBpedia E15 | 20NG today | 20NG E15 |
  |---|---|---|---|---|
  | Quality top | FAIL 0.343 vs 0.348 | FAIL 0.343 vs 0.348 (unchanged) | PASS 0.553 vs 0.545 | PASS, identical |
  | Quality conservative | FAIL 0.600 vs 0.613 | FAIL 0.600 vs 0.613 (unchanged) | PASS 0.633 vs 0.630 | PASS, identical |
  | Quality balanced | FAIL 0.634 vs 0.653 (k 172) | **PASS 0.625 vs 0.615 (k 244**; range 0.609–0.629) | – | – |
  | Robustness | FAIL 0.424 vs 0.426 | **PASS 0.358 vs 0.354** | FAIL 0.403 vs 0.565 | FAIL 0.403 vs 0.565 |
  | Titles help (≥ body-only) | FAIL 0.261 vs 0.283 | FAIL 0.369 vs 0.385 | PASS | PASS |
  | Folder counts C < B < L | 76 < 172 < 294 | 76 < 244 < 341 | 22 < 69 < 208 | 22 < 69 < 209 |
  | Balanced folders: median / largest | 10 / 302 | 10 / 233 | 229 / 725 | 229 / 725 |
  | **Gated failures** | **5 of 13** | **3 of 13** | **1 of 12** | **1 of 12** |

  Nesting (0), names, `_Unsorted`, determinism, churn, speed and junk-title robustness pass in both. The variant made 7,503 extra splits over 3,335 split pieces on DBpedia (all runs inside `evaluate`, including robustness and title modes) and 10 over 1,007 on 20NG. On 20NG every gated number equals the committed one to 3 decimals (robustness per draw 0.4043 / 0.3963 / 0.4071 vs 0.4044 / 0.3962 / 0.4071).
Timings:     288 s wall, peak 2.31 GB. DBpedia 81 s and 20NG 205 s, against 61 s and 163 s for the committed runs: 26–33% slower. On DBpedia the extra splits may account for some of it. On 20NG they can't (10 splits), so the cause is unclear. Guess: this script runs at below-normal priority, and run-to-run variance at that size is large (E11's size-4 run took 308 s).
Learned:
  - **By the rule written before the run, the variant wins:** DBpedia goes from 5 to 3 gated failures, and nothing that passed breaks. 20NG is unaffected (hypothesis 2 held).
  - **But both new passes come from the baseline moving, not from us getting better.** Balanced now has 244 folders instead of 172. Our AMI fell (0.634 → 0.625), and k-means at k = 244 fell further (0.653 → 0.615). Robustness is the same story: ours 0.424 → 0.358, k-means 0.426 → 0.354. The gates compare at our own k, so changing k changes the bar. In the variant's favour, 244 is closer to what the levels ask for (4,997 / 22 ≈ 227 folders) and to DBpedia's 219 gold classes than 172 was.
  - **Hypothesis 1 was mostly wrong.** Conservative didn't change at all (same 76 folders, same AMI), and the largest Balanced folder only shrank from 302 to 233 notes; the median stayed at 10. A guess: the cut still peels small groups off first, now groups of 3–4 notes, which count as parts, so big remainders survive. The order of splits (highest merge first) looks like the real problem, not how tiny parts are counted. Not measured here.
  - Hypothesis 3 held: the folder count moved toward the target (172 → 244) and the k-means baseline moved with it.

### E16: A cut that splits the largest part first            STATUS: DONE
Date:        2026-12-17
Question:    E14 traced DBpedia's quality loss to the cut undoing the highest merges first, which peels off a few outlying notes and leaves big mixed folders; E15 showed that not counting the tiny parts doesn't fix it. Does splitting the largest part first do better on the stage-0 gates?
Hypothesis:  (written before the run, after the gates moved to fixed-k baselines on 2026-12-17)
             1. DBpedia: folder sizes even out (largest Balanced folder far below 302), and AMI rises at all three levels, since level 1 is cut the same way. Whether that reaches k-means at the gold k is unclear.
             2. 20NG: quality moves a little either way. Robustness is unclear. Cutting by size may be less sensitive to small changes in merge heights, but E13 put most of the movement in the tree itself, so a guess is a small change.
             A variant wins only if it passes more gates than today's code and breaks none that pass today.
Setup:       `experiments/e16_split_largest_first.py`, at commit 18cbef6 (the script is committed with these results). It swaps `hierarchy.split_piece` for a version whose first loop splits the part with the most notes (ties by merge height) instead of the highest merge. Everything else, and the organizer default, is unchanged. The same `evaluate` call and levels as the CLI, seed 0, fixed-k gates. Today's numbers are eval/results from 2026-12-17.
Dataset:     DBpedia (5,000), 20NG (18,846); cached bge-small vectors
Metric:      every gate; a variant wins only if it passes more gates than today and breaks none
Result:

  | Gate | DBpedia today | DBpedia E16 | 20NG today | 20NG E16 |
  |---|---|---|---|---|
  | Quality top | FAIL 0.343 vs 0.350 | **PASS 0.354** vs 0.350 | PASS 0.553 vs 0.530 | PASS 0.564 vs 0.530 |
  | Quality conservative | FAIL 0.600 vs 0.618 | FAIL 0.584 vs 0.618 | FAIL 0.633 vs 0.636 | FAIL 0.630 vs 0.636 |
  | Quality balanced | PASS 0.634 vs 0.627 | **FAIL 0.625** vs 0.627 | – | – |
  | Robustness | PASS 0.424 vs 0.374 | PASS 0.390 vs 0.374 | FAIL 0.403 vs 0.610 | FAIL 0.402 vs 0.610 |
  | Titles help (≥ body-only, 0.5-pt tolerance) | FAIL 0.261 vs 0.283 | PASS 0.316 vs 0.317 | PASS 0.381 vs 0.360 | PASS 0.395 vs 0.360 |
  | Folder counts C < B < L | 76 < 172 < 294 | 68 < 182 < 327 | 22 < 69 < 208 | 23 < 70 < 209 |
  | Conservative folders: median / largest | 45.5 / 323 | 56.5 / 302 | 827.5 / 1,832 | 794 / 1,432 |
  | Balanced folders: median / largest | 10 / 302 | 13 / 280 | 229 / 725 | 236.5 / 694 |
  | **Gated failures** | **3 of 13** | **2 of 13** | **2 of 12** | **2 of 12** |

  Nesting (0), names, `_Unsorted`, determinism, churn, speed and junk-title robustness pass in both.
Timings:     307 s wall, peak 2.31 GB. DBpedia 88 s, 20NG 217 s, against 92 s and 223 s for today's runs. No anomalies.
Learned:
  - **By the rule written before the run, it does not win.** Total failures fall from 5 to 4, but DBpedia Balanced quality, which passes today, breaks (0.625 vs 0.627).
  - **Hypothesis 1 was wrong.** Sizes barely even out: the largest Balanced folder only goes from 302 to 280 notes, the largest Conservative from 323 to 302. AMI rose only at the top level (0.343 → 0.354) and fell at Conservative (0.600 → 0.584) and Balanced (0.634 → 0.625).
  - **Hypothesis 2 held.** 20NG quality moved a little (top +0.011, Conservative −0.003), and robustness didn't change (0.402 vs 0.403).
  - Splitting the biggest part first still leaves a 280-note folder. A guess, not measured: inside that region the tree is a chain, a big group absorbing a few notes at a time, so any split of it peels off only a few notes, whatever the order. If so, the problem is in how the tree is built (Ward on cosine distances over micro-clusters counted as single points, open question 5), not in how it is cut. That fits E14, where a tree built on notes and cut globally scored 0.677.
  - DBpedia's titles gate passed here (0.316 vs 0.317). It sits within the 0.5-point tolerance, and the title gate compares two plans that both changed, so this is one draw, not evidence that the cut fixes titles.

### E17: Is the tree a chain, and does weighting micro-clusters by size fix it?            STATUS: DONE
Date:        2026-12-17
Question:    E14–E16 left big mixed folders (DBpedia's largest Balanced folder: 302 notes, 23 classes) that no change to the cut could break up. Is the tree a chain in those places (each merge adds only a few notes to one big group)? Does building it with each micro-cluster weighted by its number of notes make it less chain-like and the gates better?
Hypothesis:  (written before the run)
             1. Chain check: in today's DBpedia tree, most of the first 15 splits on the path down from the largest Balanced folder's parent (323 notes) peel off under 5% of the notes. Across the tree, a large share of big nodes (at least 2× the Balanced target) are such peels; a guess is over 30%. The direct tree (one unit per note, E14) has fewer.
             Possible cause (a guess): Ward counts a micro-cluster of 1 note the same as one of 8, so small outlying micro-clusters cost as much to join as big ones, join late, and end up near the top of the tree, where the cut undoes them first.
             2. Weighted Ward means fewer peels, and the largest DBpedia Balanced folder shrinks well below 302. AMI moves toward the direct tree's nested-cut numbers (E14: 0.643 at Balanced), but not necessarily to its flat cut (0.677), since E14 found the nested cut loses too. Two versions: V1 weights today's distance (1 − cosine); V2 is exact Ward on the raw note-vector centroids. V2 at least as good as V1.
             3. 20NG: quality changes little. Robustness is unclear: E13 put 0.357 of its loss in the tree rebuild, so a change in how the tree is built might move it either way.
             A variant wins only if it passes more gates than today's code and breaks none that pass today.
Setup:       `experiments/e17_tree_weighting.py`. Weighted Ward is a nearest-neighbour-chain implementation with Lance–Williams updates, whose starting distance between units of n_i and n_j notes is 2·n_i·n_j/(n_i+n_j)·e², with e the unit distance (the same convention as SciPy, where two single points start at e). A self-test checks it against SciPy at unit weights, and against SciPy on notes copied n_i times. It is swapped in for `core.build_tree` in this script only; the folder and link shrink and everything else are unchanged. Part 1 (chain check) at seed 0 needs no gates. Part 2 runs the same `evaluate` call and levels as the CLI per variant, seed 0, fixed-k gates.
Dataset:     DBpedia (5,000), 20NG (18,846); cached bge-small vectors
Metric:      share of big nodes that peel (smaller child under 5% of the node); every gate
Result:      Part 1, chain check (seed 0). "Peels" = nodes of at least 2× the Balanced target (DBpedia 44 notes, 20NG 628) whose smaller child holds under 5% of the node.

  | Tree | DBpedia peels | DBpedia largest Balanced folder | DBpedia first 15 splits from its parent that peel | 20NG peels | 20NG largest Balanced |
  |---|---|---|---|---|---|
  | today | 49.5% of 368 | 302 (parent 323) | 14 of 15 | 3.5% of 57 | 715 |
  | V1 weighted | 51.4% of 391 | 116 (parent 141) | 13 of 15 | 4.0% of 50 | 695 |
  | V2 exact | 11.5% of 208 | 99 (parent 125) | 1 of 3 | 1.9% of 54 | 847 |
  | direct (one unit per note) | 0% of 177 | 53 (parent 154) | 0 of 10 | – | – |

  Worked example, today's DBpedia tree. Walking down from the 323-note parent, following the bigger side each time, notes peeled off [micro-clusters]: 323→2 [2], 321→21 [12], 300→5 [3], 295→3 [3], 292→1 [1], 291→2 [1], 289→4 [2], 285→1 [1], 284→1 [1], 283→2 [1], 281→2 [1], 279→2 [1], 277→3 [1], 274→6 [2], 268→4 [1]. The direct tree, from its 154-note parent: 154→60, 94→33, 61→8, 53→23, 30→13.
  Micro-clusters are mostly single notes: 67% of DBpedia's 1,214 units and 53% of 20NG's 4,402 hold 1 note; the largest hold 98 and 159.

  Part 2, gates (seed 0, fixed-k baselines). Today = eval/results from 2026-12-17.

  | Gate | DBpedia today | DBpedia V1 | DBpedia V2 | 20NG today | 20NG V1 | 20NG V2 |
  |---|---|---|---|---|---|---|
  | Quality top | FAIL 0.343 vs 0.350 | PASS 0.3505 vs 0.3502 | PASS 0.363 | PASS 0.553 vs 0.530 | PASS 0.582 | PASS 0.576 |
  | Quality conservative | FAIL 0.600 vs 0.618 | **PASS 0.622** | FAIL 0.610 | FAIL 0.633 vs 0.636 | **PASS 0.650** | FAIL 0.624 |
  | Quality balanced | PASS 0.634 vs 0.627 | PASS 0.659 | FAIL 0.621 | – | – | – |
  | Robustness | PASS 0.424 vs 0.374 | PASS 0.432 | FAIL 0.354 | FAIL 0.403 vs 0.610 | FAIL 0.470 | FAIL 0.439 |
  | Titles help (0.5-pt tolerance) | FAIL 0.261 vs 0.283 | PASS 0.410 vs 0.412 | FAIL 0.380 vs 0.393 | PASS 0.381 vs 0.360 | PASS 0.382 vs 0.367 | PASS 0.395 vs 0.360 |
  | Junk-title robustness (≤ 3 pts) | PASS 1.4 | PASS −0.4 | PASS −0.7 | PASS 1.0 | PASS 0.8 | **FAIL 3.0** |
  | Folder counts C < B < L | 76 < 172 < 294 | 77 < 217 < 297 | 76 < 252 < 376 | 22 < 69 < 208 | 21 < 69 < 210 | 23 < 70 < 212 |
  | Seed stability ARI (info) | 0.444 | 0.423 | 0.352 | 0.394 | 0.452 | 0.449 |
  | **Gated failures** | **3 of 13** | **0 of 13** | **4 of 13** | **2 of 12** | **1 of 12** | **3 of 12** |

  Nesting (0), names, `_Unsorted`, determinism, churn and speed pass everywhere. The self-test passed: at unit weights the new code gives SciPy's Ward heights, and with weights it gives SciPy's heights on notes copied n_i times.
Timings:     722 s wall, peak 2.34 GB. Part 1: tree builds DBpedia 4.5 / 5.3 / 4.6 / 3.7 s, 20NG 20.2 / 17.4 / 17.0 s (today / V1 / V2 / direct). Gates: DBpedia V1 107 s and V2 91 s against 92 s today; 20NG 223 s for both against 223 s. DBpedia V1's 107 s is 16% over today. V2 runs the same Ward code in 91 s, so the code itself is unlikely to be the cause; a guess is run-to-run variance. No other anomalies.
Learned:
  - **By the rule written before the run, V1 wins:** DBpedia goes from 3 to 0 gated failures and 20NG from 2 to 1, and no gate that passes today breaks. Total 5 → 1. V2 loses (7 failures).
  - **V1 gains at every quality level, not from a shifted bar** (the k-means bars are fixed now): DBpedia 0.343 → 0.350, 0.600 → 0.622, 0.634 → 0.659; 20NG 0.553 → 0.582, 0.633 → 0.650. 20NG robustness rises too (0.403 → 0.470), but stays below k-means (0.610).
  - **Caveats.** One seed. DBpedia's top-level pass is a tie (0.3505 vs 0.3502). Its titles pass sits inside the 0.5-point tolerance. Seed stability dips on DBpedia (0.444 → 0.423) and rises on 20NG (0.394 → 0.452).
  - **Hypothesis 1 held for today's tree:** DBpedia's big region is a chain (14 of the first 15 splits peel; 49.5% of big nodes overall; the direct tree has none). 20NG's tree mostly isn't (3.5%).
  - **The suggested cause was wrong, or at least incomplete.** V1 weights the micro-clusters and still peels as often (51.4%, 13 of 15), yet its largest folder falls from 302 to 116 and its quality rises. V2 removes most peels (11.5%) and is worse. So the peel share isn't what drives quality, and why V1 helps is unclear. Not measured: which notes V1 moves between folders.
  - **Hypothesis 2 partly wrong.** V1 beats the direct tree's nested cuts (E14: 0.347 / 0.604 / 0.643), not just moves toward them. V2 is worse than V1, not at least as good. Exact Ward on raw centroids gives more Balanced folders (252) and lower AMI.
  - Hypothesis 3: 20NG quality changed more than expected (+0.029, +0.017).
  - Not adopted yet: changing the tree builder changes an organizer default, which needs the owner's approval. Before that, a check over several seeds would show whether the seed-0 gains hold.

### E18: Do E17's weighted-Ward gains hold over 10 seeds?            STATUS: DONE
Date:        2026-12-19
Question:    E17 ran one seed. Over organizer seeds 0–9, does V1 (size-weighted Ward) beat today's tree on quality and robustness, and does it clear the fixed k-means bars at most seeds?
Hypothesis:  (written before the run)
             1. V1's mean AMI is above today's at every matched level on both datasets, by about the E17 margins (DBpedia +0.01 / +0.02 / +0.02, 20NG +0.03 / +0.02), and V1 is higher at most seeds (at least 7 of 10) per level.
             2. DBpedia top level is a coin flip against the bar (E17: 0.3505 vs 0.3502), so V1 clears it at roughly half the seeds. Conservative and Balanced clear their bars at most seeds.
             3. Robustness: V1 above today on 20NG at most seeds (E17: 0.470 vs 0.403), still below k-means (0.610). DBpedia about the same as today (E17: 0.432 vs 0.424).
             V1 is worth proposing as the default only if hypothesis 1 holds at the conservative and balanced levels on both datasets.
Setup:       `experiments/e18_weighted_ward_seeds.py`. For each seed and each tree (today, V1), it builds the three presets and scores AMI at the matched levels the same way as `evaluate`. Robustness uses the harness's 3 drop draws, fixed at eval seed 0, so the k-means bars don't move. Only the organizer seed varies. The k-means bars are read from eval/results (2026-12-17); they don't depend on the organizer. V1 is the E17 build function. The organizer default is not changed. Check: seed 0 must reproduce eval/results (today) and E17 (V1).
Dataset:     DBpedia (5,000), 20NG (18,846); cached bge-small vectors
Metric:      AMI per matched level and robustness ARI: mean, range and wins over seeds; seeds clearing each fixed bar
Result:      DBpedia over seeds 0–9; 20NG over seeds 0–8. The run stopped on the memory floor (1.3 GB free, exit 3) during its very last organize call, 20NG seed 9 V1, so 20NG seed 9 is left out for both trees. Mean [min, max]. "V1 wins" = seeds where V1 > today. "Clears" = seeds at or above the k-means bar.

  | Metric | k-means bar | today | V1 | V1 wins | clears: today / V1 |
  |---|---|---|---|---|---|
  | DBpedia top | 0.350 | 0.347 [0.320, 0.366] | 0.355 [0.337, 0.376] | 8 of 10 | 5 / 6 of 10 |
  | DBpedia conservative | 0.618 | 0.601 [0.590, 0.610] | 0.620 [0.613, 0.627] | 10 of 10 | 0 / 7 of 10 |
  | DBpedia balanced | 0.627 | 0.636 [0.624, 0.647] | 0.662 [0.651, 0.673] | 10 of 10 | 9 / 10 of 10 |
  | DBpedia robustness | 0.374 | 0.432 [0.374, 0.463] | 0.434 [0.410, 0.459] | 5 of 10 | 9 / 10 of 10 |
  | 20NG top | 0.530 | 0.560 [0.529, 0.587] | 0.570 [0.543, 0.592] | 5 of 9 | 8 / 9 of 9 |
  | 20NG conservative | 0.636 | 0.631 [0.617, 0.638] | 0.640 [0.630, 0.650] | 8 of 9 | 3 / 8 of 9 |
  | 20NG robustness | 0.610 | 0.398 [0.391, 0.403] | 0.463 [0.434, 0.492] | 9 of 9 | 0 / 0 of 9 |

  Check: seed 0 reproduces eval/results for today (0.3429 / 0.5996 / 0.6336, robustness draws 0.4137 / 0.4324 / 0.4257; 20NG 0.5533 / 0.6334, draws 0.4044 / 0.3962 / 0.4071) and E17 for V1 (0.3505 / 0.6219 / 0.6585; 20NG 0.5821 / 0.6496, robustness 0.4696). Balanced folder counts: DBpedia today 153–172, V1 204–226 (target 227); 20NG 68–71 for both.
Timings:     27 min wall. One seed, one tree (presets plus 3 drop rebuilds): DBpedia 13–18 s, except seeds 6–7 at 24–32 s for both trees. 20NG today 58–78 s (mean 65), V1 55–80 s (mean 70, +7%). The slow DBpedia seeds coincide with free memory falling toward the floor, which stopped the run 20 minutes later; a guess is memory pressure from other programs. Not measured. The embedder spent 87 s checking model files online during the smoke run, even with cached vectors. It's outside the timed sections, and the cause is unclear.
Learned:
  - **The decision rule holds:** V1's mean is above today's at the conservative and balanced levels on both datasets, and wins at 10/10, 10/10 (DBpedia) and 8/9 (20NG) seeds.
  - **Hypothesis 1 mostly held.** V1's mean is higher at every level. The margins on 20NG are smaller than E17's seed 0 suggested: top +0.010 (E17 +0.029), conservative +0.009 (E17 +0.017), so seed 0 was a good draw for V1. 20NG top: V1 wins only 5 of 9.
  - **Hypothesis 2 held.** DBpedia top is a coin flip against the bar (V1 clears 6 of 10, today 5 of 10). Conservative goes from clearing 0 of 10 seeds to 7 of 10 (DBpedia), and from 3 of 9 to 8 of 9 (20NG).
  - **Hypothesis 3 held.** 20NG robustness rises at every seed (0.398 → 0.463), still far below k-means (0.610). DBpedia robustness is unchanged (0.432 vs 0.434, 5 of 10 wins).
  - Missing 20NG seed 9 could change any tally by at most one.
  - **Adopted 2026-12-19 (owner decision):** `hierarchy.build_tree` now uses size-weighted Ward (`weighted_ward`) whenever a unit holds more than one note.
