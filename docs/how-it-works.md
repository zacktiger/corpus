# How the organizer works

A map of `src/corpus/organize` and `src/corpus/eval`, written from the code as of commit `f6b5693` (14 December 2026). Where the code differs from [product-design.md](product-design.md), this page says so in a **Design vs code** note. Where something is unclear or unmeasured, it says that too.

Background reading for each idea is in [study-guide.md](study-guide.md). Planned measurements are in [experiments.md](experiments.md).

## The whole pipeline

```
  notes (DocFeatures)
        │
        ▼
 ┌──────────────┐   section texts ──► bge-small ──► 384-d vector per section
 │ 2. Embed     │   body vector = word-count-weighted mean of section vectors
 └──────┬───────┘
        ▼
 ┌──────────────┐   junk-title gate ─► α = 0
 │ 3. Title     │   else α = 0.3 · s   (s = how well the title finds its own body)
 │    blend     │   v = normalize(α·title + (1−α)·body)
 └──────┬───────┘
        ▼
 ┌──────────────┐   dated notes ─────────────► Journal/YYYY
 │ 3½. Type     │   duplicates ──────────────► with their original
 │    rules     │   low-similarity notes ────► _Unsorted
 └──────┬───────┘   the rest = "core" notes
        ▼
 ┌──────────────┐   d = 1 − cos, shrunk for same source folder (λ, set by departure)
 │ 4. Distances │   and for links between notes (β = 0.3)
 └──────┬───────┘
        ▼
 ┌──────────────┐   only above 4,000 notes: k-means into units of ~4 notes
 │ 5. Units     │   (below that, every note is its own unit)
 └──────┬───────┘
        ▼
 ┌──────────────┐   Ward linkage over the units: one binary tree
 │ 6. Tree      │
 └──────┬───────┘
        ▼
 ┌──────────────┐   level 1 ─► level 2 ─► level 3 ─► level 4   (each splits the one above)
 │ 7. Cuts      │   Conservative = levels 1–2, Balanced = 1–3, Liberal = 1–4
 └──────┬───────┘
        ▼
 ┌──────────────┐   c-TF-IDF keywords among siblings ─► "Space, Nasa, Launch"
 │ 8. Names     │
 └──────┬───────┘
        ▼
 ┌──────────────┐   Plan: folders + one home per note + links for long off-topic sections
 │ 9. Plan      │   later runs: new notes join the nearest existing folder, or _Unsorted
 └──────────────┘
```

The entry points are `organize()` and `organize_presets()` in `organize/core.py`. They are *pure*: no file or network access. The embedder is passed in, and the same input in any order gives a byte-identical plan.

## The example: 300 notes

Every number in the steps below comes from running the real code on this set, in a script kept outside the repo. Vectors came from the 20NG embedding cache, and bge-small embedded the new titles.

| | Notes |
|---|---|
| Real 20 Newsgroups posts from 6 groups: `comp.graphics` 49, `comp.sys.mac.hardware` 49, `rec.autos` 49, `rec.sport.hockey` 49, `sci.space` 49, `sci.med` 45 | 290 |
| "Daily notes": a post with a date title like `2026-03-01` and a `date` field | 6 |
| Duplicates: a copy of a post, title + " (2)", `dup_of` set | 4 |
| **Total** | **300** |

- **Source folders:** each post was put in `Computers/`, `Hobbies/` or `Science/` by its group prefix. Then 41 of the 290 (14%) were moved to a wrong folder on purpose, to see what departure does. Final counts: Computers 100, Hobbies 96, Science 98, Journal 6.
- **Junk titles:** about 20% of titles were replaced with default names like `Untitled 12` or `scan_0412`.

---

## Step 1. DocFeatures: what goes in

**Concept.** The organizer never reads files. It gets one record per note with only what placement needs.

**Where.** `organize/types.py`: `DocFeatures`, `Section`.

**In → out.** A record looks like this:

```
DocFeatures(id="ng07412", title="Re: Hockey guest spots...",
            sections=[Section(text="I saw that Cherry...")],
            folder="Hobbies", links=[], date=None, dup_of=None,
            labels={"coarse": "rec", "fine": "rec.sport.hockey"})
```

| Field | Meaning | Used for |
|---|---|---|
| `title` | the note's title | title blend (step 3), journal rule, folder-name words |
| `sections` | list of text blocks, each with an optional heading | embedding (step 2), section links (step 9) |
| `folder` | the source folder path, e.g. `Work/Clients` | folder pull (step 4), departure = keep |
| `links` | ids of notes this one links to | link pull (step 4) |
| `date` | ISO date | journal rule |
| `dup_of` | id of the original, if this is a duplicate | duplicate rule |
| `labels` | gold labels | **evaluation only; the organizer never reads them** |

**How sections are made from real notes: not built yet.** That's the stage-1 extractors. In stage 0 the dataset loaders decide:
- **20NG:** 1 section, the post body cut to its first 4,000 characters.
- **DBpedia:** 1 section.
- **Synthetic:** 1 section, or 3 for daily notes.

**Knobs.** None.

---

## Step 2. Embedding

**Concept.** Each section becomes a 384-number vector, where similar meaning means a similar vector. A note's body vector averages its section vectors, with longer sections counting more.

**Where.**
- `organize/embed.py`: `BgeSmallEmbedder`, `CachedEmbedder`.
- `organize/titles.py`: `doc_vectors`, `section_weights`.

**How.**
1. Every section's text goes to `bge-small-en-v1.5` through fastembed (ONNX, CPU, quantized model files).
2. The tokenizer keeps the first **512 tokens** and silently drops the rest (`model_max_length: 512`, right-side truncation).
3. The vector is the output for the first token, `[CLS]`, normalized to length 1.
4. Body vector = Σ (section words / note words) × section vector, then normalized to length 1.
5. Empty sections give a zero vector.

`CachedEmbedder` stores every vector under a hash of its text and saves the cache to an `.npz` file every 2,048 new vectors. A rerun only embeds new text. Before each chunk of 256 texts it checks free memory and stops cleanly below 1.5 GB.

**In → out (example).**
- 300 notes, each with 1 section, become a 300 × 384 body matrix.
- Section length: median 120 tokens (77 words), 90th percentile 377, longest 1,544.
- **18 of the 290 posts are longer than 512 tokens**, and their ends are not seen.

**Knobs.**

| Knob | Value | Where |
|---|---|---|
| model | `BAAI/bge-small-en-v1.5`, 384 dims | `BgeSmallEmbedder.model_name` |
| batch size | 16. A code comment records a measured peak of 1.84 GB vs 3.80 GB at batch 64 on 400 posts. | `BgeSmallEmbedder.__init__` |
| token limit | 512 (fixed by the model) | fastembed |
| cache chunk / save interval | 256 / 2,048 | `CachedEmbedder.__init__` |
| memory floor | 1.5 GB, env `CORPUS_MIN_FREE_GB` | `memory.floor_bytes` |

Tests use `HashingEmbedder`, a 4,096-dimension bag-of-words with no model, so they need no download.

---

## Step 3. Title/body blend

> **Default changed on 2026-12-16.** The default is now `gated_concat`: embed `title + "\n\n" + body` as one text, and use the body alone when the title fails the junk-title gate below. The blend this step describes is still available as `title_mode="blend"`. It was replaced because it scored below concat or body-only in every measured run (AMI on a 6,000-note 20NG sample: blend 0.513, gated concat 0.580, body 0.503; on DBpedia: 0.534, 0.634, 0.639). Design §8.2 says the blend is replaced when a baseline beats it. The junk-title gate below is used by both modes.

**Concept.** A good title is a compact summary, so it should help. A junk title should not. The title's weight depends on how well it finds its own body.

**Where.** `organize/titles.py`: `is_junk_title`, `self_retrieval`, `doc_vectors`.

**How, exactly.**
1. **Normalize the title.** Strip a file extension and a leading `Re:` / `Fwd:`.
2. **Junk gate.** The title is junk if, after removing `copy of`, `v2`, `final`, `(3)`, it is shorter than 3 characters or matches a pattern:
   - a bare date, or a date + `daily` / `note` / `log`
   - `untitled`, `new note`, `document`, `draft`, `todo`… optionally with a number
   - `scan_0034`, `img_12`, `screenshot 3`…
   - `meeting notes`, `daily note`
   - `Microsoft Word - …`
   - hex IDs of 8 or more characters
   - only digits and punctuation
   - `final`, `v3`

   Junk means the gate fails and α = 0.
3. **Self-retrieval score s.** Embed the title. Compare it with every body vector in the corpus. Let r be the rank of the note's own body. Then s = 1 − ln(r) / ln(N), which is 1 at rank 1 and 0 at rank N.
4. **Weight.** α = 0.3 × gate × s. The **cap is 0.3**. There is **no threshold on s**: any s above 0 gives some weight.
5. **Exception.** If the body is empty and the title passes the gate, α = 1, so the title alone places the note.
6. **Mix.** v = normalize(α · title_vector + (1 − α) · body_vector).

**In → out (example).** 65 titles failed the gate, including the 6 date titles. The script didn't break the rest down. The other 235 got α > 0. For more than half of them, the title found its own body at rank 1, so the median α is 0.30. The lower quartile is 0.21.

| Title (after normalizing) | Own body's rank | s | α |
|---|---|---|---|
| `Cyclone/Tempest Price?` | 2 of 300 | 0.878 | 0.264 |
| `Hockey guest spots...` | 14 | 0.537 | 0.161 |
| `Level 5?` | 52 | 0.307 | 0.092 |
| `Dumbest automotive concepts of all time` | 76 | 0.241 | 0.072 |
| `2026-03-01` | junk | – | 0 |

The vague title `Level 5?` gets less than a third of the weight of a specific one.

**Knobs.**

| Knob | Value | Where |
|---|---|---|
| `title_mode` | `"blend"`; alternatives `"concat"`, `"gated_concat"`, `"body"` | `Prefs` |
| `title_weight` (cap) | 0.3, a guess from the design | `Prefs` |
| junk patterns | the list above | `titles._JUNK_PATTERNS` |

**Design vs code.** The design (§8.2) says the blend "must beat" concat and body-only, or be replaced. The harness gates only against concat, with a 0.5-point tolerance. Body-only is computed but not gated.

---

## Step 3½. Type rules and outliers: notes that skip the tree

**Concept.** Some notes are placed by rule, not by similarity, and are taken out before clustering.

**Where.** `organize/core.py`: `_Context.__init__`, `journal_year`, `_find_outliers`.

| Rule | Goes to | Example |
|---|---|---|
| Note has a `date` field, **or** its title is a date and junk | `Journal/<year>` | 6 |
| `dup_of` points to another note (chains resolved) | the original's folder | 4 |
| Body empty, title not junk | placed by title after the tree is built | 0 |
| Vector all zeros, or a similarity outlier (step 9) | `_Unsorted` | 1 |
| Everything else | the **core**, which is clustered | 289 |

**Design vs code.** `journal_year`'s docstring says a note counts as dated when it "carries a date and its title is only a date or a default name". The code sends **every note with a `date` field** to Journal, whatever its title. If stage-1 extractors fill `date` for ordinary notes (for example, a creation date), all of them would land in Journal. The design means daily notes only. This needs a decision before stage 1.

---

## Step 4. Distances, folder pull and link pull

**Concept.** Start from how different two notes' contents are. Then make notes look a little closer if you already filed them together, or if they link to each other. *Departure* sets how strong that pull is.

**Where.** `organize/hierarchy.py`: `build_tree`. Strengths are in `types.DEPARTURE_WEIGHT`.

**How.** For every pair of units (step 5):

  d = 1 − cos(centroid₁, centroid₂)
  d′ = d · (1 − λ · samefolder) · (1 − β · linkfrac)

- **samefolder:** the chance that a random note from one unit and a random note from the other share a source folder. For single notes it is just 1 or 0. The full folder path counts, so `Work/A` ≠ `Work/B`.
- **linkfrac:** links between the two units ÷ the size of the smaller unit, capped at 1.
- **λ by departure:**
  - Keep = 0.9, **plus** a hard rule: each top-level source folder gets its own separate tree, so nothing crosses between them.
  - Blend = 0.3.
  - Rebuild = 0.

**In → out (example).**
- The median distance between two posts from the same group is 0.345, and from different groups 0.441.
- Under Blend, two posts in the same source folder at 0.441 shrink to 0.441 × 0.7 = 0.309. That's now closer than a typical same-group pair, so a folder pulls hard.
- There are no links in this example.

What departure did to the 41 misfiled posts, at the top level of the Balanced plan:

| Departure | Top folders | Misfiled posts now with their own group |
|---|---|---|
| Keep | Computers 100, Hobbies 95, Science 98 (the source folders) | 0 of 41 (by design) |
| Blend | 4 content folders | **12 of 41** |
| Rebuild | 4 content folders | 31 of 41 |

**Design vs code.** The design says Blend λ ≈ 0.5. The code uses 0.3, because a comment in `types.py` says 0.5 re-homed only 31% of misfiled notes on synthetic data. On this real-text example, even 0.3 re-homed only 12 of 41, while the harness gate expects ≥ 90% on synthetic data. See the open questions.

**Knobs.**

| Knob | Value | Where |
|---|---|---|
| λ (folder pull) | keep 0.9, blend 0.3, rebuild 0; override with `Prefs.folder_weight` | `types.DEPARTURE_WEIGHT` |
| β (link pull) | 0.3 | `Prefs.link_weight` |

---

## Step 5. Micro-clusters (only above 4,000 notes)

**Concept.** A tree over n notes needs an n × n distance matrix. At 18,846 notes that's 355 million entries. So big corpora are first grouped into tiny clusters of about 4 notes ("units"), and the tree is built over those.

**Where.** `organize/hierarchy.py`: `micro_units`.

**How.**
- If the core has 4,000 notes or fewer, every note is its own unit.
- Above that, `MiniBatchKMeans` runs with k = round(notes / 4). When λ > 0 it runs **separately inside each source folder**, so a unit never mixes folders.
- This is **the only place the random seed is used** (`Prefs.seed`).

**In → out (example).** 289 core notes is far below 4,000, so this step does nothing: 289 units of one note each.

On 20NG the core is 17,957 notes after removing 514 title-only notes and 375 outliers, so k = round(17,957 / 4) ≈ 4,489 units. That's a calculation; the actual unit count wasn't printed.

Because this step is the only use of the seed, it's also where seed stability is decided. On 20NG, changing the seed from 0 to 1 gave a Balanced plan with **ARI 0.395** against the first, far below the 0.9 target. E4 found no micro-cluster setting above 0.44, and flat k-means itself reaches only 0.53 on 20NG and 0.38 on DBpedia. So since 2026-12-14 seed ARI is reported, and the gate is robustness (gate 7).

**Design vs code.** The design says "k-means into about 2√n micro-clusters" (≈ 275 for 18,846). The code uses n/4, which is about 17 times as many, and skips the step entirely below 4,000.

**Knobs.**

| Knob | Value |
|---|---|
| `Prefs.micro_size` | 4 notes per unit |
| `Prefs.direct_limit` | 4,000 |
| `Prefs.seed` | 0 |

---

## Step 6. The Ward tree

**Concept.** Merge the two closest groups, again and again, until everything is one group. The record of merges is a binary tree (a *dendrogram*). Ward linkage picks the merge that adds the least spread inside groups, which tends to give even-sized groups.

**Where.** `organize/hierarchy.py`: `build_tree`. If any unit holds more than one note (above 4,000 notes), it calls `weighted_ward`, which weights each unit by its number of notes. Otherwise, when every unit is one note, it calls `scipy.cluster.hierarchy.linkage(..., method="ward")`; with all weights 1 the two give the same merge heights (`tests/test_hierarchy.py`).

**In → out (example).**
- 289 units go in. 288 merges come out, so the tree has 577 nodes.
- The six highest merges are at heights 3.34, 3.08, 1.61, 1.17, 0.94 and 0.86. The median merge is at 0.21.
- The top two merges are about twice as high as the third, which means the corpus splits naturally into about 3 big groups.

**Design vs code.**
- The design (§8.2) says **average** linkage. The code default is **Ward** (`Prefs.linkage = "ward"`).
- Ward assumes Euclidean distances, but the code passes d′ from step 4. That's `1 − cos`, which for unit vectors is half the squared Euclidean distance, then shrunk by the pulls.
- Units are weighted by their number of notes (since 2026-12-19, owner decision after experiments.md E17 and E18). Before that each unit counted as one point, whatever its size. Over seeds 0–9 the weighting raised Conservative AMI from 0.601 to 0.620 on DBpedia and from 0.631 to 0.640 on 20NG, Balanced on DBpedia from 0.636 to 0.662, and 20NG robustness from 0.398 to 0.463 (E18). Below 4,000 notes nothing changed: every unit is one note.

The effect of the first two is unmeasured; experiments.md E2 covers them. E17 also tried exact Ward on raw centroids (Euclidean distance, not `1 − cos`), with weights, and it scored worse than the weighted `1 − cos` version.

**Knobs.** `Prefs.linkage`: `"ward"` (default) or `"average"`. SciPy also accepts `"complete"`.

---

## Step 7. The three cuts

**Concept.** Cut the tree into folders at four levels. Each level only splits the pieces of the level above it, so finer folders always sit inside coarser ones. The presets just choose how many levels to show.

**Where.** `organize/hierarchy.py`: `level_targets`, `cut_levels`, `split_piece`, `_merge_tiny`. Presets map to levels in `types.PRESET_LEVELS`.

**How.**
1. **Targets** (notes per folder) for levels 1–4: `[max(10% of core, 80), 80, 25, 12]`.
2. **Splitting a piece.** A piece of size m asks for k = ⌈m / target⌉ parts. It undoes its own highest merges first until it has k subtrees.
3. **Caps.** Any part still above **80** notes is split by size. This doesn't apply at level 1.
4. **Small parts.** Any part below **3** notes is attached to its most similar sibling (by centroid).
5. **Presets.** Conservative shows levels 1–2, Balanced 1–3, Liberal 1–4. The deepest shown level holds the notes.
6. **Collapsing.** When a piece doesn't split, it would be a folder with one subfolder. `_plan_from_levels` collapses it.

**Why the cuts nest, and where nesting breaks.** Level k+1 is computed only inside each level-k piece's own subtree. So for the clustered ("core") notes, a finer folder can't contain notes from two coarser folders. This is checked with `nesting_violations()` in tests and in every eval run.

Notes with an empty body and an informative title are placed after the cut. Each is placed **once**, at the nearest piece of the finest level (level 4), and every preset uses that piece's ancestor at its own depth (`_Context._place_title_only`). So they nest too.

History: until commit `af6c41f` they were placed separately in each preset, which broke nesting.
- On 20NG, 514 posts are title-only.
- They caused 115 violating folders (33 Balanced-in-Conservative, 82 Liberal-in-Balanced).
- **All** 237 stray notes behind those were title-only posts.
- After the fix there are 0.

The synthetic data has only one such note, so tests never caught it. `test_title_only_notes_nest_across_presets` now does.

**In → out (example).** Core = 289, so the targets are `[80, 80, 25, 12]`.

| Level | Pieces | Sizes |
|---|---|---|
| 1 | 4 (= ⌈289/80⌉) | 96, 90, 59, 44 |
| 2 | 6 | 96 → 57 + 39 · 90 → 52 + 38 · 59 and 44 don't split |
| 3 | 15 | 37, 35, 29, 26, 21, 21, 19, 17, 17, 16, 15, 10, 10, 9, 7 |
| 4 | 30 | from 22 down to 4 |

| Preset | Topic folders | Leaf sizes (with duplicates added) |
|---|---|---|
| Conservative | 6 | 61, 57, 52, 44, 41, 38 |
| Balanced | 15 | 38 … 8 |
| Liberal | 30 | 22 … 4 |

Nesting violations: 0 (Balanced in Conservative) and 0 (Liberal in Balanced).

**Design vs code.** The design describes cutting by maximum size **and a cohesion threshold**. The code uses size targets only; there is no cohesion test. The design's per-preset folder sizes (Conservative 40–80, Balanced 12–25, Liberal 5–12) correspond to the upper ends 80, 25 and 12 here.

**Knobs.**

| Knob | Value | Where |
|---|---|---|
| `Levels.top_fraction` | 0.1 | `types.Levels` |
| `Levels.level2 / level3 / level4` | 80 / 25 / 12 | `types.Levels` |
| `Levels.min_size / max_size` | 3 / 80 | `types.Levels` |
| levels per preset | 2 / 3 / 4 | `types.PRESET_LEVELS` |

The eval harness **overrides these levels for public datasets** to match their known category counts. For 20NG: level2 = n/20, level3 = n/60, level4 = n/180, top_fraction = 1/7, no max size. See `cli._run_eval`.

---

## Step 8. Folder names (c-TF-IDF)

**Concept.** Name a folder after the words most typical of it compared with its sibling folders.

**Where.**
- `organize/naming.py`: `Vocabulary`, `ctfidf_keywords`, `name_from_keywords`, `safe_name`.
- Called from `_Context._name_levels`.

**How.**
1. **Vocabulary.** Word counts per note over title + body. The title is used only if it passed the junk gate. The counter keeps words of 3+ letters, drops English stop words plus a short extra list of filler words (`naming._EXTRA_STOP`), and keeps a word only if it's in at least 2 notes and in no more than 50% of them.
2. **Scoring.** For each group of sibling folders: w(t, c) = (tf(t, c) / words in c) · log(1 + A / f(t)), with A = mean words per sibling.
3. **Ancestor exclusion.** Words among any ancestor's top 3 keywords are excluded.
4. **Name.** The first up to 3 keywords in Title Case, joined with ", ", at most 40 characters. A clash with a sibling gets " (2)".
5. **Keep.** Under departure = keep, level-1 folders keep the source folder's name.

**In → out (example: the Conservative plan).**

```
Car, Cars, Lights/                         61
Game, Hockey, Team/                        44
Problem, Help, Card/
    Portable, Duo, Mac/                    57
    Row, Value, Polygon/                   41
Space, Nasa, Launch/
    Disease, Medical, Candida/             38
    Shuttle, Cost, Advertising/            52
Journal/2026/                               6
_Unsorted/                                  1
```

The children of `Space, Nasa, Launch` can't use "space", "nasa" or "launch", so one becomes `Shuttle, Cost, Advertising`.

The example also shows errors. Medical posts sit under "Space" at the top level; both groups are `sci.*`, so this may be acceptable. In the Balanced plan, though, `Candida, Therapy, Fungal` (11 medical posts) sits under the graphics folder, and `Quadra, Version, Mhz` (10 Mac posts) under "Shuttle".

**Design vs code.** The design says names are "1–4 word noun phrases". The code produces comma-separated keyword lists. An optional LLM polish to real names is a stage-3 item.

**Knobs.**

| Knob | Value | Where |
|---|---|---|
| keywords per folder | 6 computed, up to 3 used in the name | `ctfidf_keywords(top=6)`, `name_from_keywords(k=3)` |
| `MAX_NAME` | 40 characters | `naming.py` |
| `min_df / max_df` | 2 notes / 50% (when there are 20+ notes) | `Vocabulary` |

---

## Step 9. `_Unsorted`, section links and new notes

**Concept.** Notes that are like nothing else go to a visible `_Unsorted` folder instead of being forced somewhere. Later runs add new notes without moving old ones.

**Where.** `organize/core.py`:
- outliers: `knn_score`, `tukey_floor`, `_Context._find_outliers`
- links: `_plan_from_levels`
- new notes: `_incremental`
- carrying folders over: `_match_prior`
- pins: `_apply_pins`

**Outliers (`_Unsorted`).**
1. For each candidate note, compute the mean similarity to its 3 nearest other notes.
2. *Tukey's rule:* flag notes below Q1 − 1.5 × IQR, where Q1 is the 25th percentile and IQR the spread between the 25th and 75th.
3. Remove the lowest first, at most **10%** of notes. The rule only runs with 20 or more notes.

In the example, the 3-nearest similarity of the 289 kept notes has Q1 0.726, median 0.765 and Q3 0.797. That gives a floor of about 0.62. 1 note fell below it.

**Section links.** Notes with 2 or more sections get a link from another folder when all of these hold:
- the section has at least 150 words;
- the section's nearest leaf folder is not the note's home;
- the similarity is at least that folder's 10th-percentile member similarity.

The note itself is never split. The example has 1 section per note, so there are no links.

**New notes (incremental mode, `organize(..., prior=old_plan)`).**
1. Every note in the old plan keeps its folder. This is unconditional, so existing notes **never move** in this mode.
2. A new note follows the journal and duplicate rules first.
3. Otherwise it joins the nearest leaf folder by centroid, if its 3-nearest similarity to already placed notes clears the same Tukey floor. If not, it goes to `_Unsorted`.

Under Keep, it may only join folders inside its own top-level source folder. No new folders are created, folders aren't re-split, and names aren't recomputed.

In the example, 30 posts were held out, the plan was built on 270, and the 30 were added:
- 0% of the existing notes moved.
- 28 new posts joined a folder and 2 went to `_Unsorted`.
- 21 of the 28 joined a folder whose majority group was their own.

**Replan (`replan=True`)** rebuilds everything, then carries folder ids and names over. Each new folder is matched to an old folder by member overlap (Jaccard ≥ 0.5, Hungarian matching). In the example, a replan after the 30 additions changed the folder id of **34%** of the 270 existing notes. How much of that is real movement and how much is folders that changed enough to miss the 0.5 match is **unclear**.

**Pins.** `pins = {note_id: folder_id}` override the computed home. A pin to a folder that no longer exists is listed in `meta.orphaned_pins`.

**Design vs code.** The design says a new note joins the nearest folder if it "clears that folder's 10th-percentile member similarity". The code instead uses the global Tukey floor on 3-nearest similarity. The per-folder 10th percentile is used only for section links.

**Knobs.**

| Knob | Value | Where |
|---|---|---|
| neighbours for outlier score | 3 | `knn_score(k=3)` |
| Tukey multiplier | 1.5 | `tukey_floor` |
| outlier cap | 10% | `Prefs.outlier_cap` |
| section link minimum | 150 words | `Prefs.link_min_words` |
| prior-folder match | Jaccard ≥ 0.5 | `_match_prior` |

---

## Evaluation

**Where.**
- `eval/run.py`: `evaluate` runs every gate.
- `eval/metrics.py`: the scores.
- `eval/datasets.py`: the data.
- Command line: `corpus eval organize --dataset synthetic|20ng|dbpedia`. Results are written to `eval/results/<dataset>.json` and `.md`.

### Datasets

| Dataset | Notes | Gold hierarchy | Embedder | Source folders |
|---|---|---|---|---|
| synthetic | ~530, invented words | 4 coarse × 3 fine, plus daily notes, duplicates, outliers, empty notes | hashing | yes (85% follow the coarse topic) |
| 20NG | 18,846 posts | 7 prefixes → 20 groups | bge-small | no |
| DBpedia | 5,000 sampled abstracts | 9 → 70 → 219 classes | bge-small | no |

*Matched levels* are which plan level is compared with which gold level:
- **synthetic:** top ↔ coarse, Balanced ↔ fine.
- **20NG:** top ↔ prefix, Conservative ↔ group.
- **DBpedia:** top ↔ l1, Conservative ↔ l2, Balanced ↔ l3.

"Top" means the level-1 ancestor in the Conservative plan.

### Metrics

All the scores below compare our folders with gold labels over the same notes. Journal and `_Unsorted` are left out. Tiny example: 6 notes with gold labels a a a b b b, predicted 1 1 2 2 2 2 (one "a" in the wrong folder).

| Metric | What it measures | Tiny example | Used for |
|---|---|---|---|
| **pair precision** | of note pairs we put together, the share that belong together | 4 of 7 = 0.571 | junk-title gates (as F1) |
| **pair recall** | of pairs that belong together, the share we put together | 4 of 6 = 0.667 | junk-title gates (as F1) |
| **pair F1** | harmonic mean of the two | 0.615 | junk-title gates |
| **ARI** | pair agreement, corrected so random = 0 | 0.324 | seed-stability gate |
| **AMI** | shared information, corrected so random = 0 | 0.355 | quality gates vs k-means |
| NMI | shared information, *not* corrected; scores 0.558 when every note is its own folder | 0.479 | **not used** by the harness |

On the 300-note example:

| Comparison | AMI | Pair P | Pair R | Our folders vs gold |
|---|---|---|---|---|
| Conservative top level vs 3 prefixes | 0.579 | 0.801 | 0.652 | 4 vs 3 |
| Conservative leaves vs 6 groups | 0.621 | 0.646 | 0.665 | 6 vs 6 |
| Balanced leaves vs 6 groups | 0.593 | 0.820 | 0.387 | 15 vs 6 |

Balanced splits each group into about 2.5 folders. That keeps precision high and halves recall, as expected for a finer preset.

### The stage-0 gates, as the harness runs them

| # | Gate | Threshold | What it protects | Note |
|---|---|---|---|---|
| 1 | Speed: all three presets per 10k notes | < 120 s | usable on a laptop | measured on cached vectors; **embedding time is not included** |
| 2 | Nesting: Balanced in Conservative, Liberal in Balanced | 0 violations | presets zoom, never reshuffle | includes title-only notes (step 7) |
| 3 | Monotonic folder counts C < B < L | strict | the presets really differ | |
| 4 | Folder names: ≤ 40 chars, legal on Windows, unique among siblings | 0 bad | names can become real folders | |
| 5 | `_Unsorted` share (Balanced) | ≤ 10% | nothing silently dumped | |
| 6 | Shuffled input gives a byte-identical plan | true | reproducible results | |
| 7 | Robustness: drop a random 10% of notes (3 draws), rebuild Balanced, ARI on the notes both plans share | ≥ flat k-means with the same drops, at k = documents ÷ level-3 target (60 on 20NG, 227 on DBpedia) | adding or removing notes shouldn't reshuffle the rest | k is fixed by the settings, not our folder count, since 2026-12-17 (E15). Replaced seed ARI ≥ 0.9 on 2026-12-14 (E4). Seed ARI is still reported as info. Below 4,000 notes the seed is unused, so seed ARI reads 1.0 |
| 8 | Churn: add 10% new notes (incremental); share of old notes that move | ≤ 5% | stable library | **incremental mode never moves old notes, so this is always 0%**. The replan share is recorded (`replan_moved_share`) but not gated. |
| 9 | Blend re-homes misfiled notes / keeps correctly filed ones | ≥ 90% / ≥ 95% | departure works | only on data with source folders (synthetic) |
| 10 | Quality at each matched level: our AMI ≥ the mean k-means AMI at the gold k (the number of reference categories), same vectors | ≥ | the tree beats the obvious baseline | gold k since 2026-12-17 (E15): compared at our own k, a method could pass by picking a folder count where k-means does badly. k-means at our k is still saved as `kmeans_at_our_k` in the JSON. k-means: mean of 10 seeds, `n_init=3` each, range reported. Gated on 20NG and DBpedia; on synthetic it's reported as "info" only (design §9; E9). |
| 11 | Daily-note sections linked to the right folder | ≥ 80% | multi-topic notes are findable | synthetic only |
| 12 | Junk titles: pair-F1 lost with 30% junk titles (blend) | ≤ 3 points | junk titles don't break placement | on a sample of ≤ 6,000 notes |
| 13 | Titles help: default title mode ≥ body-only (pair-F1, 30% junk) | within 0.5 points | using titles must not be worse than ignoring them | was "blend ≥ concat" until the default changed on 2026-12-16. All four modes' AMI are reported as an info row |

The thresholds are the design's guesses, fixed before the first run (§9).

**In the design but not in the harness:**
- the BERTopic baseline;
- pair-F1 compared with k-means (it's computed but not gated);
- "Keep with full pull reproduces the user's folders exactly". The closest is a unit test that full pull makes each source folder a subtree.
- "Pins honoured 100%", which is a unit test only;
- blend vs body-only (computed, not gated);
- all the owner-data gates (stage 1).

---

## Unproven / open questions

1. **The failing CI gate.** Gate 10 on synthetic data at the fine level: our AMI 0.940 vs k-means 0.958. On 2026-12-14 the current code gave the **same numbers on Windows**, so the failure doesn't depend on the platform. An earlier local pass (0.938 vs 0.936) could not be reproduced.
   - The baseline is a single k-means draw (`n_init=3`, seed 0), and k-means alone spans 0.923–0.956 over 10 seeds (experiments.md E9).
   - Design §9 lists this quality gate only for 20NG and DBpedia, not synthetic.
   - **Decided 2026-12-14:** the baseline is now the mean of 10 k-means seeds, and synthetic quality is reported, not gated. The threshold is unchanged.
   - With the honest baseline, synthetic top~coarse sits just below the k-means mean (0.896 vs 0.901, range 0.894–0.909) and fine sits just above (0.940 vs 0.936). Quality is judged on 20NG and DBpedia, where it currently fails.
2. **The public-data runs.** Results are in `eval/results/`, from 2026-12-19: default title mode gated concat, k-means baselines at a fixed k (gate 7 and 10 rows above), size-weighted Ward (step 6). Values in brackets are the 2026-12-17 runs, before size weighting, with the same fixed-k bars. Re-runs with cached embeddings take 215 s (20NG) and 89 s (DBpedia), peak memory 2.44 GB and 1.67 GB. The first, uncached runs took 78 and 28 minutes, almost all of it embedding.

   | Gate | 20NG | DBpedia |
   |---|---|---|
   | Nesting | PASS, 0 (was 115 before `af6c41f`) | PASS, 0 |
   | Robustness (drop 10%, ARI ≥ flat k-means) | **FAIL** 0.470 vs 0.610 at k 60 [0.403] | PASS 0.432 vs 0.374 at k 227 [0.424] |
   | Seed ARI (info only; target 0.9) | 0.452 [0.394] | 0.423 [0.444] |
   | Quality, top level (AMI ≥ k-means mean at gold k) | PASS 0.582 vs 0.530 at k 7 (range 0.527–0.554) [0.553] | PASS 0.350 vs 0.350 at k 9 (0.337–0.361) [FAIL 0.343]; unrounded 0.3505 vs 0.3502 |
   | Quality, Conservative | PASS 0.650 vs 0.636 at k 20 (0.629–0.643) [FAIL 0.633] | PASS 0.622 vs 0.618 at k 70 (0.607–0.631) [FAIL 0.600] |
   | Quality, Balanced | – | PASS 0.659 vs 0.627 at k 219 (0.609–0.638) [0.634] |
   | Title gate (0.5-point tolerance) | PASS gated concat 0.382 vs body-only 0.367 [0.381 vs 0.360] | PASS gated concat 0.410 vs body-only 0.412 [FAIL 0.261 vs 0.283] |
   | Junk-title robustness (≤ 3 points lost) | PASS 0.8 [1.0] | PASS −0.4 [1.4] |
   | Speed, names, `_Unsorted`, determinism, monotonic counts, churn | PASS | PASS |

   - **What size weighting changed** (2026-12-19, experiments.md E17, E18): 20NG goes from 2 failures to 1, DBpedia from 3 to 0. These are one run at seed 0. Over seeds 0–9 (E18), the gains hold at Conservative and Balanced. DBpedia's top level is a coin flip against the bar (clears at 6 of 10 seeds), and 20NG's gains are smaller than this run shows (top +0.010, Conservative +0.009 on average). DBpedia's title pass is inside the 0.5-point tolerance.
   - **What the fixed k changed** (2026-12-17, before size weighting): our own scores were identical to the day before; only the bars moved. On DBpedia, k-means at the true 219 categories scores lower than at our 172 (0.627 vs 0.653), so Balanced passes. On 20NG, k-means at the true 20 groups scores higher than at our 22 (0.636 vs 0.630), so Conservative now fails by 0.003. Our folder count still affects our own score, but no longer the bar.
   - **Robustness:** on 20NG the plan moves much more than k-means when 10% of notes are dropped (0.470 vs 0.610, up from 0.403 before size weighting). On DBpedia we beat k-means at the fixed k. Seed ARI is low for k-means too (E4), so it isn't gated.
   - **Where 20NG's robustness goes** (experiments.md E13, before size weighting): at Balanced, ARI 0.405 after a full rebuild. Keeping the full run's micro-clusters raises it to 0.596, and keeping its tree too raises it to 0.953. So the cuts are stable, and the movement comes from re-drawing the micro-clusters and, more, from rebuilding the Ward tree on slightly changed units.
   - **Why DBpedia quality was low** (experiments.md E14, before size weighting): not seed luck (ours spans 0.624–0.647 at Balanced over 10 seeds; k-means 0.646–0.660). The size-target cut (step 7) peels a few outlying notes off a parent, attaches them back as "tiny" parts, and leaves the rest unsplit: 56% of notes sit in Balanced folders over 3× the target, against 1.5% for k-means. A tree on notes cut globally at the same folder counts scores 0.677, above k-means' 0.653 (one run; tested only at 5,000 notes).
   - **Titles:** the blend was replaced by gated concat on 2026-12-16 (design §8.2). AMI rose by about 0.05–0.10 on both datasets, for us and for k-means alike, since both use the same vectors. On 20NG titles clearly help (0.381 vs body-only 0.360 pair-F1). On DBpedia, whose titles are entity names, body-only was ahead before size weighting (0.283 vs 0.261); now the two are level (0.412 vs 0.410).
   - **Replan after adding 10% new notes** changed the folder id of about **86%** of existing notes on both datasets (`replan_moved_share`; not gated).

   Neither dataset runs in CI by default: the `public_eval` job is manual.
3. **Churn can't fail as written.** The churn gate (8) uses incremental mode, which never moves old notes. Replan movement is ungated: 34% in the 300-note example and 86% on 20NG. Seed ARI is only meaningful above 4,000 notes. Below that the seed is unused, and it always reads 1.0.
4. **Blend re-homes few misfiled notes on real text.** 12 of 41 in the example, against ≥ 90% on synthetic. The synthetic folders and vocabulary may make it easy. Unmeasured on 20NG and DBpedia, which have no folders.
5. **Ward on cosine distances.** Not textbook Ward. Units are weighted by size since 2026-12-19 (E17, E18). The cosine distance itself is unmeasured on its own; E17's exact-Ward variant on raw centroids changed both things at once and scored worse (experiments E2).
6. **Any note with a `date` goes to Journal** (step 3½). This must be decided before stage-1 extractors fill `date`.
7. **New notes can grow a folder past 80**, because incremental mode never re-splits or renames.
8. **Notes with an empty body and an informative title** are placed at the nearest folder with no similarity floor. Since `af6c41f` they nest (step 7). A duplicate whose original is title-only still goes to `_Unsorted`, because duplicates are resolved before title-only notes are placed.
9. **Public-data levels are tuned to the known category counts** (step 7). The AMI comparison with k-means uses the same k, so it stays fair. But the folder counts aren't something the organizer found on its own.
10. **Truncation.** Text past 512 tokens is never seen: 18 of 290 posts in the example. How real notes will be split into sections is not designed in code yet (stage 1).
11. **The speed gate excludes embedding.** On this laptop, embedding the 18,262 unique 20NG post bodies took about 50 minutes (23:40 to about 00:30 on the first run).
