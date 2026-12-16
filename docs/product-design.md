# corpus: product design

**Status:** draft v0.3 · 2026-12-11 · no code yet
**How this was produced:** six reviewers, each with a fixed role (product manager, UX designer, systems architect, ML/IR engineer, heavy user, skeptic/competitive analyst), debated in three rounds. Rounds 1–2 set the foundations. Round 3 redesigned the product around scope decisions from the owner (§2). This document records the consensus, how each disagreement was decided, and the dissent that remains (§20). Claims about other products, apps and models carry a source link. Numbers marked *(guess)* are targets to calibrate, not measurements.

---

## 1. Summary

`corpus` collects a person's writing from the apps and folders where it lives: Obsidian, Word documents, Joplin, Notion exports, and later OneNote. It then **stores everything as a standardized library of separate folders, organized the way the user chooses**:
- **conservative**: a few broad folders
- **liberal**: many fine-grained folders
- and, independently, how far the new structure may depart from the user's existing folders

The user compares the options side by side, with charts, before anything is written. Applying a plan can be undone, and the original files are never modified.

The organizer is the core. It is built and tested first as a **standalone component** against public datasets with known hierarchies, then against the owner's own files. Nothing else moves forward until it passes (§9). An optional **simplified copy** merges duplicates, then uses a local LLM to restructure each note and cut the fluff. It is written to a separate folder with every fact checked against the source (§13). Search, the MCP server, local summaries and highlighting come after the organizer and are built on the same store.

## 2. Owner decisions (binding)

1. **Main goal:** store files in standardized, separate folders according to the user's preference for conservative or liberal divisions.
2. Discover and pull in writing from the user's writing apps **on its own**, read-only.
3. **Statistics and visuals:** pie charts, trees and similar.
4. The organizer is built **separately, made testable, and tested before moving on**.
5. **English only** for now.
6. **Free local LLMs by default.** Claude is allowed only as an opt-in, per-folder rewriter for simplified copies (decision 10). Target hardware: NVIDIA RTX 2050 with 4 GB VRAM, 15.4 GB RAM, Ryzen 7 5800HS.
7. **The first version is for the owner's files only.** Evaluation uses the owner's corpus plus public and synthetic data.
8. Highlighting important parts comes later. The phase-1 data model must support it.
9. **An option to simplify:** cut duplicates, then have the LLM restructure each note and cut the fluff. The result is written to a separate folder (§13).
10. **Claude as a second rewriter** (2026-12-13): opt-in per folder, next to the local model, with a Claude Code skill as the front end, both in session and as an API batch. Designed now, built only after the local Standard/Condensed gates are measured (§13.1).

## 3. Positioning

Several free tools already file documents into folders using local LLMs:
- **LlamaFS** renames and moves files using Llama 3 ([github](https://github.com/iyaja/llama-fs)).
- **Local-File-Organizer** runs on-device with Llama 3.2 3B and LLaVA ([project](https://awesome.ecosyste.ms/projects/github.com%2FQiuYannnn%2FLocal-File-Organizer)).
- **AI File Sorter** is a Windows app using local models that applies changes after approval ([about](https://alternativeto.net/software/ai-file-sorter/about/)).
- **Note Companion** files Obsidian inbox notes and supports Ollama ([listing](https://community.obsidian.md/plugins/fileorganizer2000)).

These tools generally **classify one file at a time and move or rename the original**. `corpus` differs in six ways:

| `corpus` | Typical per-file organizer |
|---|---|
| Organizes the **whole corpus at once**, with a granularity control | One file at a time, against a fixed set of categories |
| **Side-by-side previews** of several structures, with charts, before writing | Approve or reject a list of moves |
| **Never touches originals**; builds a separate standardized library | Moves and renames the real files |
| **Stable** as files are added; reorganizes only on request | Re-classifies each time |
| One home per file plus links for multi-topic notes such as daily notes | One folder per file |
| Pulls from **several apps** into one format | Usually one folder or one app |

If the preview-and-undo loop is not clearly better than an approve step, `corpus` is "AI File Sorter with extra steps" (the skeptic's test). Whether this combination is unserved is unverified as a negative: the search found none, which isn't proof.

The earlier positioning still holds for the later stages: a portable, cited corpus that people, Obsidian and agents can use.

## 4. Principles (non-negotiable)

1. **Sources are read-only.** A CI test hashes the whole input tree before and after every run, and any change fails it. App databases are read from copies.
2. **Nothing is written without a preview.** Every change to the library comes from a plan the user has seen, and every apply can be undone.
3. **No surprises.** No network use without explicit configuration. New sources are announced, never auto-ingested. Nothing is silently dropped: failures, skipped placeholders, `_Unsorted` files and orphaned corrections are all listed.
4. **Stable.** IDs survive renames. User pins and renames beat the model on every run. New files join existing folders; reorganizing happens only when asked.
5. **Works with no LLM.** Organizing, folder names (from keywords), titles, duplicates and charts all run without a model. A local LLM only polishes names and titles.
6. **Light by default.** No PyTorch in the default install. Embeddings run on CPU via ONNX.

## 5. The preference model: conservative vs liberal

All six reviewers concluded that the owner's choice is **two independent controls**:

| Control | Question it answers | Settings |
|---|---|---|
| **Granularity** | How finely should things be divided? | **Conservative** · **Balanced** (default) · **Liberal**, plus an advanced target folder size |
| **Departure** | How far may the new structure move away from my existing folders? | **Keep**: existing top folders stay; sort and split only inside them · **Blend** (default): coherent existing folders kept, strays re-homed · **Rebuild**: content alone decides |

They have to be separate because useful combinations exist on both diagonals. For example, "Liberal + Keep" means finer folders inside the user's existing top level. Departure can be set **per source** (e.g. Keep for the Obsidian vault, Rebuild for `Documents/`). Granularity is global, with per-folder overrides.

**Granularity presets** (*all guesses*, scaled by corpus size, calibrated in stage 1):

| Preset | Files per leaf folder | Max depth | Rough count at 2–9k files |
|---|---|---|---|
| Conservative | 40–80 | 2 | 8–15 top folders |
| Balanced | 12–25 | 3 | 20–35 leaf folders |
| Liberal | 5–12 | 3–4 | 50–80 leaf folders |

These rules apply at every setting:
- Folders have at least 3 files; smaller ones merge into their parent.
- Folders have at most 80 files; larger ones are split.
- Files that fit nowhere go to an explicit `_Unsorted` folder, which is always visible and has a target of ≤5–10% of files.

**The presets nest.** Every Liberal folder lies entirely inside one Balanced folder, and every Balanced folder inside one Conservative folder. They are cuts of one hierarchy, not three separate groupings, so switching presets feels like zooming in or out rather than reshuffling. This is checked in CI (§9).

**Locks and pins** are stored in `corrections.yaml` and survive any change of setting:
- lock a folder (e.g. `Journal` never merges with work topics)
- pin a file to a folder
- rename a folder
- pin a title

## 6. Experience

### 6.1 First run: discover, show, confirm
```
corpus init --discover
```
This reads **only well-known config paths**; it doesn't crawl the disk. It lists one row per source, **unchecked by default**, showing path, item count, size, placeholder count and access method. Sources with no readable local store show **"Export needed"** rather than being hidden. The user ticks sources, which are saved to `corpus.toml`. A source that appears later is announced but never added automatically.

### 6.2 Choosing a structure
```
corpus organize --preview                      # all three granularity presets, at the chosen departure
corpus organize apply --preset balanced --departure blend
corpus organize undo                           # switch back to the previous generation
corpus organize --replan                       # full reorganize, always via a preview
```
`--preview` writes nothing to the library. It opens a self-contained `preview.html` with **three columns side by side**, one per preset. Each column shows:
- a treemap of the proposed tree
- folder count, depth, median and largest folder size, and `_Unsorted` share
- the **percentage of files leaving their current folder**
- a folder-size histogram
- a **Sankey diagram from current folders to proposed ones**

Clicking a folder shows how its name was produced (keywords or LLM) and 8 sample titles, each with a one-sentence "why". Adjustments (rename, merge, split, pin) produce a `corrections.yaml` snippet and a ready-to-copy command, because a static page can't write files. The v0.x viewer makes these actions clickable later.

**Re-runs lead with a diff:** "212 files would move, 9 folders renamed, 14 pinned files stay". New files go into existing folders and are flagged "new since last run".

### 6.3 Other commands
`corpus status` (changes, failures, orphans), `corpus report` (opens `report.html`), `corpus label pairs|intruder` (evaluation labelling, §9), `corpus doctor` (placeholders, quarantined files, config, Ollama and driver check).

## 7. The library: what "store" means

| Option | Verdict | Why |
|---|---|---|
| Hardlink | **Banned** | A hardlink is the same file under a second name ([MS](https://learn.microsoft.com/windows/win32/fileio/hard-links-and-junctions)). Editing the library copy would edit the source. It also can't cross volumes. |
| Symlink | **No** | On Windows it needs admin rights or Developer Mode ([MS](https://blogs.windows.com/windowsdeveloper/2016/12/02/symlinks-windows-10/)). Too fragile. |
| Copy of the original | **Opt-in** (`--snapshot`) | It doubles disk use and forces cloud placeholders to download. |
| **Standardized `.md` + reference** | **Default** | Normalized text plus frontmatter that points back to the original |

**A library file:**
```markdown
---
id: d_7f3a9c
title: Q3 Vendor Pricing Review          # derived; original kept below
original_title: scan_0034
title_source: derived
source_app: documents
source_path: C:/Users/<me>/OneDrive/Documents/scans/scan_0034.pdf
original: file:///C:/Users/<me>/OneDrive/Documents/scans/scan_0034.pdf
content_hash: blake2b:…
placed_by: body (title failed junk gate)
also_in: [Budget 2024]
---
…normalized text…
```

**Layout and naming:**
```
%USERPROFILE%\corpus-library\          # default location: outside OneDrive (Desktop here is OneDrive-synced)
  .corpus-library                      # marker: corpus only deletes inside a folder carrying it
  index.md                             # home; one index.md per folder, listing links from other folders
  Vendor Contracts\
    Q3 Vendor Pricing Review.md
  Journal\2026\
    2026-03-05 Daily Note.md
  _Unsorted\
  _conflicts\                          # library files the user edited; never overwritten
  .generations\                        # last 5 applied plans, for undo
```
- **Folders:** Title Case, 1–4 word noun phrases, ≤40 characters, no numeric prefixes or emoji.
- **Files:** `Title.md`, or `YYYY-MM-DD Title.md` for dated notes. A derived title replaces a junk one, and the original name stays in frontmatter.
- **Paths:** the characters `<>:"/\|?*` are removed, full paths stay under ~200 characters (Windows' classic limit is 260), and name collisions get ` (2)`, assigned in `doc_id` order so results are deterministic.
- **App sources without a file** (Joplin, Notion, later OneNote) keep their raw payload in a content-addressed blob store so the library can be rebuilt.

**Writing:** the materializer turns a plan diff into journaled, crash-safe `os.replace` moves. Apply writes a new generation and switches to it atomically, and undo switches back. In v1 the library is a derived, read-only artifact. Syncing it to OneDrive requires a flag and a size warning, because a reorganize there would trigger a mass re-upload *(guess)*.

## 8. The organizer

### 8.1 Interface (standalone and pure)
```python
organize(items: list[DocFeatures], prefs: Prefs, prior: Plan | None,
         pins: Pins, embed: Embedder) -> Plan
```
- **No I/O.** Embeddings are injected, and tests use cached vectors. Output is deterministic for a given seed, and shuffled input produces a byte-identical plan.
- **`DocFeatures`** (a JSONL fixture): title candidates, section texts and vectors, source folder, source app, links, dates, duplicate group.
- **`Plan`** lists folders (id, name, name source, parent) and members (doc, home or link, score, reason).
- **CLI for testing in isolation:** `corpus organize items.jsonl --preset liberal -o plan.json`. The extractors aren't needed.

### 8.2 Method
1. **Type rules first.** Dated daily notes go to `Journal/YYYY/`. Exact duplicates and version families sit with their canonical copy.
2. **Representation.** One `bge-small-en-v1.5` vector per section (384 dimensions, 512-token limit; [model card](https://huggingface.co/BAAI/bge-small-en-v1.5)), computed on CPU via fastembed so the GPU stays free. The document vector is the length-weighted mean of its section vectors.
3. **Title vs body (the owner's earlier requirement, now used for placement):**
   - Junk-title gates come first: `untitled`, `document\d*`, `scan_\d+`, bare dates, ID strings and PDF metadata like "Microsoft Word - x.doc". A junk title gets weight 0, so the body alone decides.
   - Otherwise `v = norm(α·title + (1−α)·body)` with `α = 0.3 · s`. Here *s* is the self-retrieval score `1 − log(r)/log(N)`: use the title as a query over all documents and find the rank *r* of the file's own body. The 0.3 is a guess.
   - This blend must beat two simple baselines, embedding `"{title}\n\n{body}"` as one string and body-only, or it is replaced by the better baseline. Derived titles never count as title evidence, because they come from the body.
   - **Outcome (2026-12-16):** the blend lost to concat in every measured run and to body-only on DBpedia. The default is now *gated concat*: `"{title}\n\n{body}"`, or the body alone when the title fails the junk gate. The blend stays as an option.
4. **Hierarchy.** k-means into about 2√n micro-clusters, then average-linkage agglomerative clustering on their centroids. This scales to about 20k documents in 15 GB *(guess)*. Distances are adjusted by structure the user already created:
   `d' = d · (1 − β·linkfrac) · (1 − λ·samefolderfrac)`
   - β ≈ 0.3 *(guess)* lets wikilinks pull documents together.
   - **λ is the departure control:** Keep ≈ 0.9 plus a hard constraint on top-level folders, Blend ≈ 0.5, Rebuild = 0.
5. **Cut** (the granularity control): work top-down, splitting nodes above the maximum size or below a cohesion threshold, and stopping at the minimum size or maximum depth. Files below a similarity floor go to `_Unsorted`. Changing the preset only re-cuts the same tree, with no re-embedding.
6. **Multi-topic files.** Each file gets one home folder from its document vector. Sections of ≥150 words whose nearest folder differs are linked from that folder's `index.md` ("also here: 2026-03-05 § Vendor call"). **Files are never split** into fragments.
7. **Folder names.**
   - Default: c-TF-IDF keywords.
   - Optional local-LLM polish: a 1–4 word name from the keywords plus the 5 most central titles, unique among sibling folders. A name that shares no word with the keywords is rejected.
   - The LLM name becomes the default only if the owner prefers it in a blind A/B test (>60% *(guess)*).
   - User renames are pinned.
8. **Stability.** A new file joins the nearest leaf folder if its similarity clears that folder's 10th-percentile member similarity; otherwise it goes to `_Unsorted`. Full reorganizing only happens via `--replan`. Folder IDs and names carry across replans by Jaccard overlap plus Hungarian matching, and pinned files never move.

**Rejected:** flat Louvain at several resolutions, because its levels don't nest. UMAP+HDBSCAN, because it is stochastic, sensitive to parameters, and dumps many documents into "noise". Using the rarity of a title's words (IDF) as informativeness. Hand-tuned weights without evaluation.

## 9. Testing the organizer: the gate before anything else

**Datasets:**

| Set | What it tests |
|---|---|
| **Synthetic, committed** (~300 items) | junk titles, multi-topic daily notes, duplicates, empty bodies, pins |
| **20 Newsgroups**: 18,846 posts in 20 groups whose dotted names (`comp.*`, `rec.*`, `sci.*`…) form a 2-level tree ([sklearn](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)) | Conservative should recover the prefixes and Liberal the groups. Subject lines serve as titles, with 30% corrupted to junk. |
| **DBpedia Classes**: 3 levels with 9 / 70 / 219 classes ([Kaggle](https://www.kaggle.com/datasets/danofer/dbpedia-classes)), 5k sample | all three presets against all three levels |
| **Owner's corpus**, kept local and never committed | ~300 stratified "same folder?" pairs (30% held out), a 30-folder intruder test, existing vault folders as weak labels. About 1–2 hours of labelling *(guess)*. |

**Gates** (thresholds are guesses, fixed before the first run and then not moved):

| Check | Gate |
|---|---|
| Nesting and monotonicity: folder count rises Conservative < Balanced < Liberal, and every finer folder sits inside one coarser folder | 100%, asserted in CI |
| Determinism: same seed or shuffled input | byte-identical plan |
| Robustness: drop 10% of notes, rebuild | ARI on the remaining notes ≥ flat k-means at the folder count the Balanced level aims for, same drops (until 2026-12-17: at our own k) |
| Seed stability (reported, not gated) | ARI between seeds 0 and 1; target 0.9 |
| Churn: adding 10% new files | ≤ 5% of existing files move |
| Departure = Keep at λ=1 | reproduces the user's folders exactly |
| Matching the reference categories (AMI and pairwise F1) on 20NG and DBpedia, at the matched level | beats k-means at the number of reference categories (until 2026-12-17: at our own k) and BERTopic defaults |
| Junk-title robustness | ≤ 3 F1 points lost with 30% junk titles; the default title mode ≥ body-only |
| Section placement on synthetic daily notes | ≥ 80% |
| Pins | honoured 100% |
| Speed | 10k items in under 2 minutes on CPU |
| Owner: pairwise F1 on held-out pairs | ≥ 10 points above both "keep existing folders" and k-means |
| Owner: intruder test (spot the odd file in a folder) | ≥ 80% |
| Owner: folder names rated acceptable | ≥ 80% |

**Owner decision 2026-12-17:** the k-means baselines use a fixed k (the number of reference categories for quality; the folder count the Balanced level aims for, documents ÷ level-3 target, for robustness), not our own folder count. Compared at our own k, a cut that made more folders passed two DBpedia gates while its own scores fell, because k-means got worse faster (experiments.md E15). The thresholds themselves are unchanged.

**Headline metric (the deciding one): keep rate.** Sample 100 random files from the owner's chosen preset after applying it. The owner would leave **≥85%** where they are and keep **≥80%** of folder names unrenamed *(guesses)*. It is measured at first apply and again after 4 weeks of new files. Below that, the organizer isn't done, whatever F1 says. It is only valid while **0 source bytes have changed**.

**Exit:** stage 0 is done when every public-data gate is green in CI. Stage 1 is done when the owner gates and the keep rate pass. Only then does stage 2 start (§17).

## 10. Sources and connectors

`Source` interface: `discover()`, `snapshot(cursor)`, `fingerprint()`.

Safety rules:
- Discovery reads well-known config paths only.
- Each source needs one-time confirmation.
- `corpus` never launches an app or writes to one.
- App SQLite databases are copied (with their `-wal` file) via the SQLite backup API and opened `mode=ro`.
- An unknown schema fails closed.
- API tokens go in the OS keyring.

| Order | Source | Access | Notes |
|---|---|---|---|
| 1 | `Documents`, `OneDrive/Documents` (covers Word) | filesystem scan | Cloud placeholders carry `FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS`, and reading one triggers a download ([MS](https://learn.microsoft.com/en-us/windows/win32/fileio/file-attribute-constants)). They are listed and skipped by default. |
| 1 | Obsidian | vault paths from `%APPDATA%\obsidian\obsidian.json` ([how Obsidian stores data](https://obsidian.md/help/Files+and+folders/How+Obsidian+stores+data)); plain Markdown | The list may only hold recent vaults, so the user confirms it. |
| 2 | Joplin | primary: the documented Data API on `localhost:41184` with a token ([docs](https://joplinapp.org/help/api/references/rest_api/)), which needs the app running; fallback: a `backup()` snapshot of `~/.config/joplin-desktop/database.sqlite` ([profile spec](https://joplinapp.org/help/dev/spec/user_profile)) behind a schema guard | The local DB is **unencrypted even with E2EE** ([forum](https://discourse.joplinapp.org/t/is-the-local-database-unencrypted/35084)), so treat it as sensitive. |
| 3 | Notion | the official "Markdown & CSV" export zip ([help](https://www.notion.com/help/export-your-content)), dropped into a watched folder | Not the desktop cache, which Notion describes as best-effort offline storage ([blog](https://www.notion.com/blog/how-we-made-notion-available-offline)). The API only sees pages shared with an integration ([docs](https://developers.notion.com/reference/post-search.md)), so it is a later opt-in. |
| 4 | OneNote | Microsoft Graph, `Notes.Read`, returns HTML ([MS](https://learn.microsoft.com/en-us/graph/api/page-get)). App-only auth ended 2025-03-31, so it is delegated only ([MS](https://learn.microsoft.com/en-us/graph/integrate-with-onenote)) and needs an app registration plus device-code login. | **Deferred.** `.one` parsers either extract only embedded files or don't support desktop `.one` ([pyOneNote](https://github.com/DissectMalware/pyOneNote), [onenote_parser](https://docs.rs/crate/onenote_parser/1.1.1/source/README.md)). Stopgap: the user exports to PDF/docx. OneNote for Windows 10 reached end of support on 2025-10-14 ([MS](https://support.microsoft.com/onenote/what-is-happening-to-onenote-for-windows-10)). |

**Extraction** (unchanged from v0.1 of this design):
- `markdown-it-py` for Markdown/Obsidian, with a small tokenizer for wikilinks, embeds and `^blocks`.
- `python-docx` for `.docx`.
- `pypdfium2` for text PDFs, with sections from bookmarks or one per page and no layout code.
- `trafilatura` for HTML, and Joplin's own Markdown.
- Docling is an opt-in extra. OCR comes later.

## 11. Local LLM (free, local only)

**What needs no LLM:** embeddings, clustering, placement, duplicates, junk-title detection, keyword folder names, extractive summaries and keyphrase titles. The product works fully without a model.

**What uses one (optional):**

| Task | Volume | Time at ~20 tok/s |
|---|---|---|
| Folder-name polish | ~100–300 short calls | minutes |
| Derived titles for junk-titled files | ~3k calls *(guess)* | 1–2 h *(guess)* |
| Simplified copies, Standard or Condensed (§13) | ~400–650 output tokens per 500-word note | ~6–10 h per 1,000 notes; opt-in per folder, overnight |
| Document summaries (later stage) | 10k × ~150 output tokens | ~21 h, an overnight opt-in, never inside the organizer loop |

**Runtime and models:** Ollama ([GPU requirements](https://docs.ollama.com/gpu): compute capability ≥5.0; Windows driver ≥551.61, so `corpus doctor` checks it).

| Model (Q4_K_M) | Size | Fit on 4 GB |
|---|---|---|
| `llama3.2:3b` | ~2.0 GB | fits |
| `qwen3:4b` | ~2.5 GB ([registry](https://registry.ollama.ai/library/qwen3:4b)) | fits, with a ~4k context |
| `gemma3:4b` | ~3.3 GB ([registry](https://registry.ollama.ai/library/gemma3:4b)) | too tight once the KV cache is added *(guess)* |

- **Speed:** the RTX 2050 has ~112 GB/s of memory bandwidth ([notebookcheck](https://www.notebookcheck.net/Nvidia-GeForce-RTX-2050-MX550-and-MX570-graphics-cards-unveiled-for-low-cost-gaming-laptops.586728.0.html)). A third party reports ~22 tok/s for a 4B Q4 model on this card ([llmrun](https://llmrun.dev/gpu/rtx-2050-laptop)). Plan on ~20 tok/s and **benchmark first** with `ollama run --verbose`.
- **Structured output:** JSON-schema output via `format` ([docs](https://docs.ollama.com/capabilities/structured-outputs)) and `think=false` ([docs](https://docs.ollama.com/capabilities/thinking.md)). A reported bug drops JSON enforcement with thinking off on some Qwen templates ([#14645](https://github.com/ollama/ollama/issues/14645)), so every response is validated.

## 12. Statistics and visuals

All charts are offline and self-contained. Apache ECharts is vendored into Jinja templates with the data as JSON ([features](https://echarts.apache.org/en/feature.html): treemap, sunburst, Sankey, heatmap, calendar). Plotly was rejected: its offline export embeds ~3 MB of plotly.js per file and adds a Python dependency ([docs](https://plotly.com/python/interactive-html-export/)).

| Chart | Question it answers | Where |
|---|---|---|
| **Treemap**, sized by files or words, coloured by source app, click to zoom | What does the library look like? | preview (×3), report |
| **Sunburst** (≤2–3 levels) | The same, as a radial tree | report |
| **Sankey**, current folders → proposed | How much will this change my structure? | preview |
| Folder-size **histogram**, one per preset | How do the presets differ? | preview |
| **Pie/donut**, only for ≤5–6 slices (file types, source apps) | Where does my writing come from? | report |
| Horizontal **bars** (6 or more categories) | Counts per app or folder | report |
| **Stacked monthly bars**, words written by app or top folder | When and where did I write? | report |
| **Calendar heatmap** | Daily-note habit | report |
| **Health strip**: processed / skipped / failed, junk titles, duplicates, `_Unsorted` % | Is anything being lost? | report |

Every chart has a data-table toggle and a colour-blind-safe palette. No 3D, word clouds or network hairballs.

## 13. Simplified copies: dedupe, restructure, cut the fluff

`corpus simplify` writes a **second, separate folder** (`corpus-simplified/`, next to the library) with a cleaner version of every note:
- duplicates merged
- each note restructured into clear headings and bullets
- filler removed

The originals and the library (§7) are untouched. Like everything else, the simplified folder is a derived view that can be rebuilt. It mirrors the folder plan the user applied, so simplified notes sit in the same organized folders.

**Three levels**, chosen per folder:

| Level | What it does | LLM |
|---|---|---|
| **Light** | merges duplicates and version families into one note; removes boilerplate by rule; normalizes headings, lists and whitespace | none; instant |
| **Standard** | Light, plus the local LLM rewrites each section into clear headings and bullets and drops filler, hedging and repetition. **Every fact is kept.** | yes |
| **Condensed** | Standard, with a tighter structure: related sections merge under fewer headings, a point repeated across sections is stated once, prose becomes terse bullets, parallel items become a table, and decisions, action items and open questions are gathered under their own headings. **Every fact is still kept.** It is not a summary: no passage is replaced by a shorter account of it. | yes |

Simplify never summarizes. Both LLM levels restructure and tighten the wording while keeping all of a note's content. Only fluff, duplicates and repetition are removed, and every removal goes in the cut log.

**Pipeline:**
1. **Group duplicates.** Exact duplicates and version families (§8.2) become one simplified note, built from the newest copy and listing every source.
   - Near-duplicate paragraphs across different notes (MinHash on paragraphs, Jaccard ≥ 0.8) are kept in the oldest note.
   - Everywhere else, the paragraph is replaced by a link to that note.
2. **Rule-based fluff removal.** Each removal is logged. Removed by rule:
   - empty headings and sections
   - unfilled template placeholders
   - email signatures and "Sent from my…" lines
   - unsubscribe and tracking footers
   - web-clip clutter (navigation, cookie notices, share buttons)
   - repeated lines and stray whitespace
3. **LLM restructure** (Standard and Condensed only).
   - The model sees one section at a time and returns JSON: `{heading, bullets: [{text, source_block_ids}]}`.
   - It runs on the local model through Ollama with thinking off and a validated output schema (§11).
4. **Verification of every section:**
   - **Nothing important lost.** Every number, date, URL, email address, proper noun, `- [ ]` task and wikilink in the source section must appear in the output, at both Standard and Condensed. Condensed may move a fact to another heading or merge two statements of it, but may not drop it.
   - **Nothing invented.** Every number, date and name in the output must string-match the source blocks it cites. A local entailment (NLI) check is added later (§15).
   - **On failure,** that section falls back to its Light version, marked `unverified-rewrite`. It is never silently kept.
5. **Output.** Each note is Markdown with frontmatter: `sources` (every file in the family), `level`, `model`, `prompt_hash`, `compression` (words out ÷ words in) and `verified`. It also gets a sidecar `Note.cuts.md` listing every removed line and paragraph, so the user can audit what disappeared.

**Stability:**
- Rewrites are cached by `(source hashes, level, model, prompt_hash)`, so only changed notes are rewritten.
- Edits the user makes in the simplified folder are moved to `_conflicts/`, never overwritten.

**Cost on the target machine** (~20 tok/s, not yet measured): a 500-word note needs ~400–650 output tokens, about 20–35 s.
- 1,000 notes take ≈ 6–10 hours.
- 10,000 notes take ≈ 2.5–4 days.

So Standard and Condensed are opt-in per folder, run overnight, can be resumed, and are always preceded by `corpus simplify --estimate`. Light needs no model.

**Gates before Standard and Condensed ship** (thresholds are guesses):

| Check | Gate |
|---|---|
| Facts kept (numbers, dates, names, URLs, tasks) in Standard and Condensed, measured automatically on every run | ≥ 99% |
| Sentences not supported by the source, in a 50-note audit by the owner | ≤ 2% |
| Compression (a sanity range, not a target: words fall only because fluff and repetition go) | Standard keeps 50–80% of the words, Condensed 35–65% |
| Content kept in Condensed: points in the source section with no counterpart in the output, in a 50-note audit by the owner | ≤ 1% |
| Owner prefers the simplified note in 30 blind pairs | ≥ 70% |
| Duplicate families: precision on a sampled audit | ≥ 0.95 |

**Later option, folder digests:** one note per folder that consolidates its notes into a single structured overview, with every bullet linked to the note it came from. It is built only after the Condensed gates pass.

### 13.1 Claude as a second rewriter (designed now, built after the local gates)

**Owner decision (2026-12-13):** Claude may rewrite notes at the Standard and Condensed levels as a second option next to the free local model, switched on **per folder**. It is built only after the local Standard and Condensed gates above have been measured, so Claude is compared against a known baseline rather than adopted on faith. The local model stays the default. With no folder opted in, nothing leaves the machine.

**Two ways to run it, both started from one Claude Code skill (`/simplify-notes`):**

| Mode | How it works | Suits | Cost |
|---|---|---|---|
| **In session** | The skill reads a folder's sections from `corpus simplify --export-sections` and Claude Code itself rewrites them into the same JSON shape (`{heading, bullets: [{text, source_block_ids}]}`). It then hands the result back with `corpus simplify --import`. | small folders, while the owner is present | counts against the owner's Claude subscription; no API key |
| **API batch** | The skill picks folders, shows `corpus simplify --estimate --engine claude`, and on confirmation starts `corpus simplify --engine claude`. That submits one Message Batches request per run. Results are collected when the batch ends, so the run can happen overnight and resume. | large folders, unattended | billed per token on the Anthropic API at batch rates (half the standard price); needs `ant auth login` or `ANTHROPIC_API_KEY` |

**Same checks as the local model.** Claude output goes through step 4 of the pipeline unchanged: nothing lost, nothing invented, fallback to Light marked `unverified-rewrite`, and a cut log. The rewrite cache key gains the engine, `(source hashes, level, engine, model, prompt_hash)`, so switching a folder between engines never mixes results. Frontmatter records `engine: claude` and the model ID.

**Model and request shape.** Default model `claude-opus-5-5`, configurable in `corpus.toml`. Output is constrained with structured outputs (`output_config.format`) against the same section schema, and is still validated. A response with `stop_reason: "refusal"` is treated as a failed section and falls back to Light. The Batches API doesn't accept server-side fallbacks.

**Privacy rules (amending §16 for opted-in folders only):**
- Opt-in is per folder, written to `corpus.toml`, and listed by `corpus status`. Locked folders (e.g. `Journal`) need a second, explicit confirmation.
- `.corpusignore` and per-folder exclusions apply to Claude calls exactly as to local LLM calls.
- `--estimate` shows the files, words, estimated tokens and estimated dollars before any request is sent.

**Cost on the owner's corpus** *(guess, to be measured)*: a 500-word note is ~1.2k input tokens with the prompt, plus ~0.5–1k output tokens including thinking. On `claude-opus-5-5` at $4 / $20 per million tokens, with the batch discount, that is roughly **$7–12 per 1,000 notes**. Prices are from the Anthropic model table cached 2026-11-03.

**Gate for making Claude available on a folder type:** in the same 30 blind pairs as the local model, the owner prefers Claude's version ≥ 70% of the time **and** Claude's facts-kept rate is ≥ the local model's. If Claude doesn't beat the local model, it stays an advanced option with no default.

## 14. Store, IDs and the annotation layer (unchanged foundations)

These carry over from v0.1 of this design:
- **The state store:** one SQLite file (WAL, FTS5, later `sqlite-vec`) is the source of truth. It lives in local app data, not in a synced folder. The library and reports are renders of it.
- **Stable IDs:** `doc_id` is assigned on first sight. Renames are matched by content hash, then by MinHash for rename-plus-edit. Deleted files get tombstones.
- **Caching:** cache keys are versioned by `(input_hash, stage_version, model_id, prompt_hash)`, so only changed files are reprocessed.
- **Corrections:** `.corpus/corrections.yaml` holds pins, locks, renames, title pins and highlight rejections. It is imported on every run as hard constraints, and orphaned entries are listed.
- **The annotation table** (for later highlighting and citations) is built now:
  - W3C-style quote and position selectors ([model](https://www.w3.org/TR/annotation-model/))
  - re-anchoring by offset → quote → fuzzy match → `orphaned`
  - `kind`, `origin` (import / rule / model / user) and `status` fields
  - the user's existing highlights (`==text==`, docx highlights and comments, PDF annotations where a permissive library can read them) imported as ground truth

## 15. Later stages (designed in v0.1, now sequenced after the organizer)

- **Search:** FTS5 BM25 over sections. The organizer already computes embeddings, so hybrid search (reciprocal rank fusion) is cheap. It becomes the default only if it beats BM25 on 50 owner queries (nDCG@10).
- **MCP server:** read-only (`search`, `outline`, `get_node`, `get_span`) over the library.
- **Summaries:**
  - extractive by default
  - opt-in local generated summaries overnight, citing sentence IDs
  - tiered verification: number/name string match, then a local NLI check; failures marked `unverified`
- **Highlighting important parts:**
  - typed kinds only (decision, action item, definition, key claim, open question)
  - rules first, then the local LLM
  - density capped at ~5–10%
  - evaluated by precision per type and recall against the user's own highlights
  - shown distinctly from the user's highlights
  - feeds summaries and search, never placement
- **Viewer:** a local web UI (FastAPI + htmx) that makes preview adjustments and corrections clickable.

## 16. Privacy and safety

- Everything runs locally by default, with free local models. The one exception is folders the owner opts into Claude rewriting (§13.1). Their sections are sent to Anthropic, and `corpus status` lists every such folder.
- Network use only for connectors the user configures (Joplin's localhost API; later Notion and OneNote).
- Joplin's database is unencrypted even with E2EE, and personal vaults contain journals, health and money. The library inherits this sensitivity, so it stays outside synced folders by default.
- `.corpusignore` and per-folder exclusions apply to ingestion, embeddings and LLM calls alike.
- No telemetry.

## 17. Roadmap

| Stage | Contents | Exit |
|---|---|---|
| **0: organizer core** | `organize()` package, `DocFeatures` fixtures, synthetic set, 20NG and DBpedia loaders, the eval harness (`corpus eval organize`), keyword folder names | all public-data gates in §9 green in CI |
| **1: real files** | store, stable IDs, annotation table; discovery; Obsidian + Documents/OneDrive ingest (md, docx, txt, text PDF); title gates; `DocFeatures` from real files; `corpus label`; `preview.html` with treemaps, Sankey and histograms | owner gates and **keep rate ≥85%** on a preview |
| **2: the organizer product** | materializer (generations, journal, `_conflicts`, undo), the standardized library, `corrections.yaml` pins, locks and renames, `--replan`, `report.html` stats, **simplified copies at the Light level** (duplicates merged, rule-based fluff removal) | source-safety test passes; a real apply plus undo on the owner's corpus round-trips cleanly |
| **3: more sources and the LLM** | Joplin, Notion export zip, Ollama folder-name polish (A/B gated), derived titles, **simplified copies at the Standard and Condensed levels** | each connector's snapshot test; name A/B result; simplify gates in §13 |
| **3b: Claude rewriting** | §13.1: `/simplify-notes` skill (in session and API batch), engine-aware cache, estimate, the same verification | the local §13 gates measured first; Claude beats the local model in 30 blind pairs (≥ 70%) with at least its facts-kept rate |
| **4: retrieval** | FTS5 + hybrid search, MCP server | found-it rate on 50 owner queries |
| **5: depth** | overnight local summaries with verification, highlighting, viewer, OneNote | per-feature gates in §15 |
| **Later** | OCR, more languages, team use | demand |

**Cut from the first version:** paid APIs other than the opt-in Claude rewriter (§13.1), the Notion API, OneNote, OCR, multilingual support, teams, Docling as default, generated summaries, the agent benchmark (it needed design partners), the desktop app, an Obsidian plugin, hardlinks and symlinks.

## 18. Risks

| Risk | Mitigation |
|---|---|
| Presets fit the owner's files and nothing else | public datasets stay as a second gate; owner labels have a held-out split |
| Looks like existing per-file organizers | the corpus-wide preview, nesting, undo and stability must be visibly better, and the keep rate proves it |
| Folder names are vague or wrong | keyword names by default; LLM names only if they win a blind A/B and share a word with the keywords; renames stick |
| A reorganize in a synced folder triggers mass upload | library outside OneDrive by default; flag plus warning to opt in |
| Reading an app's live database corrupts it | snapshot copies only, `mode=ro`, schema guard that fails closed |
| Cloud placeholders trigger mass downloads | detected and skipped; counts shown |
| The 4 GB GPU is slower than estimated | the organizer needs no LLM; benchmark before promising times; LLM tasks are resumable |
| An LLM rewrite drops or changes a fact | checks that nothing is lost or invented, fallback to the Light version, a cut log for every note, originals untouched |
| Scope creep across connectors | only two connectors are needed to prove the organizer; the rest are staged |

## 19. Open decisions for the owner

1. **Labelling time:** stage 1 needs about 1–2 hours from you: ~300 "same folder?" pairs and a 30-folder intruder test *(guess)*. Without it, the owner gates can't be measured.
2. **Library location:** default `%USERPROFILE%\corpus-library`, outside OneDrive. Your Desktop (where this repo lives) is OneDrive-synced.
3. **Joplin access:** grant a Data API token (the app must be running), or use only the snapshot fallback?
4. **Ollama:** install it and check the NVIDIA driver version (≥551.61) before stage 3.
5. **Default simplify level:** Light (no LLM) by default, with Standard or Condensed switched on per folder. Confirm.
6. **Preset names:** Conservative / Balanced / Liberal for granularity and Keep / Blend / Rebuild for departure. Rename them if other words fit better.

## 20. Remaining dissent

| Topic | Decision | Dissent |
|---|---|---|
| One control or two | two controls, with presets | PM proposed one preset control that sets both, with an Advanced mode; adopted as presets but kept as two visible choices, since the heavy user wants different departure per source |
| Headline metric | keep rate (heavy user, PM, ML) | Architect and Skeptic preferred pairwise F1 above baselines; kept as gates in §9. UX preferred corrections per 100 files, which measures nearly the same thing. |
| Folder names | keywords by default, LLM after an A/B | the heavy user and PM wanted LLM names by default |
| Joplin primary path | Data API, with snapshot as fallback | PM and the heavy user preferred the snapshot as primary (no running app, no token) |
| Charts in the first version | full preview set (treemaps, Sankey, histograms) | the Skeptic wanted only a treemap and counts in the first version |
| Stage order | organizer on fixtures before any extraction (ML, UX) | PM and the Architect put Obsidian/Documents ingest inside stage 0; resolved by making stage 0 fixture-only and stage 1 real files |
