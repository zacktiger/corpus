# corpus

Collect your writing from the apps and folders where it lives (Obsidian, Word documents, Joplin, Notion exports) and store it as one standardized library of folders, organized the way you choose: a few broad folders or many fine-grained ones. Your original files are never touched.

> **Status: stage 0.** The organizer core and its evaluation harness are built (`src/corpus/organize`, `src/corpus/eval`). Nothing else is built yet. See [docs/product-design.md](docs/product-design.md) for the full design.

## The problem

People write in many places and formats. After a few years that adds up to thousands of files: Obsidian notes full of `[[wikilinks]]`, `.docx` essays, scanned PDFs called `scan_0034.pdf`, notes in Joplin and Notion. Each place has its own structure, or none. The pile gets too big to browse and too inconsistent to search.

`corpus` reads all of it and builds one consistent library:

- **Organized your way.** Two settings: *granularity* (Conservative, Balanced, Liberal) and *departure* (Keep your folders, Blend, or Rebuild from content). Both change only where notes go, never what they say. Liberal folders always nest inside Balanced ones, and Balanced inside Conservative. [See them on an example.](#the-settings-on-an-example)
- **Previewed before anything is written.** The three options are shown side by side, with treemaps, a before/after flow chart and folder statistics. Applying a plan can be undone.
- **One standard format.** Every document becomes a Markdown file with consistent frontmatter and naming, linked back to its original.
- **Titles that mean something.** Placement uses the title when it is informative and the body when it isn't (`Untitled`, `Document1`, `scan_0034`), and replaces junk titles with ones derived from the text.
- **Stable.** New files join existing folders. Your pins, locks and renames survive every run, and reorganizing only happens when you ask.
- **Simplified copies, if you want them.** `corpus simplify` writes a separate folder where duplicates are merged and each note is restructured into clear headings and bullets, with the fluff cut. *Light* uses rules only. *Standard* and *Condensed* use a local LLM and are checked so that no number, date, name or task is lost or invented. Every note comes with a log of what was cut.
- **Local and free.** Organizing needs no LLM. An optional local model (via Ollama) polishes folder names and titles and does the Standard and Condensed rewrites.

## The settings on an example

Say your vault looks like this today: 350 notes in two folders, with 5 recipes saved in the wrong one.

```
Work/       165 notes: vendor pricing and renewals (70), hiring and 1:1s (90), and 5 recipes saved there by mistake
Personal/   185 notes: journal entries (85), travel plans (40), recipes (30), workout logs (30)
```

The 5 misfiled recipes join the 30 in `Personal/`, which is why `Cooking/` below has 35.

**Granularity decides how many folders you get.** Here it is with departure set to Rebuild, so content alone decides:

```
Conservative (few, broad)     Balanced (default)             Liberal (many, fine)
Vendors/            70        Vendors/                       Vendors/
Team/               90          Pricing/          40           Pricing/
Travel/             40          Renewals/         30             Quotes/         22
Cooking/            35        Team/                              Negotiation/    18
Health/             30          Hiring/           50           Renewals/         30
Journal/2026/       85          One-on-ones/      40         Team/
                              Travel/             40           Hiring/
                              Cooking/            35             Interviews/     28
                              Health/             30             Job Posts/      22
                              Journal/2026/       85           One-on-ones/      40
                                                             ...
```

Each column is a zoom level of the same tree. Liberal's `Quotes/` sits inside Balanced's `Pricing/`, which sits inside Conservative's `Vendors/`. Switching presets zooms in or out and never reshuffles notes between unrelated folders.

**Departure decides how much your current folders count.** Here it is at Balanced:

| Departure | What happens to `Work/` and `Personal/` | The 5 recipes saved in `Work/` |
|---|---|---|
| **Keep** | stay as the two top folders; sorting happens only inside them (`Work/Vendors/Pricing/`…) | stay under `Work/` |
| **Blend** (default) | folders that hang together are kept; notes that clearly belong elsewhere move | move to `Cooking/` |
| **Rebuild** | ignored; the tree above comes from content alone | move to `Cooking/` |

Neither setting edits, merges or deletes a note, and your originals are never touched. Rewriting is a separate, opt-in feature, `corpus simplify`, described below.

## Where things stand

*Updated 2026-12-19, after the tree builder started weighting micro-clusters by their number of notes (experiments E17, E18).* Short version: the organizer engine works and is measured; nothing a user touches exists yet.

| Part | State |
|---|---|
| Design ([docs/product-design.md](docs/product-design.md)) | written; §13.1 adds an opt-in Claude rewriter (designed only) |
| Organizer core (`src/corpus/organize`) | built and run from the command line on prepared data; doesn't read your files or move anything |
| Evaluation harness (`src/corpus/eval`) | built: synthetic data, 20 Newsgroups, DBpedia, every stage-0 gate from design §9 |
| Tests and CI | 56 tests pass locally; CI not checked since this change |
| 20 Newsgroups (18,846 posts) | 11 of 12 gates pass. Fails: robustness (0.470 vs k-means 0.610) |
| DBpedia (5,000 abstracts) | 13 of 13 gates pass. The top level only ties k-means (0.3505 vs 0.3502), and across 10 seeds clears it at 6 |
| Reading your real files, the library, previews, simplify | not started (stages 1–3) |

The structure gates all pass: nesting, names, determinism, speed, `_Unsorted`, and no churn when notes are added. Grouping quality is now a little above plain k-means at the Conservative and Balanced levels over 10 seeds, and level with it at the top. Robustness on 20 Newsgroups is the one gate still failing. Experiments and their results: [docs/experiments.md](docs/experiments.md). How it works, step by step: [docs/how-it-works.md](docs/how-it-works.md).

Stage 0 is done when every public-data gate passes. Nothing in stage 1 starts before that.

## How the organizer works

The organizer is a pure function: documents in, a folder plan out. It does no file I/O and needs no LLM.

```
notes ──► DocFeatures ──► vectors ──► one merge tree ──► three cuts ──► named folders ──► Plan
         title, sections,  bge-small,   k-means micro-     Conservative   c-TF-IDF
         folder, links,    384 dims,    clusters, then     Balanced       keywords
         dates             title/body   Ward linkage       Liberal
                           blend
```

1. **Features.** Each note becomes a `DocFeatures` record: title, sections, source folder, links and date. In stage 0 these come from test datasets. From stage 1 they come from your files.
2. **Vectors.** Each section is embedded with `bge-small-en-v1.5`, which gives 384 numbers per text, on the CPU. The title and body are embedded together as one text. A junk title such as `Untitled` or `scan_0034` is left out, so only the body counts. (Until 2026-12-16 the title and body were embedded separately and blended; that scored worse in every test.)
3. **One tree.** Notes are merged bottom-up into one tree. Above 4,000 notes they are first grouped into small k-means micro-clusters of about 4 notes, to keep memory down. Distances shrink a little for notes that share a source folder or link to each other, so your existing structure pulls on the result as much as the *departure* setting allows.
4. **Three cuts.** Conservative, Balanced and Liberal are cuts of that same tree at different depths, so finer folders always sit inside coarser ones.
5. **Names.** Each folder is named after the words that are most distinctive to it compared with its siblings (c-TF-IDF).
6. **Stability.** Later runs place new notes into existing folders and leave everything else where it is. Notes that fit nowhere go to `_Unsorted`.

## Stack

Python 3.10+ · NumPy, SciPy, scikit-learn (clustering and metrics) · `fastembed` (bge-small as ONNX on CPU, with no PyTorch or GPU) · pytest and GitHub Actions. Planned: SQLite for the state store, Ollama for the optional local LLM, Apache ECharts for charts.

```
pip install -e ".[dev,embed]"
corpus eval organize --dataset synthetic          # fast, no model download
corpus eval organize --dataset 20ng               # downloads bge-small and 20 Newsgroups
corpus organize items.jsonl --preset liberal -o plan.json
```

## Sources (planned)

`corpus init --discover` finds sources from known config paths, shows them, and ingests only the ones you confirm.

| Source | Access |
|---|---|
| Documents / OneDrive (incl. Word) | file scan; cloud-only placeholder files are skipped, not downloaded |
| Obsidian | vaults listed in Obsidian's config; frontmatter, wikilinks, `==highlights==` |
| Joplin | its local Data API, or a read-only snapshot of its database |
| Notion | the official Markdown export zip |
| OneNote | later, via Microsoft Graph |

Formats: Markdown, `.docx`, text PDFs, `.txt`, HTML. Scanned PDFs (OCR) come later.

## Output

```
corpus-library/                     # outside OneDrive by default
  index.md
  Vendor Contracts/
    Q3 Vendor Pricing Review.md     # frontmatter: id, source path, original title, why it was placed here
  Journal/2026/
    2026-03-05 Daily Note.md
  _Unsorted/
```

Optionally, a `corpus-simplified/` folder with the same structure: one cleaned-up note per document or duplicate family, plus a `.cuts.md` log beside each.

Plus `preview.html` (compare the presets) and `report.html` (treemap or sunburst of the library, sources by app, words written per month, a daily-note calendar, health checks).

## Principles

- **Sources are read-only.** A CI test hashes the input tree before and after every run. App databases are read from copies. The library holds standardized copies, never hardlinks.
- **Nothing written without a preview**, and every apply can be undone.
- **No surprises.** Offline by default, no auto-ingest of new sources, nothing silently dropped.
- **Works without an LLM.** Models only polish names and titles.

## Roadmap

- **Stage 0** the organizer as a standalone, pure component, tested on public datasets with known hierarchies (20 Newsgroups, DBpedia Classes) before anything else is built
- **Stage 1** real files: discovery, Obsidian and Documents ingest, owner-labelled evaluation, `preview.html`
- **Stage 2** apply, undo and the standardized library; `report.html` charts; pins, locks and renames; simplified copies at the Light level (duplicates merged, boilerplate removed)
- **Stage 3** Joplin and Notion; local-LLM folder names and titles; LLM-simplified copies at the Standard and Condensed levels
- **Stage 4** search and an MCP server for AI assistants
- **Stage 5** local summaries, highlighting the important parts of notes, a local viewer, OneNote

## License

[MIT](LICENSE)
