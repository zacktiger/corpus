# corpus

Collect your writing from the apps and folders where it lives (Obsidian, Word documents, Joplin, Notion exports) and store it as one standardized library of folders, organized the way you choose: a few broad folders or many fine-grained ones. Your original files are never touched.

> **Status: stage 0.** The organizer core and its evaluation harness are built (`src/corpus/organize`, `src/corpus/eval`). Nothing else is built yet. See [docs/product-design.md](docs/product-design.md) for the full design.

## The problem

People write in many places and formats. After a few years that adds up to thousands of files: Obsidian notes full of `[[wikilinks]]`, `.docx` essays, scanned PDFs called `scan_0034.pdf`, notes in Joplin and Notion. Each place has its own structure, or none. The pile gets too big to browse and too inconsistent to search.

`corpus` reads all of it and builds one consistent library:

- **Organized your way.** Two settings: *granularity* (Conservative, Balanced, Liberal) and *departure* (Keep your folders, Blend, or Rebuild from content). Liberal folders always nest inside Balanced ones, and Balanced inside Conservative.
- **Previewed before anything is written.** The three options are shown side by side, with treemaps, a before/after flow chart and folder statistics. Applying a plan can be undone.
- **One standard format.** Every document becomes a Markdown file with consistent frontmatter and naming, linked back to its original.
- **Titles that mean something.** Placement uses the title when it is informative and the body when it isn't (`Untitled`, `Document1`, `scan_0034`), and replaces junk titles with ones derived from the text.
- **Stable.** New files join existing folders. Your pins, locks and renames survive every run, and reorganizing only happens when you ask.
- **Simplified copies, if you want them.** `corpus simplify` writes a separate folder where duplicates are merged and each note is restructured into clear headings and bullets, with the fluff cut. *Light* uses rules only. *Standard* and *Condensed* use a local LLM and are checked so that no number, date, name or task is lost or invented. Every note comes with a log of what was cut.
- **Local and free.** Organizing needs no LLM. An optional local model (via Ollama) polishes folder names and titles and does the Standard and Condensed rewrites.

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
