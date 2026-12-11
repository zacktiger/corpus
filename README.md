# corpus

Turn a messy pile of writing (notes, Obsidian vaults, Word docs, PDFs, drafts) into one standardized corpus you can actually browse: a tree of sections, short summaries at every level, and the original text kept exactly as it was.

> **Status: planning.** Nothing below is built yet. This README is the design the code will be built against.

## The problem

People write in many places and formats. After a few years that adds up to thousands of files: Obsidian notes full of `[[wikilinks]]`, `.docx` essays, exported PDFs, loose `.txt` drafts. Each one has its own structure, or none. The corpus gets too big to read and too inconsistent to search well.

`corpus` reads all of it and writes one consistent output:

- **The original text, intact.** Nothing is paraphrased away. Every summary points back to the exact source passage.
- **A tree.** Each document is broken into sections from its own headings or layout, and documents are grouped into folders and topics.
- **Layered summaries.** One line per section, a paragraph per document, an overview per folder or topic. Read the top, drill down when something matters.
- **One format.** Markdown + YAML frontmatter for people, JSON for tools, whatever the input was.

## Inputs (planned)

| Source | Notes |
|---|---|
| Markdown / Obsidian vaults | frontmatter, tags, `[[wikilinks]]`, embeds, backlinks |
| Word (`.docx`) | headings, lists, tables, comments |
| PDF | text PDFs first; scanned PDFs via OCR later |
| Plain text, HTML | treated as single-section docs unless structure is found |

## Output layout

```
corpus-out/
  index.md                 # the whole tree, one line per node
  manifest.json            # every document: id, source path, type, content hash, dates
  docs/<doc-id>/
    original.<ext>         # untouched copy of the source
    text.md                # full extracted text, normalized Markdown
    summary.md             # document summary + section summaries
    doc.json               # metadata, section tree, links, per-node summaries with source spans
  topics/<topic>.md        # overviews that span documents
```

## Pipeline

```
discover → extract → normalize → structure → summarize → link → emit
```

1. **Discover** walk input folders, hash every file, skip what hasn't changed since the last run.
2. **Extract** pull text and structure out of each format.
3. **Normalize** convert to one Markdown dialect, clean whitespace and encoding, keep a map back to the source.
4. **Structure** build the section tree from headings (or font size and layout for PDFs).
5. **Summarize** bottom-up: sections, then documents, then folders and topics. Each summary stores the spans it came from.
6. **Link** resolve wikilinks, build backlinks, flag exact and near duplicates.
7. **Emit** write the output layout above.

## Principles

- **Originals are read-only.** `corpus` never edits the source files.
- **Traceable.** Any summary line can be followed back to the text it came from.
- **Incremental.** Re-running only reprocesses changed files.
- **Local-first.** Extraction and structuring work offline. The summarizer is pluggable: a hosted LLM, a local model, or none (tree + text only).

## Roadmap

- [ ] Markdown / Obsidian ingest and the canonical document schema
- [ ] Section tree + `index.md` emitter
- [ ] `.docx` and text-PDF extraction
- [ ] Pluggable summarizer with source spans
- [ ] Wikilinks, backlinks, duplicate detection
- [ ] Incremental runs from content hashes
- [ ] Topic clustering across documents
- [ ] OCR for scanned PDFs
- [ ] A small viewer for browsing the tree

## License

[MIT](LICENSE)
