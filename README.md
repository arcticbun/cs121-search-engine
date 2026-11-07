# CS 121 Search Engine (Assignment 3, Developer Track)

**Team:** Teddy Dong, Vathsan Sankaranarayanan

An inverted-index search engine over the ICS `developer.zip` web corpus
(about 55k pages). It uses no text-indexing libraries such as Lucene or
Elasticsearch, and no database. The index is stored as plain files on disk.

## Status

| Milestone | Goal | Status |
|-----------|------|--------|
| 1 | Build the inverted index and report its analytics | Done ([report](reports/milestone1.pdf)) |
| 2 | Boolean AND retrieval: top 5 URLs for test queries | Not started (`search()` is a stub) |
| 3 | Full search with tf-idf and important-word ranking, under 300 ms per query | Not started |

## Milestone 1 Results

| Metric | Value |
|--------|-------|
| Indexed documents | 55,393 |
| Unique tokens (stemmed) | 1,066,436 |
| Total index size on disk | 630,246.2 KB |
| Partial indexes offloaded before the merge | 4 |
| Build time | 78.5 s |

## Setup

Requires Python 3.10 or later.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
unzip /path/to/developer.zip -d data/      # produces data/DEV/<domain>/*.json
```

## Usage

Build the index (writes to `index/`):

```bash
python scripts/build_index.py
```

Options:

| Flag | Default | Meaning |
|------|---------|---------|
| `--data-dir` | `data/DEV` | Corpus directory to index |
| `--index-dir` | `index/` | Where to write the index files |
| `--docs-per-partial` | `15000` | Documents per partial index before flushing to disk |
| `--workers` | all cores | Number of parser processes |
| `--keep-partials` | off | Keep the partial index files after merging |

For a quick test on one domain:

```bash
python scripts/build_index.py --data-dir data/DEV/aiclub_ics_uci_edu --docs-per-partial 50
```

Run the tests:

```bash
pytest
```

`scripts/search_cli.py` is an interactive query prompt. It will work once
search is implemented in Milestone 2.

## How the Index Works

1. **Parse.** Each corpus JSON file is read, and its HTML is parsed with
   BeautifulSoup and lxml. Broken HTML and XML pages are handled without
   crashing. URL fragments are removed, and each page gets a sequential
   integer document ID.
2. **Tokenize.** Text is split into alphanumeric sequences, lowercased, and
   Porter-stemmed with NLTK. Stop words are kept.
3. **Weight important words.** Terms in `title`, `h1`–`h3`, `b`, and `strong`
   get a boosted term frequency, and the posting records which of those tags
   the term appeared in.
4. **Flush partial indexes.** Every 15,000 documents, the in-memory index is
   written to a sorted partial file on disk and cleared. The spec requires at
   least 3 flushes; the full corpus produces 4.
5. **Merge.** A k-way merge combines the partials into one final index. Each
   term's full postings list is available during the merge, so document
   frequency, idf, and tf-idf are computed then.

### Index files (`index/`)

| File | Contents |
|------|----------|
| `index.txt` | One line per term: `term \t df \t idf \t postings` |
| `lookup.json` | Term to byte offset in `index.txt`, so search can seek to one term without loading the whole index |
| `docs.json` | Doc ID to URL, title, length, and vector norm |
| `stats.json` | The analytics used in the milestone report |

Each posting has the form `doc_id,tf,weighted_tf,tags,tfidf,pos;pos;...`.

## Project Layout

```
src/search_engine/
  config.py      paths and tunable settings (flush size, tag weights)
  tokenizer.py   alphanumeric tokenization and Porter stemming
  parser.py      JSON/HTML parsing and important-tag extraction
  indexer.py     partial-index flushing and k-way merge (Milestone 1)
  search.py      query processing and ranking (Milestones 2 and 3)
scripts/         command-line entry points
tests/           pytest tests
reports/         milestone reports (PDF, plus the Markdown source)
data/, index/    corpus and generated index (gitignored)
```

To rebuild a report PDF from its Markdown source (needs pandoc and XeLaTeX):

```bash
cd reports
pandoc milestone1.md -o milestone1.pdf --pdf-engine=xelatex -V mainfont="Helvetica Neue" -V monofont="Menlo"
```

## Developer-Track Constraints

- The indexer must offload partial indexes to disk at least 3 times, then merge them.
- Search must read postings from disk and never load the full index into memory.
- Each query must return in 300 ms or less.

## AI Usage

We used Claude (Anthropic), through the Claude Code coding assistant, during
this project. It helped us:

- set up the project structure,
- write and debug the tokenizer, parser, and indexer,
- write the pytest tests, and
- draft and format the Milestone 1 report and this README.

We chose the design ourselves, reviewed and tested all AI-generated code
before committing it, and checked the reported index numbers against the
files on disk. We take responsibility for all of the submitted work.
