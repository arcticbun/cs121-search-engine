CS 121 SEARCH ENGINE (Assignment 3, Developer Track)
====================================================

Team: Teddy Dong, Vathsan Sankaranarayanan

An inverted-index search engine over the ICS developer.zip web corpus (about
55k pages). It uses no text-indexing libraries such as Lucene or
Elasticsearch, and no database. The index is stored in files on disk.


STATUS
------

  Milestone 1  Build the inverted index and report its analytics
               Done (reports/milestone1.pdf)
  Milestone 2  Boolean AND retrieval: top 5 URLs for test queries
               Done (reports/milestone2.pdf)
  Milestone 3  Full search with tf-idf and important-word ranking,
               under 300 ms per query
               Code and evaluation complete; live demo still required

Extra credit implemented so far:

  - Duplicate removal: exact duplicates and near-duplicates (SimHash) are
    not indexed.
  - Word positions in retrieval: exact-phrase and proximity bonuses in
    ranking.
  - Anchor text: link text is indexed for the page the link points to.
  - PageRank: computed over the corpus link graph and used in ranking.

Milestone 3 improvements: separate on-disk positions, sparse vocabulary
lookup, pivoted length normalization, general revision/directory penalties,
optional labeled partial matches, soft-404 removal, and bounded-memory
large-page parsing. TEST.txt documents the query evaluation and measurements.


MILESTONE 2 INDEX (HISTORICAL)
-------------

  Corpus files                                      55,393
  Indexed documents (after removing duplicates)     40,846
  Skipped: same URL / exact dup / near-duplicate    1,612 / 2,950 / 9,937
  Skipped: error pages ("soft 404s")               48
  Unique tokens (stemmed)                           1,065,725
  Total index size on disk                          475,314.6 KB
  Partial indexes offloaded before the merge        5 (plus 1 anchor-text partial)
  Links between corpus pages (PageRank graph)       437,910
  Build time                                        86 s

The Milestone 1 report was made before duplicate removal, so it lists 55,393
documents and 630,246.2 KB.


MILESTONE 3 VERIFICATION (NOVEMBER 19, 2026)
-------------------------------------------

Full corpus: 55,393 files, 40,846 retained documents, 1,065,726 terms.
All 24 evaluation queries passed the 300 ms limit across 120 searches,
including a fresh-process first search for each query. Worst: 104.5 ms.
Peak indexing/search RSS: 461.8/117.4 MiB; retrieval files: 468.7 MiB.
The full posting/position audit and 30 automated tests passed. See TEST.txt
for methodology, before/after observations, measurements and limitations.
Engine startup is separate from query latency; the live demo remains required.


SETUP
-----

Requires Python 3.10 or later. Use either conda or a venv.

With conda:

  conda env create -f environment.yml
  conda activate cs121

Or with a venv:

  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt

Then unzip the corpus:

  unzip /path/to/developer.zip -d data/      (produces data/DEV/<domain>/*.json)


HOW TO BUILD THE INDEX
----------------------

  python scripts/build_index.py

This writes the index to index/. The current binary format requires a rebuild
of older indexes. M1/M2 reports describe the previous format; build time and
sizes must be measured again for this version.

Options:

  --data-dir DIR          Corpus directory to index (default: data/DEV)
  --index-dir DIR         Where to write the index files (default: index/)
  --docs-per-partial N    Documents per partial index before flushing to
                          disk (default: 1000)
  --workers N             Number of parser processes (default: 1; bounded queue when parallel)
  --keep-partials         Keep the partial index files after merging
  --near-dup-bits N       Max SimHash bit difference for a near-duplicate
                          (default: 3; -1 turns near-duplicate removal off)

For a quick test on one domain:

  python scripts/build_index.py --data-dir data/DEV/aiclub_ics_uci_edu --index-dir /tmp/cs121-small-index --docs-per-partial 50


HOW TO SEARCH
-------------

After building the index, start the console search interface:

  python scripts/search_cli.py          (top 5 results per query)
  python scripts/search_cli.py -k 10    (top 10)
  python scripts/search_cli.py --partial (labeled partial-match fallback)

Then type a query at the "query>" prompt and press Enter, for example:

  query> machine learning

Each result shows the URL, the page title, and the query time. Press Ctrl-D
to quit.


HOW TO RUN THE TESTS
--------------------

  pytest

To repeat the full-index timing and search-memory evaluation:

  python scripts/evaluate.py

Each query starts in a fresh process, followed by four repeated searches.
The first search is measured without application warm-up. Engine startup is
separate from query time; the OS disk cache is not forcibly cleared. Use
--output /tmp/search-results.json to save detailed results outside the repo.
To measure a full rebuild's peak memory on macOS, run:

  /usr/bin/time -l python scripts/build_index.py

The maximum resident set size is in bytes on macOS. On Linux, use
/usr/bin/time -v instead; its maximum RSS is reported in KiB.


HOW THE INDEX WORKS
-------------------

1. Parse. Each corpus JSON file is read, and its HTML is parsed with
   BeautifulSoup and lxml. Pages above one million characters use Python's
   standard-library HTML parser events instead of retaining a DOM. Large
   plain-text pages remain complete. Broken HTML and XML pages are handled
   without crashing. URL fragments are removed, and the page's links and their
   anchor text are collected.

2. Tokenize. Text is split into ASCII alphanumeric sequences, lowercased, and
   Porter-stemmed with NLTK. Stop words are kept.

3. Skip error pages and duplicates. A "soft 404" page, served normally but
   only saying the page doesn't exist, is not indexed. It's detected by an
   error phrase in the title (e.g. "page not found") or, on pages under 100
   tokens, in the text (e.g. "does not appear to exist"). A page is not indexed
   if its URL (ignoring http/https,
   "www.", and a trailing slash), its exact text, or its 64-bit SimHash
   (within 3 bits) matches a page already indexed. Near-duplicates are found
   by splitting fingerprints into 4 bands of 16 bits, so a new page is only
   compared with pages sharing a band. Kept pages get sequential integer
   document IDs, and every skip is logged in index/skipped.tsv.

4. Weight important words. Terms in title, h1-h3, b, and strong get a
   boosted term frequency, and the posting records which of those tags the
   term appeared in.

5. Flush partial indexes. Flush at 1,000 documents, 100,000 postings, or
   500,000 token positions, whichever comes first. A single oversized page
   can exceed a threshold. One worker is the default to limit memory;
   multiple workers use a bounded queue that preserves document order.
   With the default worker, flush before files over 1 MB and release the
   previous page before reading the next. Positions use packed integer arrays;
   tokenization and fingerprinting avoid retaining a separate token list.
   Exact-text hashes are computed in chunks, and page text is released before
   fingerprinting. Word caches are bounded at 20,000 entries each.

6. Anchor text and links. After the main pass, each link is matched to the
   page it points to (a link to a skipped duplicate counts for the copy that
   was kept). Anchor words are added to the target page's postings, and the
   links form the graph that PageRank runs on.

7. Merge. A k-way merge combines the partials into one final index. Each
   term's full postings list is available during the merge, so anchor
   postings are folded in and document frequency, idf, and tf-idf are
   computed then.


HOW SEARCH WORKS
----------------

1. Load document metadata and every 128th lexicon entry. Query terms are
   located by scanning one small block of lookup.tsv, then fixed-size
   postings are read from index.bin. The vocabulary stays on disk.

2. Strict AND is the default: intersect document IDs before scoring. A
   missing term or empty intersection returns no results. --partial enables
   a labeled partial-match fallback only when no full match exists.

3. Pivoted TF-IDF uses the query norm and a weighted blend of the average
   document norm and each document's norm. This reduces tiny-page bias.
   Tag and anchor weights remain part of the term scores.

4. Apply PageRank and penalties for archived revisions, edit/history URL
   actions, and directory listings before shortlisting. Read positions only
   for the top 100 (or requested result count if greater), then add phrase
   and proximity bonuses. Penalties demote pages rather than deleting them.
   Ranking parameters are in config.py.
   PageRank's weight is 0.05, so highly linked generic pages do not overwhelm
   topical matches after the change in length normalization.


INDEX FILES (index/)
--------------------

  index.bin        Fixed-size postings, grouped by term and sorted by doc ID
  positions.bin    Little-endian uint32 token positions
  lookup.tsv       Sorted term, byte offset, document frequency, and IDF
  docs.json        URL, title, length, vector norm and PageRank per document
  format.json      Completed-build format version and posting size
  stats.json       Current build analytics and retrieval-file sizes
  skipped.tsv      Skipped pages, reasons, and retained duplicate URLs

The binary layout is documented in src/search_engine/storage.py. An
anchor-only posting has raw TF zero and no token positions.
docs.json is an array: its array index is the document ID stored in postings,
and the corresponding record identifies the document by URL. IDs are local to
one build; all index files must come from the same completed build.


PROJECT LAYOUT
--------------

  src/search_engine/
    config.py      paths and tunable settings (flush size, weights)
    tokenizer.py   alphanumeric tokenization and Porter stemming
    parser.py      JSON/HTML parsing, important-tag and link extraction
    simhash.py     SimHash fingerprints and banded near-duplicate lookup
    pagerank.py    PageRank power iteration
    indexer.py     duplicate skipping, partial indexes, anchor text, k-way merge
    search.py      boolean AND retrieval and ranking
    storage.py     binary format and sparse disk vocabulary lookup
  scripts/         build_index.py, search_cli.py, and evaluate.py
  tests/           pytest tests
  reports/         milestone reports (PDF, plus the Markdown source)
  data/, index/    corpus and generated index (not included; rebuild with
                   the commands above)

To rebuild a report PDF from its Markdown source (needs pandoc and XeLaTeX):

  cd reports
  pandoc milestone1.md -o milestone1.pdf --pdf-engine=xelatex -V mainfont="Helvetica Neue" -V monofont="Menlo"


DEVELOPER-TRACK CONSTRAINTS
---------------------------

  - The indexer must offload partial indexes to disk at least 3 times, then
    merge them.
  - Search must read postings from disk and never load the full index into
    memory.
  - Each query must return in 300 ms or less.
  - Indexing and search memory must each be smaller than the index on disk.
    The measured configuration uses the default single indexing worker.


SUBMISSION AND DEMONSTRATION
----------------------------

The submission contains source, tests, requirements, README.txt and TEST.txt.
The corpus, generated index, virtual environment and temporary files are not
included. Rebuild the index with the command above after extracting the ZIP.
The M1/M2 reports are historical; current M3 evidence is in TEST.txt.

Both team members must attend the live demo and be able to explain parsing,
document IDs, partial flushing/merging, TF-IDF and tag weights, ranking,
deduplication, PageRank, disk lookups, and the query evaluation. The live demo
is still required after the code submission.

Limitations: tokenization is ASCII (accent folding is not implemented).
Partial matching is opt-in and is not spelling correction. Broad numeric or
stopword-only queries have ambiguous relevance; ranking heuristics reduce
known biases but do not guarantee that every top result is useful.


AI USAGE
--------

We used Claude (Anthropic), through the Claude Code coding assistant, across all
milestones of this project. It helped us:

  - set up the project structure,
  - write and debug the tokenizer, parser, and indexer,
  - implement search, duplicate detection, anchor-text indexing, and
    PageRank,
  - check the duplicate detector's accuracy on samples of flagged pages,
  - write the pytest tests, and
  - draft and format the milestone reports and this README.

We chose the design ourselves, reviewed and tested all AI-generated code
before committing it, and checked the reported index numbers against the
files on disk. We take responsibility for all of the submitted work.

OpenAI Codex also assisted with the M3 storage and memory changes, ranking
adjustments, regression tests, full-corpus verification, and documentation.
