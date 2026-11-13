CS 121 SEARCH ENGINE (Assignment 3, Developer Track)
====================================================

Team: Teddy Dong, Vathsan Sankaranarayanan

An inverted-index search engine over the ICS developer.zip web corpus (about
55k pages). It uses no text-indexing libraries such as Lucene or
Elasticsearch, and no database. The index is stored as plain files on disk.


STATUS
------

  Milestone 1  Build the inverted index and report its analytics
               Done (reports/milestone1.pdf)
  Milestone 2  Boolean AND retrieval: top 5 URLs for test queries
               Done (reports/milestone2.pdf)
  Milestone 3  Full search with tf-idf and important-word ranking,
               under 300 ms per query
               In progress

Extra credit implemented so far:

  - Duplicate removal: exact duplicates and near-duplicates (SimHash) are
    not indexed.
  - Error-page removal (Milestone 3 fix): "soft 404" pages that only say a
    page doesn't exist are not indexed.
  - Word positions in retrieval: exact-phrase and proximity bonuses in
    ranking.
  - Anchor text: link text is indexed for the page the link points to.
  - PageRank: computed over the corpus link graph and used in ranking.


CURRENT INDEX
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

This writes the index to the index/ folder (about 90 seconds on the full
corpus).

Options:

  --data-dir DIR          Corpus directory to index (default: data/DEV)
  --index-dir DIR         Where to write the index files (default: index/)
  --docs-per-partial N    Documents per partial index before flushing to
                          disk (default: 10000)
  --workers N             Number of parser processes (default: all cores)
  --keep-partials         Keep the partial index files after merging
  --near-dup-bits N       Max SimHash bit difference for a near-duplicate
                          (default: 3; -1 turns near-duplicate removal off)

For a quick test on one domain:

  python scripts/build_index.py --data-dir data/DEV/aiclub_ics_uci_edu --docs-per-partial 50


HOW TO SEARCH
-------------

After building the index, start the console search interface:

  python scripts/search_cli.py          (top 5 results per query)
  python scripts/search_cli.py -k 10    (top 10)

Then type a query at the "query>" prompt and press Enter, for example:

  query> machine learning

Each result shows the URL, the page title, and the query time. Press Ctrl-D
to quit.


HOW TO RUN THE TESTS
--------------------

  pytest


HOW THE INDEX WORKS
-------------------

1. Parse. Each corpus JSON file is read, and its HTML is parsed with
   BeautifulSoup and lxml. Broken HTML and XML pages are handled without
   crashing. URL fragments are removed, and the page's links and their
   anchor text are collected.

2. Tokenize. Text is split into alphanumeric sequences, lowercased, and
   Porter-stemmed with NLTK. Stop words are kept.

3. Skip error pages and duplicates. A "soft 404" page, served normally but
   only saying the page doesn't exist, is not indexed. It's detected by an
   error phrase in the title (e.g. "page not found") or, on pages under 100
   tokens, in the text (e.g. "does not appear to exist"). A page is not indexed if its URL (ignoring http/https,
   "www.", and a trailing slash), its exact text, or its 64-bit SimHash
   (within 3 bits) matches a page already indexed. Near-duplicates are found
   by splitting fingerprints into 4 bands of 16 bits, so a new page is only
   compared with pages sharing a band. Kept pages get sequential integer
   document IDs, and every skip is logged in index/skipped.tsv.

4. Weight important words. Terms in title, h1-h3, b, and strong get a
   boosted term frequency, and the posting records which of those tags the
   term appeared in.

5. Flush partial indexes. Every 10,000 documents, the in-memory index is
   written to a sorted partial file on disk and cleared. The spec requires
   at least 3 flushes; the full corpus produces 5.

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

1. Load only lookup.json and docs.json. For each query term, seek() to its
   line in index.txt and read just that line.

2. Boolean AND: start from the rarest term's pages and keep only pages that
   contain every term. Only those pages are scored. If no page has them all,
   or a term isn't in the index, there are no results.

3. Cosine tf-idf: score each match by cosine similarity between the query
   and page tf-idf vectors. Page weights already include the important-tag
   and anchor-text boosts.

4. Re-rank the top 100 with bonuses for the query appearing as an exact
   phrase, for the query words appearing close together (both from word
   positions), and for PageRank. Weights are in config.py.


INDEX FILES (index/)
--------------------

  index.txt        One line per term: term <tab> df <tab> idf <tab> postings
  lookup.json      Term to byte offset in index.txt, so search can seek to
                   one term without loading the whole index
  docs.json        Doc ID to URL, title, length, vector norm, and scaled
                   PageRank
  stats.json       Index analytics for the reports
  skipped.tsv      Every skipped page, why it was skipped (error page or
                   which kind of duplicate), and the page kept instead

Each posting has the form:

  doc_id,tf,weighted_tf,tags,tfidf,pos;pos;...

"tags" is a bitmask of the important tags the term appeared in, plus a bit
for anchor text. A term found only in anchor text has tf 0 and no positions.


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
  scripts/         command-line entry points (build_index.py, search_cli.py)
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
