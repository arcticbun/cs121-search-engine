# CS 121 – Search Engine (Assignment 3, Developer Track)

Inverted-index search engine over the ICS `developer.zip` corpus (~55k pages).
No text-indexing libraries (Lucene/Elasticsearch); index stored in plain files, no DB.

## Milestones
| MS | Goal | Due |
|----|------|-----|
| 1 | Initial index (report: #docs, #unique tokens, index size KB) | |
| 2 | Boolean AND retrieval (report: top 5 URLs for 4 queries + screenshot) | |
| 3 | Full search, tf-idf + important words, ≤300 ms, 20 test queries, demo | |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
unzip /path/to/developer.zip -d data/      # produces data/DEV/<domain>/*.json
```

## Usage
```bash
python scripts/build_index.py     # build the index into index/
python scripts/search_cli.py      # interactive query prompt
pytest                            # run tests
```

## Layout
```
src/search_engine/
  config.py      paths + tunables (flush size, tag weights)
  tokenizer.py   alphanumeric tokenization + Porter stemming
  parser.py      JSON/HTML parsing, important-tag extraction
  indexer.py     partial-index flushing + k-way merge (MS1)
  search.py      query processing + ranking (MS2/MS3)
scripts/         CLI entry points
tests/           pytest tests
data/, index/    corpus and generated index (gitignored)
reports/         milestone report PDFs
```

## Developer-track constraints
- Indexer must offload partial indexes to disk **≥ 3 times**, then merge.
- Search must read postings from disk, never load the full index into memory.
- Query response ≤ 300 ms.
