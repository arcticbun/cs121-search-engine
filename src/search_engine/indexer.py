"""Milestone 1: build the inverted index.

Pipeline (developer-track constraints):
  1. Walk every JSON file under the data dir, assigning sequential integer doc IDs.
  2. Parse + tokenize + stem each page (in parallel worker processes) and add its
     postings to an in-memory dict.
  3. Every `docs_per_partial` docs, flush that dict to a sorted partial index file
     on disk and clear it (spec requires >= 3 flushes).
  4. K-way merge the partial indexes into one final index. During the merge each
     term's full postings list is in hand, so df/idf are known and the tf-idf
     weight of every posting is computed and stored.
  5. Write the lookup table (term -> byte offset), per-document metadata
     (URL, title, length, vector norm), and stats for the report.

On-disk formats
---------------
Partial index line:  term \t posting|posting|...
    partial posting: doc_id,tf,weighted_tf,tags,pos;pos;pos

Final index line (index.txt):  term \t df \t idf \t posting|posting|...
    final posting:   doc_id,tf,weighted_tf,tags,tfidf,pos;pos;pos

    tf           raw count of the term in the page body
    weighted_tf  tf + (tag weight for each occurrence inside an important tag)
    tags         bitmask of important tags the term appeared in (see TAG_BITS)
    tfidf        (1 + log10(weighted_tf)) * log10(N / df)
    positions    token offsets in the page text (for phrase/proximity search)

Postings are sorted by doc_id because doc IDs are assigned in order and the
partials are concatenated in the order they were written.
"""
from __future__ import annotations

import heapq
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from .config import DATA_DIR, DOCS_PER_PARTIAL, IMPORTANT_TAGS, INDEX_DIR
from .parser import parse_document
from .tokenizer import tokenize_and_stem

# One bit per important tag, e.g. title=1, h1=2, h2=4, h3=8, b=16, strong=32.
TAG_BITS = {tag: 1 << i for i, tag in enumerate(IMPORTANT_TAGS)}

# File names inside the index directory.
INDEX_FILE = "index.txt"      # final merged inverted index
LOOKUP_FILE = "lookup.json"   # term -> byte offset of its line in INDEX_FILE
DOCS_FILE = "docs.json"       # doc_id -> {url, title, length, norm}
STATS_FILE = "stats.json"     # numbers for the MS1 report
PARTIAL_SUBDIR = "partial"


# --------------------------------------------------------------------------- #
# Per-document processing (runs inside worker processes)
# --------------------------------------------------------------------------- #
def process_document(path: Path):
    """Parse one page and build its local postings.

    Returns (url, title, num_tokens, postings) where postings maps
    term -> [tf, weighted_tf, tags_bitmask, positions], or None if the
    file couldn't be parsed.
    """
    try:
        doc = parse_document(path)
    except Exception as e:  # corrupt JSON, bad encoding, etc. -- skip the page
        print(f"[skip] {path}: {e}", file=sys.stderr)
        return None

    postings: dict[str, list] = {}

    # Body text: every occurrence counts once and records its position.
    tokens = tokenize_and_stem(doc.text)
    for pos, term in enumerate(tokens):
        p = postings.get(term)
        if p is None:
            p = postings[term] = [0, 0.0, 0, []]
        p[0] += 1
        p[1] += 1.0
        p[3].append(pos)

    # Important text: boost weighted_tf by the tag weight and set the tag bit.
    # (This text is also part of the body, so these are bonuses on top.)
    for tag, text in doc.important.items():
        weight, bit = IMPORTANT_TAGS[tag], TAG_BITS[tag]
        for term in tokenize_and_stem(text):
            p = postings.get(term)
            if p is None:
                p = postings[term] = [0, 0.0, 0, []]
            p[1] += weight
            p[2] |= bit

    title = doc.important.get("title", "")
    return doc.url, title, len(tokens), postings


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def build_index(
    data_dir: Path = DATA_DIR,
    index_dir: Path = INDEX_DIR,
    docs_per_partial: int = DOCS_PER_PARTIAL,
    workers: int | None = None,
    keep_partials: bool = False,
) -> dict:
    """Build the full index from `data_dir` into `index_dir`. Returns the stats dict.

    workers=None uses all CPU cores; workers=1 runs in-process (easier to debug).
    """
    data_dir, index_dir = Path(data_dir), Path(index_dir)
    paths = sorted(data_dir.rglob("*.json"))
    if not paths:
        raise SystemExit(f"No JSON files found under {data_dir}")

    partial_dir = index_dir / PARTIAL_SUBDIR
    shutil.rmtree(partial_dir, ignore_errors=True)
    partial_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    print(f"Indexing {len(paths)} files from {data_dir}")

    index: dict[str, list] = defaultdict(list)   # in-memory partial index
    docs: list[dict] = []                         # doc_id -> metadata
    partial_paths: list[Path] = []
    docs_in_memory = 0

    if workers == 1:
        results = map(process_document, paths)
        pool = None
    else:
        pool = Pool(workers)
        # imap keeps input order, so doc IDs are deterministic across runs.
        results = pool.imap(process_document, paths, chunksize=32)

    try:
        for n, result in enumerate(results, 1):
            if result is not None:
                url, title, length, postings = result
                doc_id = len(docs)
                docs.append({"url": url, "title": title, "length": length})
                for term, (tf, wtf, tags, positions) in postings.items():
                    index[term].append((doc_id, tf, wtf, tags, positions))
                docs_in_memory += 1

                # Offload to disk once the in-memory index holds enough docs.
                if docs_in_memory >= docs_per_partial:
                    partial_paths.append(flush_partial(index, partial_dir, len(partial_paths)))
                    index.clear()
                    docs_in_memory = 0

            if n % 1000 == 0:
                print(f"  {n}/{len(paths)} files  ({time.perf_counter() - start:.0f}s)")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    if index:
        partial_paths.append(flush_partial(index, partial_dir, len(partial_paths)))
        index.clear()

    print(f"Wrote {len(partial_paths)} partial indexes; merging...")
    norms, num_terms = merge_partials(partial_paths, index_dir, len(docs))

    for doc, norm in zip(docs, norms):
        doc["norm"] = round(norm, 6)
    with open(index_dir / DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(docs, f)

    if not keep_partials:
        shutil.rmtree(partial_dir, ignore_errors=True)

    stats = _compute_stats(index_dir, len(docs), num_terms, len(partial_paths))
    stats["build_seconds"] = round(time.perf_counter() - start, 1)
    with open(index_dir / STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def flush_partial(index: dict, partial_dir: Path, partial_num: int) -> Path:
    """Write the in-memory index to a partial file with terms in sorted order."""
    path = Path(partial_dir) / f"partial_{partial_num:03d}.txt"
    with open(path, "w", encoding="utf-8") as f:
        for term in sorted(index):
            encoded = "|".join(
                f"{doc_id},{tf},{wtf:g},{tags},{';'.join(map(str, positions))}"
                for doc_id, tf, wtf, tags, positions in index[term]
            )
            f.write(f"{term}\t{encoded}\n")
    print(f"  flushed {len(index)} terms -> {path.name}")
    return path


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #
def _read_partial(path: Path, partial_num: int):
    """Stream (term, partial_num, encoded_postings) lines from one partial index."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            term, postings = line.rstrip("\n").split("\t", 1)
            yield term, partial_num, postings


def merge_partials(partial_paths: list[Path], index_dir: Path, num_docs: int):
    """K-way merge of sorted partial indexes into the final index.

    Only one line per partial is held in memory at a time (plus the current
    term's postings). Computes tf-idf per posting and each document's vector
    norm (needed for cosine similarity). Returns (norms, num_unique_terms).
    """
    streams = [_read_partial(p, i) for i, p in enumerate(partial_paths)]
    sq_sums = [0.0] * num_docs
    lookup: dict[str, int] = {}

    with open(Path(index_dir) / INDEX_FILE, "wb") as out:
        current, chunks = None, []
        # Tuples sort by term, then partial number -> postings stay in doc_id order.
        for term, _, postings in heapq.merge(*streams):
            if term != current:
                if current is not None:
                    _write_term(out, current, chunks, num_docs, sq_sums, lookup)
                current, chunks = term, []
            chunks.append(postings)
        if current is not None:
            _write_term(out, current, chunks, num_docs, sq_sums, lookup)

    with open(Path(index_dir) / LOOKUP_FILE, "w", encoding="utf-8") as f:
        json.dump(lookup, f)

    return [math.sqrt(s) for s in sq_sums], len(lookup)


def _write_term(out, term, chunks, num_docs, sq_sums, lookup) -> None:
    """Compute tf-idf for one term's postings and append its line to the index."""
    raw = "|".join(chunks).split("|")
    df = len(raw)
    idf = math.log10(num_docs / df)

    encoded = []
    for posting in raw:
        doc_id, tf, wtf, tags, positions = posting.split(",")
        weight = (1 + math.log10(float(wtf))) * idf
        sq_sums[int(doc_id)] += weight * weight
        encoded.append(f"{doc_id},{tf},{wtf},{tags},{weight:.4f},{positions}")

    lookup[term] = out.tell()
    out.write(f"{term}\t{df}\t{idf:.6f}\t{'|'.join(encoded)}\n".encode("utf-8"))


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #
def _compute_stats(index_dir: Path, num_docs: int, num_terms: int, num_partials: int) -> dict:
    index_dir = Path(index_dir)
    kb = lambda name: round((index_dir / name).stat().st_size / 1024, 1)
    sizes = {name: kb(name) for name in (INDEX_FILE, LOOKUP_FILE, DOCS_FILE)
             if (index_dir / name).exists()}
    return {
        "num_documents": num_docs,
        "num_unique_tokens": num_terms,
        "num_partial_indexes": num_partials,
        "index_size_kb": sizes.get(INDEX_FILE),
        "total_size_kb": round(sum(sizes.values()), 1),
        "file_sizes_kb": sizes,
    }


def report_stats(index_dir: Path = INDEX_DIR) -> dict:
    """Return the stats saved by the last build (#docs, #unique tokens, sizes in KB)."""
    with open(Path(index_dir) / STATS_FILE, encoding="utf-8") as f:
        return json.load(f)
