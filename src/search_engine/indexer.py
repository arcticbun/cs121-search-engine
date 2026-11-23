"""Build the inverted index (Milestone 1, plus duplicates, anchor text and PageRank).

Pipeline (developer-track constraints):
  1. Walk every JSON file under the data dir. Parse + tokenize + stem each page,
     fingerprint it and extract links. Use one process by default; optional
     parallel workers use a bounded queue.
  2. Skip error pages ("soft 404s": pages that only say the page doesn't
     exist) and duplicates: a page whose URL, exact text, or SimHash (within
     NEAR_DUPLICATE_BITS bits) matches a page already indexed is not indexed.
     Kept pages get sequential integer doc IDs. Every skipped page is logged
     in skipped.tsv.
  3. Add each kept page's postings to an in-memory dict, and write its links
     to a temporary links file. Flush the dict at document, posting or position
     limits, and before large files in serial mode (spec: >= 3 flushes).
  4. Read the links file back. Resolve each link's target URL to a doc ID
     (a link to a removed duplicate counts for the copy we kept), then:
       - build anchor-text postings for the target pages, flushed to their own
         partial index files, and
       - build the link graph and run PageRank on it.
  5. K-way merge all partial indexes into one final index. During the merge
     each term's full postings list is in hand, so anchor postings are folded
     into the page postings, and df/idf and every posting's tf-idf weight are
     computed.
  6. Write the lookup table (term -> byte offset), per-document metadata
     (URL, title, length, vector norm, PageRank), and stats.

On-disk formats
---------------
Partial index line:  term \t posting|posting|...
    page posting:    doc_id,tf,weighted_tf,tags,pos;pos;pos
    anchor posting:  doc_id,0,anchor_weight,ANCHOR_BIT,            (no positions)

Final files: index.bin holds fixed-size postings and positions.bin holds token
positions. lookup.tsv maps each term to its offset, df and idf. See storage.py
for the binary layout. Raw TF, weighted TF, tag bits and TF-IDF are retained;
anchor-only postings have no positions. Postings are sorted by document ID.

"""
from __future__ import annotations

import hashlib
import gc
import heapq
import json
import math
import re
import shutil
import sys
import time
from collections import defaultdict, deque
from array import array
from multiprocessing import Pool
from pathlib import Path

from .config import (
    ANCHOR_POSTINGS_PER_PARTIAL,
    ANCHOR_WEIGHT,
    DATA_DIR,
    DOCS_PER_PARTIAL,
    MAX_PARTIAL_POSTINGS,
    MAX_PARTIAL_POSITIONS,
    ERROR_PAGE_MAX_TOKENS,
    ERROR_TEXT_PATTERN,
    ERROR_TITLE_PATTERN,
    IMPORTANT_TAGS,
    INDEX_DIR,
    NEAR_DUPLICATE_BITS,
)
from .pagerank import pagerank, scale_ranks
from .parser import parse_document, url_key
from .simhash import NearDuplicateIndex, compute_simhash_counts
from .tokenizer import tokenize_and_stem, iter_stems
from .storage import (INDEX_FILE, LOOKUP_FILE, DOCS_FILE, POSITIONS_FILE,
                      FORMAT_FILE, FORMAT_VERSION, POSTING, POSITION)

# One bit per important tag, e.g. title=1, h1=2, h2=4, h3=8, b=16, strong=32.
TAG_BITS = {tag: 1 << i for i, tag in enumerate(IMPORTANT_TAGS)}
ANCHOR_BIT = 1 << len(IMPORTANT_TAGS)      # term appeared in anchor text (64)

# File names inside the index directory.
STATS_FILE = "stats.json"     # numbers for the reports
SKIPPED_FILE = "skipped.tsv"  # skipped page -> reason -> page kept instead (duplicates)
PARTIAL_SUBDIR = "partial"
LINKS_FILE = "links.tsv"      # temporary, inside PARTIAL_SUBDIR

_ERROR_TITLE = re.compile(ERROR_TITLE_PATTERN, re.IGNORECASE)
_ERROR_TEXT = re.compile(ERROR_TEXT_PATTERN, re.IGNORECASE)


def is_error_page(title: str, text: str, num_tokens: int) -> bool:
    """True for "soft 404" pages: served normally, but only saying the page is missing.

    Example: the ML repository returns a normal page titled
    "UCI Machine Learning Repository: Data Set" that says "I'm sorry, the
    dataset ... does not appear to exist" for any unknown dataset URL. A
    long page that merely mentions "not found" in its text is kept.
    """
    if _ERROR_TITLE.search(title):
        return True
    return num_tokens < ERROR_PAGE_MAX_TOKENS and bool(_ERROR_TEXT.search(text))


def _text_hash(text: str) -> str:
    """Hash text without allocating a second whole-page UTF-8 buffer."""
    digest = hashlib.md5()
    for start in range(0, len(text), 65536):
        digest.update(text[start:start + 65536].encode("utf-8", errors="replace"))
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Per-document processing (serial by default, or inside worker processes)
# --------------------------------------------------------------------------- #
def process_document(path: Path):
    """Parse one page and build everything the main process needs from it.

    Returns (url, title, num_tokens, postings, text_hash, simhash, links,
    is_error), or None if the file couldn't be parsed.
        postings   term -> [tf, weighted_tf, tags_bitmask, positions]
        text_hash  MD5 of the page text, for exact-duplicate detection
        simhash    64-bit SimHash of the page's tokens, for near-duplicates
        links      unique (target url_key, stemmed anchor terms) pairs
        is_error   True if the page is an error page (see is_error_page)
    """
    try:
        doc = parse_document(path)
    except Exception as e:  # corrupt JSON, bad encoding, etc. -- skip the page
        print(f"[skip] {path}: {e}", file=sys.stderr)
        return None

    postings: dict[str, list] = {}

    # Body text: every occurrence counts once and records its position.
    num_tokens = 0
    for pos, term in enumerate(iter_stems(doc.text)):
        num_tokens += 1
        p = postings.get(term)
        if p is None:
            p = postings[term] = [0, 0.0, 0, array("I")]
        p[0] += 1
        p[1] += 1.0
        p[3].append(pos)

    # Important text: boost weighted_tf by the tag weight and set the tag bit.
    # (This text is also part of the body, so these are bonuses on top.)
    for tag, text in doc.important.items():
        weight, bit = IMPORTANT_TAGS[tag], TAG_BITS[tag]
        for term in iter_stems(text):
            p = postings.get(term)
            if p is None:
                p = postings[term] = [0, 0.0, 0, array("I")]
            p[1] += weight
            p[2] |= bit

    # Links: keep each (target, anchor text) once; drop links back to this page
    # and anything that would break the tab-separated links file.
    own_key = url_key(doc.url)
    links = set()
    for target, anchor in doc.links:
        key = url_key(target)
        if key and key != own_key and "\t" not in key and "\n" not in key:
            links.add((key, " ".join(tokenize_and_stem(anchor))))

    text_hash = _text_hash(doc.text)
    title = doc.important.get("title", "")
    url = doc.url
    error = is_error_page(title, doc.text, num_tokens)
    # Token counts and postings now contain everything fingerprinting needs.
    # Do not retain a giant page's text while filling the per-word hash cache.
    del doc
    return (url, title, num_tokens, postings, text_hash,
            compute_simhash_counts((term, p[0]) for term, p in postings.items() if p[0]),
            sorted(links), error)


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def _bounded_documents(pool, paths, workers):
    """Keep at most two documents per worker in flight, in input order."""
    paths = iter(paths)
    pending = deque()
    for _ in range(workers * 2):
        path = next(paths, None)
        if path is None:
            break
        pending.append(pool.apply_async(process_document, (path,)))
    while pending:
        yield pending.popleft().get()
        path = next(paths, None)
        if path is not None:
            pending.append(pool.apply_async(process_document, (path,)))


def build_index(
    data_dir: Path = DATA_DIR,
    index_dir: Path = INDEX_DIR,
    docs_per_partial: int = DOCS_PER_PARTIAL,
    workers: int | None = None,
    keep_partials: bool = False,
    near_duplicate_bits: int = NEAR_DUPLICATE_BITS,
) -> dict:
    """Build the full index from `data_dir` into `index_dir`. Returns the stats dict.

    workers=None defaults to one process to limit aggregate memory.
    Explicit workers>1 uses a bounded queue and deterministic document order.
    near_duplicate_bits=-1 turns off near-duplicate removal.
    """
    data_dir, index_dir = Path(data_dir), Path(index_dir)
    workers = 1 if workers is None else workers
    if workers < 1 or docs_per_partial < 1:
        raise ValueError("workers and docs_per_partial must be positive")
    paths = sorted(data_dir.rglob("*.json"))
    if not paths:
        raise SystemExit(f"No JSON files found under {data_dir}")

    partial_dir = index_dir / PARTIAL_SUBDIR
    shutil.rmtree(partial_dir, ignore_errors=True)
    partial_dir.mkdir(parents=True, exist_ok=True)

    # A failed rebuild must not look like a complete, compatible index.
    (index_dir / FORMAT_FILE).unlink(missing_ok=True)
    start = time.perf_counter()
    print(f"Indexing {len(paths)} files from {data_dir}")

    index: dict[str, list] = defaultdict(list)   # in-memory partial index
    docs: list[dict] = []                         # doc_id -> metadata
    partial_paths: list[Path] = []
    docs_in_memory = 0
    partial_postings = partial_positions = 0

    # Duplicate detection state. key_to_doc also maps the URLs of skipped
    # duplicates to the doc kept in their place, so links to them still count.
    key_to_doc: dict[str, int] = {}
    hash_to_doc: dict[str, int] = {}
    near_index = NearDuplicateIndex(near_duplicate_bits) if near_duplicate_bits >= 0 else None
    duplicate_counts = {"url": 0, "exact": 0, "near": 0}
    error_pages = 0

    if workers == 1:
        results = iter(paths)
        pool = None
    else:
        pool = Pool(workers)
        results = _bounded_documents(pool, paths, workers)

    links_path = partial_dir / LINKS_FILE
    try:
        with open(links_path, "w", encoding="utf-8") as links_out, \
             open(index_dir / SKIPPED_FILE, "w", encoding="utf-8") as skip_out:
            skip_out.write("skipped_url\treason\tkept_url\n")
            for n, result in enumerate(results, 1):
                if pool is None:
                    # Release the previous page before parsing the next. Large
                    # JSON/HTML documents must not overlap a buffered partial.
                    postings = links = positions = None
                    if result.stat().st_size > 1_000_000:
                        if index:
                            partial_paths.append(flush_partial(index, partial_dir, len(partial_paths)))
                            index.clear()
                            docs_in_memory = 0
                            partial_postings = partial_positions = 0
                        gc.collect()
                    result = process_document(result)
                if n % 1000 == 0:
                    print(f"  {n}/{len(paths)} files  ({time.perf_counter() - start:.0f}s)")
                if result is None:
                    continue
                url, title, length, postings, text_hash, fingerprint, links, is_error = result
                key = url_key(url)

                # Error pages are dropped entirely; links to them are ignored.
                if is_error:
                    error_pages += 1
                    skip_out.write(f"{url}\terror_page\t-\n")
                    continue

                # Is this page a duplicate of one we already indexed?
                kept, kind = key_to_doc.get(key), "url"
                if kept is None:
                    kept, kind = hash_to_doc.get(text_hash), "exact"
                if kept is None and near_index is not None and length > 0:
                    kept, kind = near_index.find(fingerprint), "near"
                if kept is not None:
                    duplicate_counts[kind] += 1
                    key_to_doc.setdefault(key, kept)
                    skip_out.write(f"{url}\t{kind}_duplicate\t{docs[kept]['url']}\n")
                    continue

                doc_id = len(docs)
                docs.append({"url": url, "title": title, "length": length})
                key_to_doc[key] = doc_id
                hash_to_doc[text_hash] = doc_id
                if near_index is not None and length > 0:
                    near_index.add(fingerprint, doc_id)

                for term, (tf, wtf, tags, positions) in postings.items():
                    index[term].append((doc_id, tf, wtf, tags, positions))
                for target_key, anchor_terms in links:
                    links_out.write(f"{doc_id}\t{target_key}\t{anchor_terms}\n")
                docs_in_memory += 1
                partial_postings += len(postings)
                partial_positions += length

                # Offload to disk once the in-memory index holds enough docs.
                if (docs_in_memory >= docs_per_partial
                        or partial_postings >= MAX_PARTIAL_POSTINGS
                        or partial_positions >= MAX_PARTIAL_POSITIONS):
                    partial_paths.append(flush_partial(index, partial_dir, len(partial_paths)))
                    index.clear()
                    docs_in_memory = 0
                    partial_postings = partial_positions = 0
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()

    if index:
        partial_paths.append(flush_partial(index, partial_dir, len(partial_paths)))
        index.clear()
    num_page_partials = len(partial_paths)
    print(f"Indexed {len(docs)} docs; skipped {error_pages} error pages and "
          f"duplicates: {duplicate_counts}")

    # Fingerprints are no longer needed; release them before graph construction.
    del hash_to_doc, near_index, results
    print("Resolving links (anchor text + link graph)...")
    out_links, anchor_paths, num_edges = process_links(links_path, key_to_doc, len(docs), partial_dir)

    del key_to_doc

    print(f"Running PageRank on {len(docs)} pages / {num_edges} links...")
    ranks, pr_iterations = pagerank(out_links)
    del out_links
    scaled = scale_ranks(ranks)

    print(f"Merging {num_page_partials} page + {len(anchor_paths)} anchor partial indexes...")
    norms, num_terms = merge_partials(partial_paths + anchor_paths, index_dir, len(docs),
                                      first_anchor_partial=num_page_partials)

    for doc, norm, pr in zip(docs, norms, scaled):
        doc["norm"] = round(norm, 6)
        doc["pr"] = round(pr, 6)
    with open(index_dir / DOCS_FILE, "w", encoding="utf-8") as f:
        json.dump(docs, f)

    if not keep_partials:
        shutil.rmtree(partial_dir, ignore_errors=True)

    # Retire only known generated files from the previous format after success.
    for legacy_name in ("index.txt", "lookup.json"):
        (index_dir / legacy_name).unlink(missing_ok=True)

    with open(index_dir / FORMAT_FILE, "w", encoding="utf-8") as f:
        json.dump({"version": FORMAT_VERSION, "posting_size": POSTING.size}, f)

    stats = _compute_stats(index_dir, len(docs), num_terms, num_page_partials)
    stats.update({
        "num_files": len(paths),
        "duplicates_skipped": duplicate_counts,
        "error_pages_skipped": error_pages,
        "num_anchor_partial_indexes": len(anchor_paths),
        "num_links_in_corpus": num_edges,
        "pagerank_iterations": pr_iterations,
        "build_seconds": round(time.perf_counter() - start, 1),
    })
    with open(index_dir / STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def flush_partial(index: dict, partial_dir: Path, partial_num: int) -> Path:
    """Write the in-memory index to a partial file with terms in sorted order."""
    path = Path(partial_dir) / f"partial_{partial_num:03d}.txt"
    with open(path, "w", encoding="utf-8") as f:
        for term in sorted(index):
            f.write(term + "\t")
            for n, (doc_id, tf, wtf, tags, positions) in enumerate(index[term]):
                if n:
                    f.write("|")
                f.write(f"{doc_id},{tf},{wtf:g},{tags},")
                for start in range(0, len(positions), 4096):
                    if start:
                        f.write(";")
                    f.write(";".join(map(str, positions[start:start + 4096])))
            f.write("\n")
    print(f"  flushed {len(index)} terms -> {path.name}")
    return path


# --------------------------------------------------------------------------- #
# Links: anchor text and the link graph
# --------------------------------------------------------------------------- #
def process_links(links_path: Path, key_to_doc: dict[str, int], num_docs: int, partial_dir: Path):
    """Turn the links file into anchor-text partial indexes and a link graph.

    Links to pages outside the corpus, and links from a page to itself, are
    ignored. Returns (out_links, anchor_partial_paths, number_of_edges), where
    out_links[d] is the sorted list of distinct doc IDs that doc d links to.
    """
    out_sets: list[set[int]] = [set() for _ in range(num_docs)]
    anchor: dict[str, dict[int, int]] = defaultdict(dict)   # term -> doc -> count
    pairs_in_memory = 0
    anchor_paths: list[Path] = []

    with open(links_path, encoding="utf-8") as f:
        for line in f:
            src, key, terms = line.rstrip("\n").split("\t")
            target = key_to_doc.get(key)
            src = int(src)
            if target is None or target == src:
                continue
            out_sets[src].add(target)
            for term in terms.split():
                counts = anchor[term]
                if target in counts:
                    counts[target] += 1
                else:
                    counts[target] = 1
                    pairs_in_memory += 1
            if pairs_in_memory >= ANCHOR_POSTINGS_PER_PARTIAL:
                anchor_paths.append(flush_anchor_partial(anchor, partial_dir, len(anchor_paths)))
                anchor.clear()
                pairs_in_memory = 0

    if anchor:
        anchor_paths.append(flush_anchor_partial(anchor, partial_dir, len(anchor_paths)))
        anchor.clear()

    out_links = [sorted(s) for s in out_sets]
    return out_links, anchor_paths, sum(len(t) for t in out_links)


def flush_anchor_partial(anchor: dict, partial_dir: Path, partial_num: int) -> Path:
    """Write anchor-text postings (doc_id,0,weight,ANCHOR_BIT,) in sorted term order."""
    path = Path(partial_dir) / f"anchor_{partial_num:03d}.txt"
    with open(path, "w", encoding="utf-8") as f:
        for term in sorted(anchor):
            counts = anchor[term]
            encoded = "|".join(
                f"{doc_id},0,{counts[doc_id] * ANCHOR_WEIGHT:g},{ANCHOR_BIT},"
                for doc_id in sorted(counts)
            )
            f.write(f"{term}\t{encoded}\n")
    print(f"  flushed {len(anchor)} anchor terms -> {path.name}")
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


def merge_partials(partial_paths: list[Path], index_dir: Path, num_docs: int,
                   first_anchor_partial: int | None = None):
    """K-way merge of sorted partial indexes into the final index.

    Partials numbered >= first_anchor_partial hold anchor-text postings.
    Only one line per partial is held in memory at a time (plus the current
    term's postings). Computes tf-idf per posting and each document's vector
    norm (used by pivoted normalization). Returns (norms, num_unique_terms).
    """
    if first_anchor_partial is None:
        first_anchor_partial = len(partial_paths)
    streams = [_read_partial(p, i) for i, p in enumerate(partial_paths)]
    sq_sums = [0.0] * num_docs
    num_terms = 0

    with open(Path(index_dir) / INDEX_FILE, "wb") as out, \
         open(Path(index_dir) / POSITIONS_FILE, "wb") as positions_out, \
         open(Path(index_dir) / LOOKUP_FILE, "w", encoding="utf-8") as lookup:
        current, page_chunks, anchor_chunks = None, [], []
        # Tuples sort by term, then partial number -> page postings stay in doc_id order.
        for term, num, postings in heapq.merge(*streams):
            if term != current:
                if current is not None:
                    _write_term(out, current, page_chunks, anchor_chunks, num_docs, sq_sums, lookup, positions_out)
                num_terms += 1
                current, page_chunks, anchor_chunks = term, [], []
            (anchor_chunks if num >= first_anchor_partial else page_chunks).append(postings)
        if current is not None:
            _write_term(out, current, page_chunks, anchor_chunks, num_docs, sq_sums, lookup, positions_out)

    return [math.sqrt(s) for s in sq_sums], num_terms


def _write_term(out, term, page_chunks, anchor_chunks, num_docs, sq_sums, lookup, positions_out) -> None:
    """Combine a term's postings and write binary records plus its lookup row."""
    # Each row: [doc_id, tf, weighted_tf, tags, positions]
    rows = [p.split(",", 4) for p in "|".join(page_chunks).split("|")] if page_chunks else []

    if anchor_chunks:
        # Fold anchor counts into the page's own posting, or add an
        # anchor-only posting if the term never appears on the page itself.
        by_doc = {int(r[0]): r for r in rows}
        for p in "|".join(anchor_chunks).split("|"):
            doc_id, _, wtf, tags, _ = p.split(",", 4)
            d = int(doc_id)
            row = by_doc.get(d)
            if row is None:
                by_doc[d] = [doc_id, "0", wtf, tags, ""]
            else:
                row[2] = f"{float(row[2]) + float(wtf):g}"
                row[3] = str(int(row[3]) | int(tags))
        rows = [by_doc[d] for d in sorted(by_doc)]

    df = len(rows)
    idf = math.log10(num_docs / df)
    lookup.write(f"{term}\t{out.tell()}\t{df}\t{idf:.12g}\n")
    for doc_id, tf, wtf, tags, positions in rows:
        weight = (1 + math.log10(float(wtf))) * idf
        sq_sums[int(doc_id)] += weight * weight
        offset = positions_out.tell()
        count = 0
        if positions:
            # Stream values rather than duplicating a large term's entire list.
            for position in re.finditer(r"[0-9]+", positions):
                positions_out.write(POSITION.pack(int(position.group())))
                count += 1
        out.write(POSTING.pack(int(doc_id), int(tf), float(wtf), int(tags),
                               weight, offset, count))


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #
def _compute_stats(index_dir: Path, num_docs: int, num_terms: int, num_partials: int) -> dict:
    index_dir = Path(index_dir)
    kb = lambda name: round((index_dir / name).stat().st_size / 1024, 1)
    sizes = {name: kb(name) for name in (INDEX_FILE, POSITIONS_FILE, LOOKUP_FILE, DOCS_FILE, FORMAT_FILE)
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
