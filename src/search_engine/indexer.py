"""Build the inverted index (Milestone 1, plus duplicates, anchor text and PageRank).

Pipeline (developer-track constraints):
  1. Walk every JSON file under the data dir. Parse + tokenize + stem each page,
     fingerprint it and extract links. Use one process by default; optional
     parallel workers use a bounded queue.
  2. Skip error pages ("soft 404s": pages that only say the page doesn't
     exist) and duplicates: a page whose URL, exact text, or SimHash (within
     NEAR_DUPLICATE_BITS bits) matches a page already indexed is not indexed.
     A current page is never dropped as a near-duplicate of an old revision,
     and an exact duplicate with a current URL replaces a kept revision URL.
     Pages with no words are matched by URL only.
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
import os
import re
import shutil
import sys
import time
from collections import defaultdict, deque
from contextlib import ExitStack, nullcontext
from itertools import chain
from array import array
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import (
    ANCHOR_POSTINGS_PER_PARTIAL,
    ANCHOR_WEIGHT,
    DATA_DIR,
    DOCS_PER_PARTIAL,
    MAX_PARTIAL_POSTINGS,
    MAX_PARTIAL_POSITIONS,
    MERGE_FAN_IN,
    ERROR_PAGE_MAX_TOKENS,
    ERROR_TEXT_PATTERN,
    ERROR_TITLE_PATTERN,
    IMPORTANT_TAGS,
    INDEX_DIR,
    NEAR_DUPLICATE_BITS,
)
from .ngrams import build_ngram_index
from .pagerank import hits, pagerank, scale_ranks
from .parser import ParsedDoc, PlainTextRecord, open_document, url_key
from .quality import is_revision_url
from .simhash import NearDuplicateIndex, compute_simhash_counts
from .tokenizer import tokenize_and_stem, iter_stems
from .storage import (INDEX_FILE, LOOKUP_FILE, DOCS_FILE, POSITIONS_FILE, SOURCES_FILE, HITS_FILE,
                      NGRAM_INDEX_FILE, NGRAM_LOOKUP_FILE,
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
    with ExitStack() as files:
        try:
            doc = files.enter_context(open_document(path))
        except Exception as e:  # corrupt JSON, bad encoding, etc. -- skip the page
            print(f"[skip] {path}: {e}", file=sys.stderr)
            return None
        return _process_parsed_document(doc)


def _plain_hash(lines):
    """Hash exactly text.strip(), including whitespace between nonempty lines."""
    digest = hashlib.md5()
    trimmed = digest.copy()
    at_start = True
    for line in lines:
        if at_start:
            line = line.lstrip()
            if not line:
                continue
            at_start = False
        content = line.rstrip()
        if content:
            digest.update(content.encode("utf-8", errors="replace"))
            trimmed = digest.copy()
        # Keep whitespace in the running hash in case more content follows.
        digest.update(line[len(content):].encode("utf-8", errors="replace"))
    return trimmed.hexdigest()


def _document_stems(doc):
    if isinstance(doc, PlainTextRecord):
        return chain.from_iterable(iter_stems(line) for line in doc.lines())
    return iter_stems(doc.text)


def _process_parsed_document(doc):
    if isinstance(doc, PlainTextRecord):
        text_hash = _plain_hash(doc.lines())
    else:
        text_hash = _text_hash(doc.text)
    postings: dict[str, list] = {}

    # Body text: every occurrence counts once and records its position.
    num_tokens = 0
    for pos, term in enumerate(_document_stems(doc)):
        num_tokens += 1
        p = postings.get(term)
        if p is None:
            p = postings[term] = [0, 0.0, 0, array("I")]
        p[0] += 1
        p[1] += 1.0
        p[3].append(pos)

    if isinstance(doc, PlainTextRecord):
        # Only short pages need their body for the soft-404 phrase check.
        doc = ParsedDoc(doc.url, doc.read_text() if num_tokens < ERROR_PAGE_MAX_TOKENS else "")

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

    title = doc.important.get("title", "")
    url = doc.url
    error = is_error_page(title, doc.text, num_tokens)
    return (url, title, num_tokens, postings, text_hash,
            compute_simhash_counts((term, p[0]) for term, p in postings.items() if p[0]),
            sorted(links), error)


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def _document_paths(directory):
    """Visit files in sorted path-component order, retaining one directory at a time."""
    for name in sorted(os.listdir(directory)):
        path = directory / name
        if path.is_dir():
            if not path.is_symlink():
                yield from _document_paths(path)
        elif path.match("*.json"):
            yield path


def _documents_for_ngrams(data_dir, sources_path):
    with sources_path.open(encoding="utf-8") as sources:
        for doc_id, line in enumerate(sources):
            with open_document(data_dir / json.loads(line)) as doc:
                yield doc_id, _document_stems(doc)


def _bounded_documents(pool, paths, workers):
    """Keep at most two documents per worker in flight, in input order."""
    paths = iter(paths)
    pending = deque()
    for _ in range(workers * 2):
        path = next(paths, None)
        if path is None:
            break
        pending.append((path, pool.apply_async(process_document, (path,))))
    while pending:
        path, result = pending.popleft()
        yield path, result.get()
        path = next(paths, None)
        if path is not None:
            pending.append((path, pool.apply_async(process_document, (path,))))


def build_index(
    data_dir: Path = DATA_DIR,
    index_dir: Path = INDEX_DIR,
    docs_per_partial: int = DOCS_PER_PARTIAL,
    workers: int | None = None,
    keep_partials: bool = False,
    near_duplicate_bits: int = NEAR_DUPLICATE_BITS,
    *,
    with_sources: bool = False,
    with_hits: bool = False,
    with_ngrams: bool = False,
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
    num_files = sum(1 for _ in data_dir.rglob("*.json"))
    if not num_files:
        raise SystemExit(f"No JSON files found under {data_dir}")

    paths = _document_paths(data_dir)
    partial_dir = index_dir / PARTIAL_SUBDIR
    shutil.rmtree(partial_dir, ignore_errors=True)
    partial_dir.mkdir(parents=True, exist_ok=True)

    # A failed rebuild must not look like a complete, compatible index.
    (index_dir / FORMAT_FILE).unlink(missing_ok=True)
    start = time.perf_counter()
    print(f"Indexing {num_files} files from {data_dir}")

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

    sources_path = partial_dir / SOURCES_FILE
    if workers == 1:
        results = ((path, None) for path in paths)
        pool = None
    else:
        pool = Pool(workers)
        results = _bounded_documents(pool, paths, workers)

    links_path = partial_dir / LINKS_FILE
    try:
        with open(links_path, "w", encoding="utf-8") as links_out, \
             open(index_dir / SKIPPED_FILE, "w", encoding="utf-8") as skip_out, \
             (sources_path.open("w", encoding="utf-8") if with_sources or with_ngrams
              else nullcontext()) as sources:
            skip_out.write("skipped_url\treason\tkept_url\n")
            for n, (path, result) in enumerate(results, 1):
                if pool is None:
                    # Release the previous page before parsing the next. Large
                    # JSON/HTML documents must not overlap a buffered partial.
                    postings = links = positions = None
                    if path.stat().st_size > 1_000_000:
                        if index:
                            partial_paths.append(flush_partial(index, partial_dir, len(partial_paths)))
                            index.clear()
                            docs_in_memory = 0
                            partial_postings = partial_positions = 0
                        gc.collect()
                    result = process_document(path)
                if n % 1000 == 0:
                    print(f"  {n}/{num_files} files  ({time.perf_counter() - start:.0f}s)")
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
                # Pages without words all look alike, so matching their text
                # would merge unrelated pages and pool the links to them.
                if kept is None and length > 0:
                    kept, kind = hash_to_doc.get(text_hash), "exact"
                if kept is None and near_index is not None and length > 0:
                    # Old revisions are demoted in ranking, so one must not
                    # stand in for a current page with slightly different text.
                    accept = None if is_revision_url(url) else (
                        lambda d: not is_revision_url(docs[d]["url"]))
                    kept, kind = near_index.find(fingerprint, accept), "near"
                if kept is not None:
                    duplicate_counts[kind] += 1
                    key_to_doc.setdefault(key, kept)
                    # The text is identical, so show the current page's URL
                    # rather than an old revision's.
                    kept_url = docs[kept]["url"]
                    if kind == "exact" and is_revision_url(kept_url) and not is_revision_url(url):
                        docs[kept]["url"] = url
                        url = kept_url      # the revision URL is the one dropped
                    skip_out.write(f"{url}\t{kind}_duplicate\t{docs[kept]['url']}\n")
                    continue

                doc_id = len(docs)
                docs.append({"url": url, "title": title, "length": length})
                if sources is not None:
                    sources.write(json.dumps(path.relative_to(data_dir).as_posix()) + "\n")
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

    # The final document can itself be large, even after its partial was flushed.
    result = postings = positions = links = None
    # Fingerprints are no longer needed; release them before graph construction.
    del hash_to_doc, near_index, results
    print("Resolving links (anchor text + link graph)...")
    out_links, anchor_paths, num_edges = process_links(links_path, key_to_doc, len(docs), partial_dir)

    del key_to_doc

    print(f"Running PageRank on {len(docs)} pages / {num_edges} links...")
    ranks, pr_iterations = pagerank(out_links)
    hits_path = index_dir / HITS_FILE
    if with_hits:
        print("Running HITS on the corpus link graph...")
        hubs, authorities = hits(out_links)
        with hits_path.open("w", encoding="utf-8") as f:
            json.dump(list(zip(scale_ranks(hubs), scale_ranks(authorities))), f)
        del hubs, authorities
    else:
        hits_path.unlink(missing_ok=True)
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

    if with_ngrams:
        print("Indexing two- and three-term phrases...")
        build_ngram_index(_documents_for_ngrams(data_dir, sources_path), index_dir, partial_dir)
    else:
        for name in (NGRAM_INDEX_FILE, NGRAM_LOOKUP_FILE):
            (index_dir / name).unlink(missing_ok=True)

    if with_sources:
        sources_path.replace(index_dir / SOURCES_FILE)
    else:
        (index_dir / SOURCES_FILE).unlink(missing_ok=True)

    if not keep_partials:
        shutil.rmtree(partial_dir, ignore_errors=True)

    # Retire only known generated files from the previous format after success.
    for legacy_name in ("index.txt", "lookup.json"):
        (index_dir / legacy_name).unlink(missing_ok=True)

    with open(index_dir / FORMAT_FILE, "w", encoding="utf-8") as f:
        json.dump({"version": FORMAT_VERSION, "posting_size": POSTING.size}, f)

    stats = _compute_stats(index_dir, len(docs), num_terms, num_page_partials)
    stats.update({
        "num_files": num_files,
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
            # Keep one copy of the line, including the positional payload.
            yield line[:line.index("\t")], partial_num, line


def _reduce_partials(paths: list[Path], work_dir: Path, prefix: str) -> list[Path]:
    """Merge batches of partials until at most MERGE_FAN_IN files remain.

    A term found in several partials of a batch gets several consecutive lines
    in the merged file, in the original partial order. Lines are copied, never
    joined, so this adds no memory and the final index is unchanged.
    """
    originals = set(paths)
    generation = 0
    while len(paths) > MERGE_FAN_IN:
        merged = []
        for start in range(0, len(paths), MERGE_FAN_IN):
            batch = paths[start:start + MERGE_FAN_IN]
            path = work_dir / f"{prefix}_{generation}_{start}.txt"
            with open(path, "w", encoding="utf-8") as out:
                for _, _, line in heapq.merge(*(_read_partial(p, i) for i, p in enumerate(batch))):
                    out.write(line)
            for p in batch:
                if p not in originals:      # the caller owns the original partials
                    p.unlink()
            merged.append(path)
        paths = merged
        generation += 1
    return paths


def merge_partials(partial_paths: list[Path], index_dir: Path, num_docs: int,
                   first_anchor_partial: int | None = None):
    """K-way merge of sorted partial indexes into the final index, in batches.

    Batching bounds the number of open files; see _reduce_partials.

    Partials numbered >= first_anchor_partial hold anchor-text postings.
    Only one line per partial is held in memory at a time (plus the current
    term's postings). Computes tf-idf per posting and each document's vector
    norm (used by pivoted normalization). Returns (norms, num_unique_terms).
    """
    if first_anchor_partial is None:
        first_anchor_partial = len(partial_paths)
    with TemporaryDirectory(dir=index_dir) as work:
        work_dir = Path(work)
        pages = _reduce_partials(list(partial_paths[:first_anchor_partial]), work_dir, "page")
        anchors = _reduce_partials(list(partial_paths[first_anchor_partial:]), work_dir, "anchor")
        return _merge_to_index(pages + anchors, index_dir, num_docs, len(pages))


def _merge_to_index(partial_paths, index_dir, num_docs, first_anchor_partial):
    """Final merge step: write index.bin, positions.bin and lookup.tsv."""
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


# Match headers and keep a span into the original line for the position list.
# A single posting can contain millions of positions.
_PARTIAL_POSTING = re.compile(r"(\d+),(\d+),([^,]+),(\d+),([^|\n]*)")
_POSITION_NUMBER = re.compile(r"[0-9]+")


def _partial_records(lines):
    for line in lines:
        yield from _PARTIAL_POSTING.finditer(line, line.index("\t") + 1)


def _write_term(out, term, page_chunks, anchor_chunks, num_docs, sq_sums, lookup, positions_out) -> None:
    """Merge headers in document order and write positions from their original lines."""
    rows = {int(m[1]): [int(m[2]), float(m[3]), int(m[4]), m]
            for m in _partial_records(page_chunks)}
    for m in _partial_records(anchor_chunks):
        doc_id = int(m[1])
        if doc_id in rows:
            row = rows[doc_id]
            row[1] = float(f"{row[1] + float(m[3]):g}")
            row[2] |= int(m[4])
        else:
            rows[doc_id] = [0, float(m[3]), int(m[4]), None]

    df = len(rows)
    idf = math.log10(num_docs / df)
    lookup.write(f"{term}\t{out.tell()}\t{df}\t{idf:.12g}\n")
    # Page partials already arrive in doc-ID order. Anchor-only pages can
    # introduce new IDs anywhere in that order.
    for doc_id in sorted(rows) if anchor_chunks else rows:
        tf, wtf, tags, match = rows[doc_id]
        weight = (1 + math.log10(wtf)) * idf
        sq_sums[doc_id] += weight * weight
        offset = positions_out.tell()
        count = 0
        if match is not None:
            start, end = match.span(5)
            for position in _POSITION_NUMBER.finditer(match.string, start, end):
                positions_out.write(POSITION.pack(int(position.group())))
                count += 1
        out.write(POSTING.pack(doc_id, tf, wtf, tags, weight, offset, count))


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
