"""Disk-based AND retrieval with pivoted TF-IDF and position/PageRank bonuses.

Only a sparse lexicon directory and document metadata stay in RAM. Fixed-size
postings contain references to a separate position file, which is read only
for shortlisted pages. Partial matching is opt-in and exposed in SearchResponse.
"""
from __future__ import annotations

import heapq
import json
import math
import re
import sys
from array import array
from bisect import bisect_left
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .config import (INDEX_DIR, HITS_WEIGHT, PAGERANK_WEIGHT, PHRASE_WEIGHT, PROXIMITY_WEIGHT,
                     RERANK_DEPTH, NORM_SLOPE, REVISION_PENALTY, DIRECTORY_PENALTY)
from .storage import (DOCS_FILE, INDEX_FILE, LOOKUP_FILE, POSITIONS_FILE, FORMAT_FILE, HITS_FILE,
                      NGRAM_DOC_ID, NGRAM_INDEX_FILE, NGRAM_LOOKUP_FILE,
                      FORMAT_VERSION, POSTING, POSITION, DiskLookup)
from .tokenizer import tokenize_and_stem


@dataclass
class Result:
    url: str
    title: str
    score: float


@dataclass
class SearchResponse:
    results: list[Result]
    partial: bool = False


def _quality_factor(url: str, title: str) -> float:
    """Demote archived revisions and directory listings without deleting them."""
    parsed = urlsplit(url)
    params = parse_qs(parsed.query)
    factor = 1.0
    wiki_revision = "/wiki/" in parsed.path and bool(params.get("version"))
    actions = params.get("do", []) + params.get("action", [])
    if params.get("rev") or wiki_revision or any(
            action in {"edit", "revisions", "diff", "history"} for action in actions):
        factor *= REVISION_PENALTY
    if re.match(r"^index of(?:\s+/|$)", title.strip(), re.IGNORECASE):
        factor *= DIRECTORY_PENALTY
    return factor


class SearchEngine:
    def __init__(self, index_dir: Path = INDEX_DIR, *, use_hits: bool = False,
                 use_ngrams: bool = False):
        index_dir = Path(index_dir)
        try:
            metadata = json.loads((index_dir / FORMAT_FILE).read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError) as exc:
            raise ValueError("Index is missing, incomplete, or uses the old format. "
                             "Run python scripts/build_index.py to rebuild it.") from exc
        if metadata.get("version") != FORMAT_VERSION or metadata.get("posting_size") != POSTING.size:
            raise ValueError("Unsupported index format; rebuild with scripts/build_index.py.")
        with ExitStack() as stack:
            self.lookup = DiskLookup(index_dir / LOOKUP_FILE)
            stack.callback(self.lookup.close)
            with open(index_dir / DOCS_FILE, encoding="utf-8") as f:
                self.docs = json.load(f)
            self.hits = None
            if use_hits:
                try:
                    with open(index_dir / HITS_FILE, encoding="utf-8") as f:
                        self.hits = json.load(f)
                except FileNotFoundError as exc:
                    raise ValueError("HITS scores are missing. Rebuild with --hits.") from exc
                if len(self.hits) != len(self.docs):
                    raise ValueError("HITS scores do not match the index. Rebuild with --hits.")
            self.index_file = stack.enter_context(open(index_dir / INDEX_FILE, "rb"))
            self.positions_file = stack.enter_context(open(index_dir / POSITIONS_FILE, "rb"))
            self.ngram_lookup = None
            ngram_lookup_path = index_dir / NGRAM_LOOKUP_FILE
            ngram_index_path = index_dir / NGRAM_INDEX_FILE
            if use_ngrams and ngram_lookup_path.is_file() and ngram_index_path.is_file():
                self.ngram_lookup = DiskLookup(ngram_lookup_path)
                stack.callback(self.ngram_lookup.close)
                self.ngram_file = stack.enter_context(ngram_index_path.open("rb"))
            self._resources = stack.pop_all()
        self.average_norm = sum(d["norm"] for d in self.docs) / max(1, len(self.docs)) or 1.0
        for doc in self.docs:
            doc["quality"] = _quality_factor(doc["url"], doc.get("title", ""))

    def close(self):
        self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _read_postings(self, entry, only=None):
        """Read fixed-size blocks; keep only surviving candidates when supplied."""
        offset, df, _ = entry
        self.index_file.seek(offset)
        postings = {}
        remaining = df
        while remaining:
            count = min(remaining, 2048)
            block = self.index_file.read(count * POSTING.size)
            if len(block) != count * POSTING.size:
                raise ValueError("Truncated index; rebuild it before searching.")
            for row in POSTING.iter_unpack(block):
                doc_id = row[0]
                if only is None or doc_id in only:
                    # Ranking needs only score and the position reference.
                    postings[doc_id] = (row[4], row[5], row[6])
            remaining -= count
        return postings

    def search(self, query: str, k: int = 5) -> list[Result]:
        """Strict AND API: every returned page contains every distinct stem."""
        return self.search_response(query, k).results

    def search_response(self, query: str, k: int = 5, *, allow_partial: bool = False,
                        exact_phrase: bool = False) -> SearchResponse:
        if k <= 0:
            return SearchResponse([])
        query_terms = tokenize_and_stem(query)
        if exact_phrase and len(query_terms) not in (2, 3):
            raise ValueError("Exact phrase search requires two or three words.")
        if not query_terms:
            return SearchResponse([])
        query_tf = Counter(query_terms)
        entries = {term: self.lookup.get(term) for term in query_tf}
        missing = any(entry is None for entry in entries.values())
        if missing and not allow_partial:
            return SearchResponse([])
        found = sorted(((term, entry) for term, entry in entries.items() if entry is not None),
                       key=lambda item: item[1][1])
        if not found:
            return SearchResponse([])
        matches = {}
        indexed_phrase = exact_phrase and self.ngram_lookup is not None
        candidates = self._phrase_docs(query_terms) if indexed_phrase else None
        if indexed_phrase and not candidates:
            return SearchResponse([])
        if not missing:
            for term, entry in found:
                postings = self._read_postings(entry, candidates)
                matches[term] = postings
                candidates = postings.keys() if candidates is None else candidates & postings.keys()
                if not candidates:
                    break
        partial = missing or not candidates
        if partial:
            if exact_phrase or not allow_partial:
                return SearchResponse([])
            matches = {term: self._read_postings(entry) for term, entry in found}
        else:
            if exact_phrase and not indexed_phrase:
                candidates = {d for d in candidates if _phrase_found(
                    [self._positions(matches[t][d]) for t in query_terms])}
            matches = {term: {d: rows[d] for d in candidates} for term, rows in matches.items()}

        query_weights = {term: (1 + math.log10(query_tf[term])) * entry[2] for term, entry in found}
        query_norm = math.sqrt(sum(w * w for w in query_weights.values())) or 1.0
        dots = {}
        for term, postings in matches.items():
            for doc_id, (weight, _, _) in postings.items():
                dots[doc_id] = dots.get(doc_id, 0.0) + query_weights[term] * weight
        scores = {}
        for d, dot in dots.items():
            doc = self.docs[d]
            denominator = (1 - NORM_SLOPE) * self.average_norm + NORM_SLOPE * doc["norm"]
            lexical = dot / (denominator * query_norm)
            # Apply quality and popularity before shortlisting as well as after
            # positional scoring, so penalties actually affect the candidate pool.
            score = lexical + PAGERANK_WEIGHT * doc.get("pr", 0.0)
            if self.hits is not None:
                hub, authority = self.hits[d]
                score += HITS_WEIGHT * (0.2 * hub + 0.8 * authority)
            scores[d] = score * doc["quality"]
        top = heapq.nlargest(max(k, RERANK_DEPTH), scores, key=lambda d: (scores[d], -d))
        results = []
        for d in top:
            score = scores[d]
            if exact_phrase:
                # A contiguous phrase already gives the highest proximity bonus.
                bonus = PHRASE_WEIGHT + (PROXIMITY_WEIGHT if len(query_tf) > 1 else 0.0)
                score += bonus * self.docs[d]["quality"]
            elif len(query_terms) > 1:
                positions = {term: self._positions(matches.get(term, {}).get(d)) for term in query_tf}
                bonus = PHRASE_WEIGHT * _phrase_found([positions[t] for t in query_terms])
                bonus += PROXIMITY_WEIGHT * _proximity(list(positions.values()))
                score += bonus * self.docs[d]["quality"]
            results.append((score, d))
        results.sort(key=lambda item: (-item[0], item[1]))
        return SearchResponse([Result(self.docs[d]["url"], self.docs[d].get("title", ""), round(score, 4))
                               for score, d in results[:k]], partial=partial)

    def _phrase_docs(self, terms):
        entry = self.ngram_lookup.get(" ".join(terms))
        if entry is None:
            return set()
        offset, count, _ = entry
        self.ngram_file.seek(offset)
        raw = self.ngram_file.read(count * NGRAM_DOC_ID.size)
        if len(raw) != count * NGRAM_DOC_ID.size:
            raise ValueError("Truncated n-gram postings. Rebuild with --ngrams.")
        return {doc_id for (doc_id,) in NGRAM_DOC_ID.iter_unpack(raw)}

    def _positions(self, posting):
        if posting is None or posting[2] == 0:
            return []
        _, offset, count = posting
        self.positions_file.seek(offset)
        raw = self.positions_file.read(count * POSITION.size)
        if len(raw) != count * POSITION.size:
            raise ValueError("Truncated positions file; rebuild the index.")
        values = array("I")
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
        return values


# --------------------------------------------------------------------------- #
# Position-based scoring
# --------------------------------------------------------------------------- #
def _phrase_found(positions: list[list[int]]) -> float:
    """1.0 if the query terms occur consecutively, in query order, somewhere in the page.

    positions[i] holds the page positions of the i-th query term. The phrase
    starts at p if term i is at position p + i for every i.
    """
    if not all(positions):
        return 0.0
    # Positions are sorted. Binary search avoids allocating large temporary sets
    # for frequent terms, and stops as soon as one phrase occurrence is found.
    anchor = min(range(len(positions)), key=lambda i: len(positions[i]))
    for position in positions[anchor]:
        start = position - anchor
        for i, ps in enumerate(positions):
            if i == anchor:
                continue
            at = bisect_left(ps, start + i)
            if at == len(ps) or ps[at] != start + i:
                break
        else:
            return 1.0
    return 0.0

def _proximity(positions: list[list[int]]) -> float:
    """How close together the distinct query terms appear, from 0 to 1.

    positions[i] holds the page positions of the i-th distinct query term.
    Finds the smallest span of positions containing at least one occurrence of
    every term (one heap cursor per sorted position list) and
    returns (number of terms) / (span length). Adjacent terms give 1.0; terms
    far apart give a value near 0.
    """
    if len(positions) < 2 or not all(positions):
        return 0.0

    # Smallest range covering one entry from each sorted position list. Only
    # one cursor per term is kept, rather than sorting all occurrences together.
    heap = [(ps[0], i, 0) for i, ps in enumerate(positions)]
    heapq.heapify(heap)
    right = max(ps[0] for ps in positions)
    best = math.inf
    while heap:
        left, term, offset = heapq.heappop(heap)
        best = min(best, right - left + 1)
        offset += 1
        if offset == len(positions[term]):
            break
        value = positions[term][offset]
        right = max(right, value)
        heapq.heappush(heap, (value, term, offset))
    return len(positions) / best if best != math.inf else 0.0



# --------------------------------------------------------------------------- #
# Convenience API
# --------------------------------------------------------------------------- #
_engine: SearchEngine | None = None


def search(query: str, k: int = 5) -> list[str]:
    """Return the top-k URLs for a query (loads the engine on first use)."""
    global _engine
    if _engine is None:
        _engine = SearchEngine()
    return [r.url for r in _engine.search(query, k)]
