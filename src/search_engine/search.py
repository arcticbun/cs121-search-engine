"""Milestones 2-3: query processing and ranking.

Memory: only the small term -> byte-offset lookup table and the per-document
metadata are loaded. For each query term we seek() into index.txt and read
that one term's postings line from disk; the inverted index itself is never
loaded into memory.

Retrieval is boolean AND: a page must contain every query term (in its text
or in the anchor text of links pointing at it). If no page contains them all,
we fall back to pages containing any of them, so the user still gets results.

Ranking, for each matching page d:
  1. cosine(q, d) over tf-idf vectors. The page weights are precomputed at
     index time and already include the important-tag and anchor-text boosts.
  2. The top RERANK_DEPTH pages by cosine are then re-scored with bonuses for
       - the query appearing as an exact phrase in the page (word positions),
       - the query terms appearing close together (smallest window of word
         positions that contains all of them), and
       - PageRank (link popularity, scaled to 0..1 at index time).
"""
from __future__ import annotations

import heapq
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import (
    INDEX_DIR,
    PAGERANK_WEIGHT,
    PHRASE_WEIGHT,
    PROXIMITY_WEIGHT,
    RERANK_DEPTH,
)
from .indexer import DOCS_FILE, INDEX_FILE, LOOKUP_FILE
from .tokenizer import tokenize_and_stem


@dataclass
class Result:
    url: str
    title: str
    score: float


@dataclass
class _Term:
    """One query term's postings line, read from disk."""
    term: str
    idf: float
    postings: list[bytes]     # raw "doc_id,tf,wtf,tags,tfidf,positions" entries


class SearchEngine:
    def __init__(self, index_dir: Path = INDEX_DIR):
        index_dir = Path(index_dir)
        with open(index_dir / LOOKUP_FILE, encoding="utf-8") as f:
            self.lookup: dict[str, int] = json.load(f)
        with open(index_dir / DOCS_FILE, encoding="utf-8") as f:
            self.docs: list[dict] = json.load(f)
        self.index_file = open(index_dir / INDEX_FILE, "rb")

    def close(self) -> None:
        self.index_file.close()

    # ------------------------------------------------------------------ #
    # Reading postings from disk
    # ------------------------------------------------------------------ #
    def _read_term(self, term: str) -> _Term | None:
        """Seek to the term's line in index.txt and split it into postings.

        Postings stay as raw bytes; each one is only parsed further if the
        page it belongs to is still a candidate.
        """
        offset = self.lookup.get(term)
        if offset is None:
            return None
        self.index_file.seek(offset)
        _, _, idf, postings = self.index_file.readline().rstrip(b"\n").split(b"\t", 3)
        return _Term(term, float(idf), postings.split(b"|"))

    @staticmethod
    def _by_doc(postings: list[bytes], only: set[int] | dict | None = None) -> dict[int, bytes]:
        """Map doc_id -> raw posting, optionally keeping only docs in `only`."""
        out = {}
        for p in postings:
            doc_id = int(p[:p.index(b",")])
            if only is None or doc_id in only:
                out[doc_id] = p
        return out

    # ------------------------------------------------------------------ #
    # Search
    # ------------------------------------------------------------------ #
    def search(self, query: str, k: int = 5) -> list[Result]:
        query_terms = tokenize_and_stem(query)
        if not query_terms:
            return []
        query_tf = Counter(query_terms)

        found = [t for t in (self._read_term(term) for term in query_tf) if t is not None]
        if not found:
            return []
        # Rarest term first, so the AND candidate set starts as small as possible.
        found.sort(key=lambda t: len(t.postings))

        # Boolean AND: every query term must be in the index and in the page.
        matches: dict[str, dict[int, bytes]] = {}
        if len(found) == len(query_tf):
            candidates = self._by_doc(found[0].postings)
            matches[found[0].term] = candidates
            for t in found[1:]:
                matches[t.term] = self._by_doc(t.postings, only=candidates)
                candidates = {d: p for d, p in candidates.items() if d in matches[t.term]}
                if not candidates:
                    break
            all_terms_match = bool(candidates)
        else:
            all_terms_match = False

        # Fallback: no page has every term, so rank pages having any of them.
        if not all_terms_match:
            matches = {t.term: self._by_doc(t.postings) for t in found}

        scores = self._cosine(found, query_tf, matches)
        top = heapq.nlargest(RERANK_DEPTH, scores.items(), key=lambda item: item[1])

        results = []
        for doc_id, cosine in top:
            score = cosine + PAGERANK_WEIGHT * self.docs[doc_id].get("pr", 0.0)
            if len(query_tf) > 1:
                term_positions = {term: self._positions(matches.get(term, {}).get(doc_id))
                                  for term in query_tf}
                score += PHRASE_WEIGHT * _phrase_found([term_positions[t] for t in query_terms])
                score += PROXIMITY_WEIGHT * _proximity(list(term_positions.values()))
            results.append((score, doc_id))
        results.sort(reverse=True)

        return [Result(self.docs[d]["url"], self.docs[d].get("title", ""), round(s, 4))
                for s, d in results[:k]]

    def _cosine(self, found: list[_Term], query_tf: Counter, matches: dict) -> dict[int, float]:
        """Cosine similarity between the query and each matching page.

        Query weights use the same (1 + log10 tf) * idf formula as the pages.
        """
        query_weights = {t.term: (1 + math.log10(query_tf[t.term])) * t.idf for t in found}
        query_norm = math.sqrt(sum(w * w for w in query_weights.values())) or 1.0

        dots: dict[int, float] = {}
        for term, postings in matches.items():
            wq = query_weights[term]
            for doc_id, p in postings.items():
                weight = float(p.split(b",", 5)[4])
                dots[doc_id] = dots.get(doc_id, 0.0) + wq * weight

        return {d: dot / ((self.docs[d]["norm"] or 1.0) * query_norm) for d, dot in dots.items()}

    @staticmethod
    def _positions(posting: bytes | None) -> list[int]:
        """Word positions stored in a raw posting ([] if missing or anchor-only)."""
        if posting is None:
            return []
        raw = posting.split(b",", 5)[5]
        return [int(x) for x in raw.split(b";")] if raw else []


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
    later = [set(ps) for ps in positions[1:]]
    for p in positions[0]:
        if all(p + i in s for i, s in enumerate(later, 1)):
            return 1.0
    return 0.0


def _proximity(positions: list[list[int]]) -> float:
    """How close together the distinct query terms appear, from 0 to 1.

    positions[i] holds the page positions of the i-th distinct query term.
    Finds the smallest span of positions containing at least one occurrence of
    every term (a sliding window over all occurrences sorted by position) and
    returns (number of terms) / (span length). Adjacent terms give 1.0; terms
    far apart give a value near 0.
    """
    if len(positions) < 2 or not all(positions):
        return 0.0

    events = sorted((p, i) for i, ps in enumerate(positions) for p in ps)
    need = len(positions)
    counts = [0] * need
    have = 0
    best = math.inf
    left = 0
    for right, (pos, term) in enumerate(events):
        if counts[term] == 0:
            have += 1
        counts[term] += 1
        while have == need:
            left_pos, left_term = events[left]
            best = min(best, pos - left_pos + 1)
            counts[left_term] -= 1
            if counts[left_term] == 0:
                have -= 1
            left += 1
    return need / best if best != math.inf else 0.0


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
