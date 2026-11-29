"""Duplicate detection: SimHash fingerprints and a fast near-duplicate lookup.

compute_simhash_64 and hamming_distance are ported from our Assignment 2
crawler (crawl_stats.py), with the per-word hash cached because the same
stems repeat across tens of thousands of pages.
"""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from hashlib import md5


@lru_cache(maxsize=20_000)
def _word_hash(word: str) -> int:
    """64-bit hash of a word: the first 16 hex digits of its MD5.

    MD5 is fine here: we only need evenly spread bits, not security. The same
    word always gives the same bits, which is what makes pages comparable.
    """
    return int(md5(word.encode("utf-8")).hexdigest()[:16], 16)


def compute_simhash_64(words: list[str]) -> int:
    """64-bit SimHash of a page, weighting each word by 1 + log(its count).

    For every bit position, each distinct word adds its weight when its hash
    has a 1 there and subtracts it when the hash has a 0. The fingerprint
    keeps a 1 wherever the total ends up positive.

    A normal hash changes completely when one word changes, so it only finds
    identical pages. In SimHash each bit is a vote over all the page's words,
    so changing a few words only flips bits whose vote was close to zero:
    similar pages get fingerprints that differ in few bits, while unrelated
    pages differ in about half (~32 of 64).

    Why log weights (the crawler used raw counts): on this corpus raw counts
    let one very frequent token, like "0" in a data file, outvote everything
    else, so unrelated pages full of numbers got nearly identical
    fingerprints. On a sample of 1,500 pairs flagged that way, ~32% shared
    under 80% of their words; with log weights that false-positive rate fell
    to ~2%.
    """
    return compute_simhash_counts(Counter(words).items())


def compute_simhash_counts(counts):
    """Fingerprint already-counted terms without materializing all occurrences."""
    v = [0.0] * 64
    for word, count in counts:
        h = _word_hash(word)
        weight = 1.0 + math.log(count)
        for i in range(64):
            if (h >> i) & 1:
                v[i] += weight
            else:
                v[i] -= weight

    fingerprint = 0
    for i in range(64):
        if v[i] > 0:
            fingerprint |= 1 << i
    return fingerprint


def hamming_distance(f1: int, f2: int) -> int:
    """Number of bit positions in which two fingerprints differ."""
    return (f1 ^ f2).bit_count()


class NearDuplicateIndex:
    """Finds a stored fingerprint within `max_distance` bits of a new one.

    Comparing each new page with every earlier page would take ~1.5 billion
    comparisons for 55k pages. Instead the 64 bits are cut into
    max_distance + 1 bands. If two fingerprints differ in at most
    max_distance bits, those differences can touch at most max_distance
    bands, so at least one band is identical (pigeonhole principle). We only
    compare against fingerprints that share some band exactly, found with
    one hash-table lookup per band.
    """

    def __init__(self, max_distance: int):
        self.max_distance = max_distance
        num_bands = max_distance + 1
        width, extra = divmod(64, num_bands)
        self.bands: list[tuple[int, int]] = []   # (shift, mask) per band
        shift = 0
        for b in range(num_bands):
            w = width + (1 if b < extra else 0)
            self.bands.append((shift, (1 << w) - 1))
            shift += w
        # One table per band: band value -> [(fingerprint, doc_id), ...]
        self.tables: list[dict[int, list[tuple[int, int]]]] = [{} for _ in self.bands]

    def find(self, fingerprint: int, accept=None) -> int | None:
        """Return the doc_id of a stored near-duplicate, or None.

        If accept is given, stored docs for which accept(doc_id) is false
        are passed over and the search continues.
        """
        for (shift, mask), table in zip(self.bands, self.tables):
            for other, doc_id in table.get((fingerprint >> shift) & mask, ()):
                if (hamming_distance(fingerprint, other) <= self.max_distance
                        and (accept is None or accept(doc_id))):
                    return doc_id
        return None

    def add(self, fingerprint: int, doc_id: int) -> None:
        for (shift, mask), table in zip(self.bands, self.tables):
            table.setdefault((fingerprint >> shift) & mask, []).append((fingerprint, doc_id))
