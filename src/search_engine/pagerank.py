"""Link scores over the corpus graph, computed once at index time."""
from __future__ import annotations

import math

from .config import PAGERANK_DAMPING, PAGERANK_MAX_ITERATIONS, PAGERANK_TOLERANCE


def pagerank(
    out_links: list[list[int]],
    damping: float = PAGERANK_DAMPING,
    tolerance: float = PAGERANK_TOLERANCE,
    max_iterations: int = PAGERANK_MAX_ITERATIONS,
) -> tuple[list[float], int]:
    """Power iteration. out_links[d] lists the doc IDs that doc d links to.

    Each round, every page splits `damping` of its rank evenly among the pages
    it links to. A page with no outgoing links (a "dangling" page) would leak
    its rank, so its rank is spread evenly over all pages instead. The
    remaining (1 - damping) is the random surfer jumping to any page.

    Stops when the total change in rank (L1 distance) drops below `tolerance`.
    Returns (ranks summing to 1, iterations run).
    """
    n = len(out_links)
    if n == 0:
        return [], 0

    ranks = [1.0 / n] * n
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        new = [0.0] * n
        dangling = 0.0
        for src, targets in enumerate(out_links):
            if targets:
                share = damping * ranks[src] / len(targets)
                for t in targets:
                    new[t] += share
            else:
                dangling += ranks[src]

        base = (1.0 - damping) / n + damping * dangling / n
        new = [r + base for r in new]
        change = sum(abs(a - b) for a, b in zip(new, ranks))
        ranks = new
        if change < tolerance:
            break
    return ranks, iterations


def scale_ranks(ranks: list[float]) -> list[float]:
    """Map raw PageRank to 0..1 for use in ranking.

    PageRank is extremely skewed (a few hub pages hold most of it), so we use
    log(1 + rank * N) and divide by the maximum. An average page (rank 1/N)
    scores log(2) / max, and a page nobody links to stays close to 0.
    """
    n = len(ranks)
    if n == 0:
        return []
    logged = [math.log(1.0 + r * n) for r in ranks]
    top = max(logged) or 1.0
    return [x / top for x in logged]


def hits(out_links: list[list[int]], tolerance: float = 1e-8,
         max_iterations: int = 100) -> tuple[list[float], list[float]]:
    """Return hub and authority vectors using Kleinberg's HITS iteration."""
    count = len(out_links)
    if count == 0:
        return [], []

    def normalize(scores):
        norm = math.sqrt(sum(score * score for score in scores)) or 1.0
        return [score / norm for score in scores]

    hubs = authorities = [1.0 / math.sqrt(count)] * count
    for _ in range(max_iterations):
        incoming = [0.0] * count
        for doc_id, targets in enumerate(out_links):
            for target in targets:
                incoming[target] += hubs[doc_id]
        new_authorities = normalize(incoming)
        new_hubs = normalize([sum(new_authorities[target] for target in targets)
                              for targets in out_links])
        change = (sum(abs(a - b) for a, b in zip(authorities, new_authorities))
                  + sum(abs(a - b) for a, b in zip(hubs, new_hubs)))
        hubs, authorities = new_hubs, new_authorities
        if change < tolerance:
            break
    return hubs, authorities
