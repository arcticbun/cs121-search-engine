"""Milestones 2–3: query processing and ranking.

Must NOT load the full index into memory: load only the small term->offset
lookup, then seek() into the index file(s) to read each query term's postings.
Target response time <= 300 ms (ideally ~100 ms).
"""


def search(query: str, k: int = 5) -> list[str]:
    """Return the top-k URLs for a query (MS2: boolean AND; MS3: tf-idf ranking)."""
    raise NotImplementedError("TODO (MS2)")
