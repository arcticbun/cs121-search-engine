"""Milestone 1: build the inverted index.

Pipeline (developer track constraints):
  1. Walk every JSON file under DATA_DIR, assigning integer doc IDs.
  2. Parse + tokenize + stem; accumulate postings in an in-memory dict.
  3. Every DOCS_PER_PARTIAL docs, flush the dict to a sorted partial index on disk
     (must happen >= 3 times) and clear memory.
  4. After all docs, k-way merge partial indexes into the final index.
  5. Write doc-id -> URL map and a term -> byte-offset lookup for the searcher.

Posting format (MS1): (doc_id, term_frequency[, weighted_tf for important text])
"""
from .config import DATA_DIR, DOCS_PER_PARTIAL, INDEX_DIR, PARTIAL_DIR  # noqa: F401


def build_index() -> None:
    raise NotImplementedError("TODO (MS1)")


def flush_partial(index: dict, partial_num: int) -> None:
    """Write the in-memory index to PARTIAL_DIR, terms in sorted order."""
    raise NotImplementedError("TODO (MS1)")


def merge_partials() -> None:
    """K-way merge of sorted partial indexes into the final on-disk index."""
    raise NotImplementedError("TODO (MS1)")


def report_stats() -> dict:
    """Return #documents, #unique tokens, and total index size in KB (for the MS1 report)."""
    raise NotImplementedError("TODO (MS1)")
