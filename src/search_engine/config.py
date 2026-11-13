"""Central configuration: paths and tunable constants shared by indexer and search."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "DEV"          # unzip developer.zip into data/
INDEX_DIR = ROOT / "index"                 # all index files live here

# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #
# Flush the in-memory index to disk after this many (non-duplicate) documents.
# Spec requires >= 3 offloads; ~45k kept docs / 10k => 5 partial indexes.
DOCS_PER_PARTIAL = 10_000

# Extra weight given to terms appearing in important HTML tags.
IMPORTANT_TAGS = {
    "title": 3.0,
    "h1": 2.5,
    "h2": 2.0,
    "h3": 1.5,
    "b": 1.25,
    "strong": 1.25,
}

# Weight added to a page's weighted_tf for each time a term appears in the
# anchor text of a link pointing at that page.
ANCHOR_WEIGHT = 1.5

# Anchor-text postings are built after the main pass and also offloaded to
# disk, once this many (term, doc) pairs are held in memory.
ANCHOR_POSTINGS_PER_PARTIAL = 2_000_000

# Two pages whose 64-bit SimHashes differ in at most this many bits are
# near-duplicates; the later one is not indexed. Set to -1 to turn off
# near-duplicate removal (exact duplicates are still removed).
NEAR_DUPLICATE_BITS = 3

# PageRank: damping factor, convergence threshold (L1 change between
# iterations), and an iteration cap.
PAGERANK_DAMPING = 0.85
PAGERANK_TOLERANCE = 1e-8
PAGERANK_MAX_ITERATIONS = 100

# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
# The top RERANK_DEPTH documents by cosine tf-idf are re-scored with the
# position and PageRank bonuses below.
RERANK_DEPTH = 100

# final score = cosine
#             + PHRASE_WEIGHT    * (1 if the query occurs as an exact phrase)
#             + PROXIMITY_WEIGHT * (query terms / smallest window holding all of them)
#             + PAGERANK_WEIGHT  * (PageRank, log-scaled to 0..1)
PHRASE_WEIGHT = 0.3
PROXIMITY_WEIGHT = 0.2
PAGERANK_WEIGHT = 0.15
