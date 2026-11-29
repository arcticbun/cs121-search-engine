"""Central configuration: paths and tunable constants shared by indexer and search."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "DEV"          # unzip developer.zip into data/
INDEX_DIR = ROOT / "index"                 # all index files live here

# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #
# Flush the in-memory index to disk after this many (non-duplicate) documents.
# Smaller partials limit memory even for pages with many unique words.
DOCS_PER_PARTIAL = 1_000
MAX_PARTIAL_POSTINGS = 100_000
MAX_PARTIAL_POSITIONS = 500_000

# Most partial indexes opened at once by each merge step. A full build writes
# over 300, more than the 256 open files macOS allows a process by default.
MERGE_FAN_IN = 32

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
ANCHOR_POSTINGS_PER_PARTIAL = 100_000

# Two pages whose 64-bit SimHashes differ in at most this many bits are
# near-duplicates; the later one is not indexed. Set to -1 to turn off
# near-duplicate removal (exact duplicates are still removed).
NEAR_DUPLICATE_BITS = 3

# Error pages ("soft 404s"): pages the server returned normally but that only
# say the page doesn't exist. A page is skipped if its title has an error
# phrase, or if it has fewer than ERROR_PAGE_MAX_TOKENS tokens and its text has
# one. Bare words like "error" or "forbidden" are deliberately not used: real
# pages such as "Error Handlers" or "Forbidden Configurations" contain them.
ERROR_PAGE_MAX_TOKENS = 100
ERROR_TITLE_PATTERN = (r"not found|\berror 404\b|\b404 error\b|error occurred|access denied"
                       r"|^\s*(403\s+)?forbidden\s*$")
ERROR_TEXT_PATTERN = (r"page (was )?not found|\b404\b[^.]{0,30}not found|\berror 404\b"
                      r"|(could not|cannot|can't|couldn't) be found|does not appear to exist"
                      r"|requested url[^.]{0,80}was not found|no longer exists")

# PageRank: damping factor, convergence threshold (L1 change between
# iterations), and an iteration cap.
PAGERANK_DAMPING = 0.85
PAGERANK_TOLERANCE = 1e-8
PAGERANK_MAX_ITERATIONS = 100

# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
# The top RERANK_DEPTH documents by pivoted TF-IDF, PageRank and quality
# receive the position bonuses below.
RERANK_DEPTH = 100

# final score = quality_factor * (pivoted_tf_idf
#             + PHRASE_WEIGHT    * (1 if the query occurs as an exact phrase)
#             + PROXIMITY_WEIGHT * (query terms / smallest window holding all of them)
#             + PAGERANK_WEIGHT  * (PageRank, log-scaled to 0..1))
PHRASE_WEIGHT = 0.3
PROXIMITY_WEIGHT = 0.2
# Keep popularity secondary to topical relevance after pivoted normalization;
# otherwise generic, highly linked homepages dominate broad subject queries.
PAGERANK_WEIGHT = 0.05
HITS_WEIGHT = 0.03

# Pivot the document-vector normalization around the corpus average. A positive
# intercept prevents a tiny page from winning solely through a near-zero norm.
NORM_SLOPE = 0.2
REVISION_PENALTY = 0.5
DIRECTORY_PENALTY = 0.35
