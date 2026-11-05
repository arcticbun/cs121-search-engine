"""Central configuration: paths and tunable constants shared by indexer and search."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "DEV"          # unzip developer.zip into data/
INDEX_DIR = ROOT / "index"                 # all index files live here
PARTIAL_DIR = INDEX_DIR / "partial"        # partial indexes flushed during build

# Flush the in-memory index to disk after this many documents.
# Spec requires >= 3 offloads; ~55k docs / 15k => 4 partial indexes.
DOCS_PER_PARTIAL = 15_000

# Extra weight given to terms appearing in important HTML tags.
IMPORTANT_TAGS = {
    "title": 3.0,
    "h1": 2.5,
    "h2": 2.0,
    "h3": 1.5,
    "b": 1.25,
    "strong": 1.25,
}
