"""Build the inverted index.

Usage:
    python scripts/build_index.py                       # full corpus in data/DEV
    python scripts/build_index.py --data-dir data/DEV/aiclub_ics_uci_edu --index-dir /tmp/cs121-small-index
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.config import DATA_DIR, DOCS_PER_PARTIAL, INDEX_DIR, NEAR_DUPLICATE_BITS  # noqa: E402
from search_engine.indexer import build_index  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    ap.add_argument("--docs-per-partial", type=int, default=DOCS_PER_PARTIAL)
    ap.add_argument("--workers", type=int, default=None, help="parser processes (default: 1 to limit memory)")
    ap.add_argument("--keep-partials", action="store_true", help="don't delete partial indexes after merging")
    ap.add_argument("--summaries", action="store_true", help="keep corpus paths for web summaries")
    ap.add_argument("--hits", action="store_true", help="compute HITS hub and authority scores")
    ap.add_argument("--ngrams", action="store_true", help="build two- and three-term phrase indexes")
    ap.add_argument("--near-dup-bits", type=int, default=NEAR_DUPLICATE_BITS,
                    help="max SimHash bit difference for near-duplicates (-1 turns near-dup removal off)")
    args = ap.parse_args()

    stats = build_index(args.data_dir, args.index_dir, args.docs_per_partial, args.workers,
                        args.keep_partials, args.near_dup_bits, with_sources=args.summaries,
                        with_hits=args.hits, with_ngrams=args.ngrams)
    print(json.dumps(stats, indent=2))
