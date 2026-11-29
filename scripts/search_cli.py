"""Interactive console search.

Usage:
    python scripts/search_cli.py               # prompt for queries
    python scripts/search_cli.py -k 10         # show 10 results per query
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.config import INDEX_DIR  # noqa: E402
from search_engine.search import SearchEngine  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", type=int, default=5, help="number of results to show (default 5)")
    ap.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    ap.add_argument("--partial", action="store_true",
                    help="show labeled partial matches only when AND finds nothing")
    ap.add_argument("--hits", action="store_true", help="use HITS scores in ranking")
    ap.add_argument("--phrase", action="store_true", help="match exact phrases of two or three words")
    args = ap.parse_args()

    start = time.perf_counter()
    try:
        engine = SearchEngine(args.index_dir, use_hits=args.hits, use_ngrams=args.phrase)
    except (OSError, ValueError) as exc:
        ap.exit(1, f"{exc}\n")
    print(f"Loaded index metadata for {len(engine.docs):,} pages in "
          f"{time.perf_counter() - start:.2f} s. Ctrl-D to quit.")

    while True:
        try:
            q = input("\nquery> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        start = time.perf_counter()
        try:
            response = engine.search_response(q, args.k, allow_partial=args.partial,
                                              exact_phrase=args.phrase)
        except ValueError as exc:
            print(exc)
            continue
        results = response.results
        elapsed = (time.perf_counter() - start) * 1000
        if response.partial:
            print("No page has every term; showing partial matches.")
        if not results:
            print("No results.")
        for i, r in enumerate(results, 1):
            print(f"{i}. {r.url}")
            if r.title:
                print(f"   {r.title[:80]}")
        print(f"({len(results)} results in {elapsed:.1f} ms)")

    engine.close()
