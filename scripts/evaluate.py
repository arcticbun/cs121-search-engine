"""Measure the TEST.txt query suite, with a fresh search process per query.

Usage: python scripts/evaluate.py [--index-dir index] [--output results.json]
Startup is reported separately. The first query has no application warm-up;
the operating system's disk cache is not cleared. Timing includes retrieval,
ranking and construction of results, but not terminal rendering.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from search_engine.config import INDEX_DIR
from search_engine.search import SearchEngine
from search_engine.storage import INDEX_FILE, POSITIONS_FILE, LOOKUP_FILE, DOCS_FILE, FORMAT_FILE

# Same 24 queries and modes as TEST.txt; the two zero-match cases opt in to
# labeled partial matches. All other queries retain strict AND semantics.
QUERIES = [
    ("0 1 2 3 4 5 6 7 8 9 the of and to a in", False),
    ("1 2", False), ("the of and to a in", False), ("the", False), ("a", False),
    ("cristina lopes", False), ("machine learning", False), ("ACM", False),
    ("master of software engineering", False), ("information retrieval", False),
    ("computer science", False), ("artificial intelligence", False),
    ("software engineering", False), ("data mining", False), ("computer vision", False),
    ("graduate admissions", False), ("undergraduate research", False),
    ("David Eppstein", False), ("Michael Franz", False), ("security", False),
    ("machine learnign", True), ("informatics nonexistentwordzz", True),
    ("graph algorithms", False), ("database systems", False),
]


def measure(index, query, partial, repeats):
    start = time.perf_counter()
    with SearchEngine(index) as engine:
        startup_ms = (time.perf_counter() - start) * 1000
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            response = engine.search_response(query, allow_partial=partial)
            times.append((time.perf_counter() - start) * 1000)
        # Check the opt-in fallback never changes the strict API's empty result.
        if response.partial:
            assert partial and not engine.search(query)
        results = [vars(result) for result in response.results]
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    except ImportError:
        peak_bytes = None
    return {"query": query, "partial": response.partial, "times_ms": times,
            "startup_ms": startup_ms, "peak_rss_bytes": peak_bytes, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--query", help=argparse.SUPPRESS)
    parser.add_argument("--partial", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.query is not None:
        print(json.dumps(measure(args.index_dir, args.query, args.partial, args.repeats)))
        return
    records = []
    for query, partial in QUERIES:
        command = [sys.executable, str(Path(__file__).resolve()), "--index-dir",
                   str(args.index_dir), "--query", query, "--repeats", str(args.repeats)]
        if partial:
            command.append("--partial")
        record = json.loads(subprocess.check_output(command, text=True))
        records.append(record)
        print(f"{record['times_ms'][0]:7.1f} ms first / "
              f"{max(record['times_ms']):7.1f} ms max  {query}", flush=True)
    size = sum((args.index_dir / name).stat().st_size for name in
               (INDEX_FILE, POSITIONS_FILE, LOOKUP_FILE, DOCS_FILE, FORMAT_FILE))
    worst_ms = max(max(r["times_ms"]) for r in records)
    peaks = [r["peak_rss_bytes"] for r in records if r["peak_rss_bytes"] is not None]
    report = {"queries": records, "index_bytes": size, "worst_ms": worst_ms,
              "peak_rss_bytes": max(peaks) if peaks else None}
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Worst query: {worst_ms:.1f} ms; index: {size / 1024**2:.1f} MiB")
    if peaks:
        print(f"Peak search RSS: {max(peaks) / 1024**2:.1f} MiB")
    else:
        print("Peak RSS unavailable on this platform; measure memory separately.")
    if worst_ms > 300 or (peaks and max(peaks) >= size):
        raise SystemExit("FAIL: query latency or search memory exceeds the requirement")


if __name__ == "__main__":
    main()
