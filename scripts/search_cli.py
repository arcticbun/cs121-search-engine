"""Entry point: python scripts/search_cli.py — interactive console search."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.search import search  # noqa: E402

if __name__ == "__main__":
    while True:
        try:
            q = input("\nquery> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        start = time.perf_counter()
        results = search(q)
        elapsed = (time.perf_counter() - start) * 1000
        for i, url in enumerate(results, 1):
            print(f"{i}. {url}")
        print(f"({elapsed:.1f} ms)")
