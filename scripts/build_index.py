"""Entry point: python scripts/build_index.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.indexer import build_index, report_stats  # noqa: E402

if __name__ == "__main__":
    build_index()
    print(report_stats())
