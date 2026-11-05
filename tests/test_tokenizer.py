import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.tokenizer import tokenize, tokenize_and_stem  # noqa: E402


def test_tokenize_alphanumeric():
    assert tokenize("Hello, World! CS-121 rocks") == ["hello", "world", "cs", "121", "rocks"]


def test_stemming():
    assert tokenize_and_stem("learning engineers") == ["learn", "engin"]
