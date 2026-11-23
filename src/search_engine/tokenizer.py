"""Tokenization + stemming. Used identically by the indexer and the query side."""
import re
from functools import lru_cache

from nltk.stem import PorterStemmer

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")   # spec: all alphanumeric sequences
_stemmer = PorterStemmer()


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens (no stopword removal)."""
    return [match.group().lower() for match in _TOKEN_RE.finditer(text)]


@lru_cache(maxsize=20_000)  # bounded cache for common words; large pages must still fit
def stem(token: str) -> str:
    return _stemmer.stem(token)


def tokenize_and_stem(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text)]


def iter_stems(text: str):
    """Yield stems without allocating a token list or lowercasing a whole page."""
    for match in _TOKEN_RE.finditer(text):
        yield stem(match.group().lower())
