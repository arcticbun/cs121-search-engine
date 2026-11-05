"""Tokenization + stemming. Used identically by the indexer and the query side."""
import re
from functools import lru_cache

from nltk.stem import PorterStemmer

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")   # spec: all alphanumeric sequences
_stemmer = PorterStemmer()


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens (no stopword removal)."""
    return _TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=500_000)  # same words repeat constantly; caching saves most stemming time
def stem(token: str) -> str:
    return _stemmer.stem(token)


def tokenize_and_stem(text: str) -> list[str]:
    return [stem(t) for t in tokenize(text)]
