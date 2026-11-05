"""HTML/JSON document parsing. Must tolerate broken or missing HTML."""
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urldefrag

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from .config import IMPORTANT_TAGS

# Some crawled pages are XML (feeds, sitemaps); parsing them as HTML is fine for us.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


@dataclass
class ParsedDoc:
    url: str
    text: str                                              # all visible text
    important: dict[str, str] = field(default_factory=dict)  # tag -> text in that tag


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8", errors="replace") as f:
        return json.load(f)


def parse_document(path: Path) -> ParsedDoc:
    """Read one corpus JSON file and extract body text + important-tag text."""
    raw = load_json(path)
    url, _ = urldefrag(raw.get("url", ""))      # drop #fragment per spec
    soup = BeautifulSoup(raw.get("content", ""), "lxml")

    for junk in soup(["script", "style", "noscript"]):
        junk.decompose()

    important = {}
    for tag in IMPORTANT_TAGS:
        chunks = [el.get_text(" ", strip=True) for el in soup.find_all(tag)]
        if chunks:
            important[tag] = " ".join(chunks)

    return ParsedDoc(url=url, text=soup.get_text(" ", strip=True), important=important)
