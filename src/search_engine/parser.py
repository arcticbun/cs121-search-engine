"""HTML/JSON document parsing. Must tolerate broken or missing HTML."""
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning, XMLParsedAsHTMLWarning

from .config import IMPORTANT_TAGS

# Some crawled pages are XML (feeds, sitemaps); parsing them as HTML is fine for us.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
# Some pages' entire content is just a URL or file name; that's still valid text.
warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)


@dataclass
class ParsedDoc:
    url: str
    text: str                                              # all visible text
    important: dict[str, str] = field(default_factory=dict)  # tag -> text in that tag
    links: list[tuple[str, str]] = field(default_factory=list)  # (absolute URL, anchor text)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8", errors="replace") as f:
        return json.load(f)


def url_key(url: str) -> str:
    """Normalize a URL so different spellings of the same page compare equal.

    Drops the scheme (http vs https), a leading "www.", the default port, the
    fragment, and a trailing slash, and lowercases the host. Used to match
    link targets against the URLs of pages in the corpus.
    """
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/")
    key = host + path
    if parts.query:
        key += "?" + parts.query
    return key


def _extract_links(soup: BeautifulSoup, base_url: str) -> list[tuple[str, str]]:
    """Return (absolute URL without fragment, anchor text) for each http(s) link."""
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "mailto:", "javascript:", "tel:")):
            continue
        try:
            target, _ = urldefrag(urljoin(base_url, href))
        except ValueError:          # malformed URLs, e.g. broken IPv6 hosts
            continue
        if target.startswith(("http://", "https://")):
            links.append((target, a.get_text(" ", strip=True)))
    return links


def parse_document(path: Path) -> ParsedDoc:
    """Read one corpus JSON file and extract body text, important-tag text, and links."""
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

    return ParsedDoc(
        url=url,
        text=soup.get_text(" ", strip=True),
        important=important,
        links=_extract_links(soup, url),
    )
