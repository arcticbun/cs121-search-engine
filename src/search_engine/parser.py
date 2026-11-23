"""HTML/JSON document parsing. Must tolerate broken or missing HTML."""
import json
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from html.parser import HTMLParser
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
    content = raw.get("content", "")
    if len(content) > 1_000_000:
        return _parse_large_document(url, content)
    soup = BeautifulSoup(content, "lxml")

    for junk in soup(["script", "style", "noscript"]):
        junk.decompose()

    important = {}
    for tag in IMPORTANT_TAGS:
        chunks = [el.get_text(" ", strip=True) for el in soup.find_all(tag)]
        if chunks:
            important[tag] = " ".join(chunks)

    result = ParsedDoc(
        url=url,
        text=soup.get_text(" ", strip=True),
        important=important,
        links=_extract_links(soup, url),
    )
    # BeautifulSoup nodes form cycles; free the tree before processing the page.
    soup.decompose()
    return result


class _TextTarget:
    """Collect text and links from parser events without retaining a DOM tree.

    Consecutive data callbacks belong to one text node; concatenate them before
    trimming so parser chunk boundaries never split words. Tag boundaries
    separate text nodes just as get_text(' ', strip=True) does for small pages.
    """

    def __init__(self, url):
        self.url = url
        self.text = []
        self.pending = []
        self.active = []
        self.important = defaultdict(list)
        self.links = []
        self.ignored = 0

    def _flush(self):
        text = "".join(self.pending).strip()
        self.pending.clear()
        if text and not self.ignored:
            self.text.append(text)
            for _, _, chunks in self.active:
                chunks.append(text)

    def start(self, tag, attributes):
        self._flush()
        if tag in {"script", "style", "noscript"}:
            self.ignored += 1
        if not self.ignored and (tag in IMPORTANT_TAGS or tag == "a"):
            self.active.append((tag, attributes.get("href"), []))

    def data(self, text):
        if not self.ignored:
            self.pending.append(text)

    def end(self, tag):
        self._flush()
        if tag in {"script", "style", "noscript"}:
            self.ignored = max(0, self.ignored - 1)
            return
        if self.ignored:
            return
        # A malformed page can close an outer tag before its nested tags.
        # Finalize those inner fields too, rather than leaving them open.
        matching = next((i for i in range(len(self.active) - 1, -1, -1)
                         if self.active[i][0] == tag), None)
        if matching is None:
            return
        while len(self.active) > matching:
            tag, href, chunks = self.active.pop()
            text = " ".join(chunks)
            if tag in IMPORTANT_TAGS:
                self.important[tag].append(text)
            if tag == "a" and href:
                href = href.strip()
                if not href or href.startswith("#"):
                    continue
                try:
                    target, _ = urldefrag(urljoin(self.url, href))
                except ValueError:
                    continue
                if target.startswith(("http://", "https://")):
                    self.links.append((target, text))

    def comment(self, text):
        self._flush()

    def close(self):
        self._flush()
        # Missing closing tags must not discard heading/anchor text at EOF.
        self.ignored = 0
        while self.active:
            self.end(self.active[-1][0])
        result = ParsedDoc(self.url, " ".join(self.text),
                           {tag: " ".join(chunks) for tag, chunks in self.important.items()}, self.links)
        self.text.clear()
        self.important.clear()
        self.links = []
        return result


class _StreamingHTMLParser(HTMLParser):
    """Forward standard-library parser events; retain no tree or tag dictionary."""

    def __init__(self, target):
        super().__init__(convert_charrefs=True)
        self.target = target

    def handle_starttag(self, tag, attrs):
        self.target.start(tag, dict(attrs))

    def handle_endtag(self, tag):
        self.target.end(tag)

    def handle_data(self, data):
        self.target.data(data)

    def handle_comment(self, data):
        self.target.comment(data)


def _parse_large_document(url: str, content: str) -> ParsedDoc:
    if "<" not in content:
        from html import unescape
        return ParsedDoc(url, unescape(content).strip())
    target = _TextTarget(url)
    parser = _StreamingHTMLParser(target)
    for start in range(0, len(content), 65536):
        parser.feed(content[start:start + 65536])
    parser.close()
    return target.close()
