"""End-to-end tests on a tiny corpus: duplicates, anchor text, PageRank, search."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.indexer import (  # noqa: E402
    ANCHOR_BIT, DOCS_FILE, INDEX_FILE, LOOKUP_FILE, build_index, is_error_page,
)
from search_engine.search import SearchEngine, _phrase_found, _proximity  # noqa: E402

FILLER = " ".join(f"filler{i}" for i in range(200))

PAGES = [
    # 0: hub page linked to by everyone; "lopes" appears only in anchor text.
    ("https://www.ics.uci.edu/", "<title>ICS home</title><p>welcome to the school</p>"),
    # 1: exact phrase "machine learning"
    ("https://a.ics.uci.edu/ml", "<p>we study machine learning every day</p>"
     '<a href="https://ics.uci.edu">home</a> <a href="/~lopes/">Cristina Lopes</a>'),
    # 2: both words, far apart
    ("https://a.ics.uci.edu/far", f"<p>machine {FILLER} learning</p>"
     '<a href="http://www.ics.uci.edu/">home</a>'),
    # 3: Cristina Lopes' page (target of the anchor link from page 1)
    ("https://a.ics.uci.edu/~lopes", "<p>research on software</p>"
     '<a href="https://ics.uci.edu/">home</a>'),
    # 4: exact duplicate of page 1's text under another URL
    ("https://b.ics.uci.edu/ml-copy", "<p>we study machine learning every day</p>"
     '<a href="https://ics.uci.edu">home</a> <a href="/~lopes/">Cristina Lopes</a>'),
    # 5: same URL as page 3 apart from scheme / trailing slash
    ("http://a.ics.uci.edu/~lopes/", "<p>some other text entirely</p>"),
    # 6: near duplicate of page 2 (one word changed among ~200)
    ("https://c.ics.uci.edu/far2", f"<p>machine {FILLER} learning extra</p>"),
    # 7: "soft 404" error page that mentions the query words
    ("https://archive.ics.uci.edu/ml/datasets/bogus",
     "<title>UCI Machine Learning Repository: Data Set</title>"
     '<p>machine learning: the dataset "bogus" does not appear to exist</p>'),
]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("corpus")
    data = tmp / "data" / "site"
    data.mkdir(parents=True)
    for i, (url, html) in enumerate(PAGES):
        (data / f"{i}.json").write_text(json.dumps({"url": url, "content": html, "encoding": "utf-8"}))
    index_dir = tmp / "index"
    stats = build_index(tmp / "data", index_dir, docs_per_partial=2, workers=1)
    return index_dir, stats


def _postings(index_dir, term):
    lookup = json.loads((index_dir / LOOKUP_FILE).read_text())
    with open(index_dir / INDEX_FILE, "rb") as f:
        f.seek(lookup[term])
        _, df, _, postings = f.readline().decode().rstrip("\n").split("\t")
    return {int(p.split(",")[0]): p.split(",") for p in postings.split("|")}


def test_duplicates_skipped(built):
    index_dir, stats = built
    assert stats["num_documents"] == 4
    assert stats["duplicates_skipped"] == {"url": 1, "exact": 1, "near": 1}
    assert stats["error_pages_skipped"] == 1
    urls = [d["url"] for d in json.loads((index_dir / DOCS_FILE).read_text())]
    assert "https://b.ics.uci.edu/ml-copy" not in urls


def test_anchor_text_indexed_for_target(built):
    index_dir, _ = built
    lopes = _postings(index_dir, "lope")
    # Page 1 shows the link text itself; page 3 gets it only through the link.
    assert list(lopes) == [1, 3]
    assert not int(lopes[1][3]) & ANCHOR_BIT
    doc_id, tf, wtf, tags, tfidf, positions = lopes[3]
    assert tf == "0" and positions == ""            # anchor-only posting
    assert int(tags) & ANCHOR_BIT


def test_pagerank_favors_linked_page(built):
    index_dir, stats = built
    docs = json.loads((index_dir / DOCS_FILE).read_text())
    assert max(range(len(docs)), key=lambda d: docs[d]["pr"]) == 0   # the hub
    assert stats["num_links_in_corpus"] == 4        # 1->0, 1->3, 2->0, 3->0


def test_search_and_phrase_ranking(built):
    index_dir, _ = built
    engine = SearchEngine(index_dir)
    try:
        urls = [r.url for r in engine.search("machine learning", k=5)]
        assert urls == ["https://a.ics.uci.edu/ml", "https://a.ics.uci.edu/far"]
        # The ~lopes page never mentions her name; anchor text makes it findable.
        assert "https://a.ics.uci.edu/~lopes" in [r.url for r in engine.search("cristina lopes")]
        # Strict AND: no page has both terms, or a term isn't indexed -> nothing.
        assert engine.search("machine welcome") == []
        assert engine.search("machine zzzznotaword") == []
        assert engine.search("zzzznotaword") == []
        # Pages with only some of the terms must not leak into AND results.
        # "cristina" is on pages 1 and 3 (3 via anchor text), "machine" on 1 and 2;
        # only page 1 has both.
        assert [r.url for r in engine.search("cristina machine")] == ["https://a.ics.uci.edu/ml"]
    finally:
        engine.close()


def test_position_scores():
    assert _phrase_found([[4, 10], [5]]) == 1.0
    assert _phrase_found([[4], [9]]) == 0.0
    assert _proximity([[1], [2]]) == 1.0
    assert _proximity([[0], [9]]) == pytest.approx(0.2)
    assert _proximity([[1], []]) == 0.0


def test_error_page_detection():
    # Real error pages from the corpus.
    assert is_error_page("error 404 - page not found", "", 230)
    assert is_error_page("Error Occurred While Processing Request", "", 66)
    assert is_error_page("Forbidden", "", 12)
    assert is_error_page("UCI Machine Learning Repository: Data Set",
                         'the dataset "x" does not appear to exist', 50)
    # Real pages that contain error-like words must be kept.
    assert not is_error_page("Forbidden Configurations in Discrete Geometry", "", 1566)
    assert not is_error_page("Arguments of Error Handlers", "", 355)
    assert not is_error_page("X.500 Design Goals", "", 87)
    long_text = "this page could not be found in older notes " * 30
    assert not is_error_page("Lecture notes", long_text, 300)   # long page: keep
