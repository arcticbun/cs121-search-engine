"""Batched merging, revision/duplicate interaction, and the threaded web server."""
import json
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine import indexer
from search_engine.indexer import build_index, merge_partials
from search_engine.search import SearchEngine
from search_engine.storage import DOCS_FILE, INDEX_FILE, LOOKUP_FILE, POSITIONS_FILE

ROOT = Path(__file__).resolve().parents[1]
WORDS = " ".join(f"word{i}" for i in range(200))


def build(tmp_path, pages, **kwargs):
    data = tmp_path / "data"
    data.mkdir()
    for i, (url, html) in enumerate(pages):
        (data / f"{i:03}.json").write_text(json.dumps({"url": url, "content": html}))
    index = tmp_path / "index"
    stats = build_index(data, index, **kwargs)
    return index, stats, [d["url"] for d in json.loads((index / DOCS_FILE).read_text())]


def test_batched_merge_matches_single_merge(tmp_path, monkeypatch):
    pages = [(f"https://a.test/{i}", f"common word{i} <a href='/{(i + 1) % 11}'>link{i % 3}</a>")
             for i in range(11)]
    data = [(1000, "single"), (2, "batched")]
    outputs = []
    monkeypatch.setattr(indexer, "ANCHOR_POSTINGS_PER_PARTIAL", 2)
    for fan_in, name in data:
        monkeypatch.setattr(indexer, "MERGE_FAN_IN", fan_in)
        work = tmp_path / name
        work.mkdir()
        index, stats, _ = build(work, pages, docs_per_partial=1, near_duplicate_bits=-1)
        assert stats["num_partial_indexes"] == 11 and stats["num_anchor_partial_indexes"] > 2
        outputs.append([(index / f).read_bytes()
                        for f in (INDEX_FILE, POSITIONS_FILE, LOOKUP_FILE, DOCS_FILE)])
        assert not [p for p in index.iterdir() if p.is_dir()]    # temporary files removed
    assert outputs[0] == outputs[1]


def test_merge_works_with_low_open_file_limit(tmp_path):
    resource = pytest.importorskip("resource")
    paths = []
    for i in range(300):
        path = tmp_path / f"partial_{i:03}.txt"
        path.write_text(f"term\t{i},1,1,0,0\n")
        paths.append(path)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, hard))
    try:
        _, num_terms = merge_partials(paths, tmp_path, 400)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert num_terms == 1
    assert (tmp_path / LOOKUP_FILE).read_text().split("\t")[2] == "300"
    assert all(p.exists() for p in paths)


def test_exact_duplicate_replaces_revision_url(tmp_path):
    index, stats, urls = build(tmp_path, [
        ("https://a.test/start?rev=123", "alpha beta"),
        ("https://a.test/start", "alpha beta"),
        ("https://a.test/other?rev=9", "alpha beta"),
    ])
    assert urls == ["https://a.test/start"]
    assert stats["duplicates_skipped"]["exact"] == 2
    skipped = (index / "skipped.tsv").read_text()
    assert "https://a.test/start?rev=123\texact_duplicate\thttps://a.test/start\n" in skipped


def test_unrelated_blank_pages_are_not_merged(tmp_path):
    """Blank pages used to share one document, which pooled the links to all of them."""
    index, stats, urls = build(tmp_path, [
        ("https://a.test/x?rev=1", ""),
        ("https://a.test/chen", "<html></html>"),
        ("https://a.test/lopes", ""),
        ("http://www.a.test/lopes/", ""),       # same URL: still a duplicate
        ("https://a.test/hub", "staff <a href='/chen'>chen</a> <a href='/lopes'>lopes</a>"),
    ])
    assert urls == ["https://a.test/x?rev=1", "https://a.test/chen",
                    "https://a.test/lopes", "https://a.test/hub"]
    assert stats["duplicates_skipped"] == {"url": 1, "exact": 0, "near": 0}
    with SearchEngine(index) as engine:
        for name in ("chen", "lopes"):
            found = {result.url for result in engine.search(name)}
            assert found == {f"https://a.test/{name}", "https://a.test/hub"}
        ranks = {doc["url"]: doc["pr"] for doc in engine.docs}
    assert ranks["https://a.test/x?rev=1"] < ranks["https://a.test/chen"]


def test_current_page_is_not_dropped_for_a_similar_revision(tmp_path):
    _, stats, urls = build(tmp_path, [
        ("https://a.test/p?rev=1", WORDS),
        ("https://a.test/p", WORDS + " extra"),         # kept: only a revision is similar
        ("https://a.test/copy", WORDS + " another"),    # dropped: duplicates the current page
        ("https://a.test/p?rev=2", WORDS + " third"),   # dropped: revisions still deduplicate
    ], near_duplicate_bits=8)
    assert urls == ["https://a.test/p?rev=1", "https://a.test/p"]
    assert stats["duplicates_skipped"]["near"] == 2


def test_web_server_survives_idle_connections_and_parallel_searches(tmp_path):
    index, _, _ = build(tmp_path, [(f"https://a.test/{i}", f"alpha beta only{i}") for i in range(40)],
                        near_duplicate_bits=-1)
    server = subprocess.Popen([sys.executable, str(ROOT / "scripts/search_web.py"), "--index-dir",
                               str(index), "--port", "0"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True)
    try:
        url = next(line.split()[1] for line in server.stdout if line.startswith("Search:"))

        def page(i):
            return urlopen(f"{url}/?q=only{i}+alpha", timeout=5).read().decode()

        with socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1]))):
            with ThreadPoolExecutor(8) as pool:
                for i, html in enumerate(pool.map(page, range(40))):
                    assert "1 result in" in html and f"https://a.test/{i}</p>" in html
    finally:
        server.kill()
        server.communicate()
