"""Regression tests for disk access, strict matching, and general ranking rules."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.indexer import build_index
from search_engine import ngrams
from search_engine.search import SearchEngine, _quality_factor
from search_engine.storage import DiskLookup, LOOKUP_FILE, INDEX_FILE, POSITIONS_FILE, DOCS_FILE


def make_index(tmp_path, pages, **kwargs):
    data = tmp_path / "data"
    data.mkdir()
    for i, (url, html) in enumerate(pages):
        (data / f"{i:03}.json").write_text(json.dumps({"url": url, "content": html}))
    index = tmp_path / "index"
    build_index(data, index, docs_per_partial=2, workers=1, near_duplicate_bits=-1, **kwargs)
    return index


def test_sparse_lookup_block_boundaries(tmp_path):
    path = tmp_path / LOOKUP_FILE
    path.write_text("".join(f"term{i:04}\t{i * 32}\t1\t0.75\n" for i in range(400)))
    lookup = DiskLookup(path)
    try:
        assert len(lookup.terms) == 4
        for i in range(400):
            assert lookup.get(f"term{i:04}") == (i * 32, 1, 0.75)
        assert lookup.get("aaa") is None
        assert lookup.get("term0127x") is None
        assert lookup.get("zzz") is None
    finally:
        lookup.close()


def test_ngram_retrieval_matches_positions_across_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(ngrams, "MAX_PARTIAL_POSTINGS", 3)
    monkeypatch.setattr(ngrams, "MERGE_FAN_IN", 2)
    pages = [
        ("https://a.test/one", "alpha beta gamma alpha beta gamma"),
        ("https://a.test/two", "alpha extra beta gamma"),
        ("https://a.test/three", "gamma alpha beta"),
        ("https://a.test/four", "alpha alpha beta alpha"),
    ]
    index = make_index(tmp_path, pages, with_ngrams=True)
    expectations = {
        "alpha beta": {pages[0][0], pages[2][0], pages[3][0]},
        "alpha beta gamma": {pages[0][0]},
        "alpha alpha beta": {pages[3][0]},
        "alpha gamma": set(),
        "alpha nonexistent": set(),
    }
    with SearchEngine(index) as fallback, SearchEngine(index, use_ngrams=True) as indexed:
        def unexpected_positions(_):
            pytest.fail("Indexed phrase search read token positions")

        monkeypatch.setattr(indexed, "_positions", unexpected_positions)
        assert indexed.ngram_lookup.get("alpha beta")[1] == 3
        for query, urls in expectations.items():
            response = indexed.search_response(query, allow_partial=True, exact_phrase=True)
            assert response == fallback.search_response(query, exact_phrase=True)
            assert {result.url for result in response.results} == urls
        with pytest.raises(ValueError, match="two or three words"):
            indexed.search_response("alpha", exact_phrase=True)


def test_and_and_labeled_opt_in_fallback(tmp_path):
    index = make_index(tmp_path, [
        ("https://a.test/both", "alpha beta first"),
        ("https://a.test/alpha", "alpha second"),
        ("https://a.test/beta", "beta third"),
        ("https://a.test/gamma", "gamma fourth"),
    ])
    with SearchEngine(index) as engine:
        assert [r.url for r in engine.search("alpha beta")] == ["https://a.test/both"]
        assert engine.search("alpha missingword") == []
        assert engine.search("beta gamma") == []
        assert engine.search("") == []
        assert engine.search("alpha", k=0) == []
        assert engine.search("alpha", k=-1) == []
        assert not engine.search_response("alpha beta", allow_partial=True).partial
        response = engine.search_response("alpha missingword", allow_partial=True)
        assert response.partial and response.results
        assert all("alpha" in r.url or "both" in r.url for r in response.results)
    cli = Path(__file__).resolve().parents[1] / "scripts/search_cli.py"
    run = subprocess.run([sys.executable, str(cli), "--index-dir", str(index), "--partial"],
                         input="alpha missingword\n", text=True, capture_output=True, check=True)
    assert "No page has every term; showing partial matches." in run.stdout


def test_positions_only_read_for_shortlist(tmp_path, monkeypatch):
    pages = [(f"https://a.test/{i}", f"alpha beta unique{i}") for i in range(12)]
    index = make_index(tmp_path, pages)
    monkeypatch.setattr("search_engine.search.RERANK_DEPTH", 3)
    with SearchEngine(index) as engine:
        class CountingReader:
            def __init__(self, file):
                self.file = file
                self.reads = 0

            def seek(self, *args):
                return self.file.seek(*args)

            def read(self, *args):
                self.reads += 1
                return self.file.read(*args)

        counter = CountingReader(engine.positions_file)
        engine.positions_file = counter
        assert engine.search("alpha", k=2)
        assert counter.reads == 0
        assert len(engine.search("alpha beta", k=2)) == 2
        assert counter.reads == 6  # two terms, three shortlisted documents
        assert len(engine.search("alpha beta", k=8)) == 8


def test_quality_rules_do_not_remove_results(tmp_path):
    assert _quality_factor("https://a.test/physics", "Index of Refraction") == 1
    assert _quality_factor("https://a.test/wiki?do=show", "Research") == 1
    assert _quality_factor("https://a.test/wiki?preview=yes", "Research") == 1
    assert _quality_factor("https://a.test/wiki?rev=123", "Research") < 1
    assert _quality_factor("https://a.test/wiki/course?version=3", "Course") < 1
    assert _quality_factor("https://a.test/wiki/course?action=diff", "Course") < 1
    assert _quality_factor("https://a.test/software?version=3", "Software") == 1
    assert _quality_factor("https://a.test/wiki?do=edit", "Research") < 1
    assert _quality_factor("https://a.test/data/", "Index of /data") < 1
    index = make_index(tmp_path, [
        ("https://a.test/current", "<title>Research</title> alpha beta current"),
        ("https://a.test/wiki?rev=123", "<title>Research</title> alpha beta archive"),
        ("https://a.test/data/", "<title>Index of /data</title> alpha beta files"),
    ])
    with SearchEngine(index) as engine:
        results = engine.search("alpha beta")
        assert len(results) == 3
        assert results[0].url == "https://a.test/current"


def test_pivot_reduces_short_page_bias(tmp_path):
    index = make_index(tmp_path, [
        ("https://a.test/tiny", "alpha"),
        ("https://a.test/article", "alpha " * 8 + " ".join(f"context{i}" for i in range(20))),
        ("https://a.test/unrelated", "other material"),
    ])
    with SearchEngine(index) as engine:
        assert engine.search("alpha")[0].url == "https://a.test/article"


def test_old_or_truncated_indexes_fail_clearly(tmp_path):
    with pytest.raises(ValueError, match="rebuild"):
        SearchEngine(tmp_path)
    index = make_index(tmp_path, [("https://a.test/", "alpha beta")])
    (index / POSITIONS_FILE).write_bytes(b"")
    with SearchEngine(index) as engine:
        with pytest.raises(ValueError, match="Truncated positions"):
            engine.search("alpha beta")


def test_worker_count_does_not_change_index(tmp_path):
    index = make_index(tmp_path, [(f"https://a.test/{i}", f"alpha word{i}") for i in range(8)])
    parallel = tmp_path / "parallel"
    cli = Path(__file__).resolve().parents[1] / "scripts/build_index.py"
    subprocess.run([sys.executable, str(cli), "--data-dir", str(tmp_path / "data"),
                    "--index-dir", str(parallel), "--workers", "2", "--docs-per-partial", "2",
                    "--near-dup-bits", "-1"], capture_output=True, text=True, check=True)
    for name in (INDEX_FILE, POSITIONS_FILE, LOOKUP_FILE, DOCS_FILE):
        assert (index / name).read_bytes() == (parallel / name).read_bytes()
    assert not (parallel / "partial").exists()


def test_position_algorithms_against_exhaustive_ranges():
    from itertools import product
    import random
    from search_engine.search import _proximity, _phrase_found

    rng = random.Random(121)
    for _ in range(100):
        points = rng.sample(range(100), 12)
        lists = [sorted(points[:5]), sorted(points[5:7]), sorted(points[7:])]
        span = min(max(values) - min(values) + 1 for values in product(*lists))
        assert _proximity(lists) == pytest.approx(3 / span)
        phrase = any(all(start + i in ps for i, ps in enumerate(lists)) for start in lists[0])
        assert bool(_phrase_found(lists)) == phrase
    assert _phrase_found([[2, 3], [2, 3]]) == 1.0
    assert _phrase_found([[2], [2]]) == 0.0
