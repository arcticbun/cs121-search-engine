import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.indexer import DOCS_FILE, INDEX_FILE, LOOKUP_FILE, build_index  # noqa: E402

PAGES = [
    ("http://a.com/1#frag", "<html><head><title>Machine Learning</title></head><body>machine learning is fun</body></html>"),
    ("http://a.com/2", "<p>learning to cook <b>pasta</b></p>"),
    ("http://a.com/3", "<p>pasta pasta pasta"),            # broken HTML
    ("http://a.com/4", "no html at all, just machine text"),
]


def _build(tmp_path):
    data = tmp_path / "data" / "site"
    data.mkdir(parents=True)
    for i, (url, html) in enumerate(PAGES):
        (data / f"{i}.json").write_text(json.dumps({"url": url, "content": html, "encoding": "utf-8"}))
    index_dir = tmp_path / "index"
    stats = build_index(tmp_path / "data", index_dir, docs_per_partial=1, workers=1)
    return index_dir, stats


def _postings(index_dir, term):
    from tests.index_helpers import read_postings
    return read_postings(index_dir, term)


def test_stats_and_partials(tmp_path):
    index_dir, stats = _build(tmp_path)
    assert stats["num_documents"] == 4
    assert stats["num_partial_indexes"] == 4          # one flush per doc
    assert not (index_dir / "partial").exists()       # cleaned up after merge


def test_postings_merge_across_partials(tmp_path):
    index_dir, _ = _build(tmp_path)
    df, postings = _postings(index_dir, "machin")
    assert df == 2
    assert [p[0] for p in postings] == ["0", "3"]     # doc_id order preserved


def test_title_and_bold_boost(tmp_path):
    index_dir, _ = _build(tmp_path)
    _, postings = _postings(index_dir, "learn")
    doc0 = next(p for p in postings if p[0] == "0")
    doc_id, tf, wtf, tags, tfidf, positions = doc0
    assert tf == "2"                     # title + body
    assert float(wtf) > float(tf)        # title boost applied
    assert int(tags) & 1                 # title bit set
    assert positions == "1;3"

    _, pasta = _postings(index_dir, "pasta")
    by_doc = {p[0]: p for p in pasta}
    assert int(by_doc["1"][3]) != 0      # bold
    assert by_doc["2"][1] == "3"         # tf in broken-HTML doc


def test_docs_metadata(tmp_path):
    index_dir, _ = _build(tmp_path)
    docs = json.loads((index_dir / DOCS_FILE).read_text())
    assert docs[0]["url"] == "http://a.com/1"         # fragment stripped
    assert docs[0]["title"] == "Machine Learning"
    assert all(d["norm"] > 0 for d in docs)


def test_directory_walk_preserves_document_id_order(tmp_path):
    from search_engine.indexer import _document_paths

    for name in ("a-z.json", "a/z.json", "a/b/1.json", "a/b.json", "other.txt"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    assert list(_document_paths(tmp_path)) == sorted(tmp_path.rglob("*.json"))


def test_merge_keeps_positions_when_combining_anchor_partials(tmp_path):
    from search_engine.indexer import merge_partials

    lines = ["word\t1,3,3,0,0;1;7\n", "word\t0,0,1.5,64,|1,0,3,64,\n",
             "word\t0,0,1.5,64,|2,0,1.5,64,\n"]
    partials = []
    for i, line in enumerate(lines):
        path = tmp_path / f"partial_{i}.txt"
        path.write_text(line)
        partials.append(path)
    merge_partials(partials, tmp_path, 4, first_anchor_partial=1)
    _, rows = _postings(tmp_path, "word")
    assert [(int(d), int(tf), float(wtf), int(tags), positions)
            for d, tf, wtf, tags, _, positions in rows] == [
        (0, 0, 3.0, 64, ""), (1, 3, 6.0, 64, "0;1;7"), (2, 0, 1.5, 64, ""),
    ]
