"""Large pages must retain their text, fields and positions without a full DOM."""
import json
import hashlib
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.parser import parse_document, _parse_large_document
from search_engine.indexer import process_document, _text_hash
from search_engine.simhash import compute_simhash_64, compute_simhash_counts
from search_engine.tokenizer import iter_stems, tokenize_and_stem


@pytest.mark.parametrize("html", [
    '<title>A &amp; B</title><h1>One <strong>bold</strong> heading</h1>'
    '<a href="/next#part">Go <b>there</b></a><a href="#here">Local</a>',
    '<p>before<script>hidden</script><style>hidden</style>'
    '<noscript>hidden</noscript>after<!-- boundary -->end</p>',
    '<h2>Broken heading</h2><p>A <strong>missing closing tag',
    '<p>' + 'a' * 65530 + '&amp;café</p><a href="/b">B</a>',
])
def test_streaming_parser_matches_small_page_parser(tmp_path, html):
    path = tmp_path / "page.json"
    path.write_text(json.dumps({"url": "https://example.test/start", "content": html}))
    assert _parse_large_document("https://example.test/start", html) == parse_document(path)


def test_large_plaintext_retains_end_and_positions(tmp_path):
    path = tmp_path / "page.json"
    repetitions = 200_001
    path.write_text(json.dumps({"url": "https://example.test/data.txt",
                                "content": "alpha " * repetitions + "lastword"}))
    result = process_document(path)
    assert result[2] == repetitions + 1
    assert result[3]["alpha"][0] == repetitions
    assert result[3]["alpha"][3][-1] == repetitions - 1
    assert list(result[3]["lastword"][3]) == [repetitions]


def test_streaming_stems_and_counted_fingerprint_match():
    text = "Learning LEARNING engineers café İstanbul Kelvin 121 " * 5
    terms = tokenize_and_stem(text)
    assert list(iter_stems(text)) == terms
    assert compute_simhash_counts(Counter(terms).items()) == compute_simhash_64(terms)


def test_chunked_hash_is_identical_for_multibyte_and_invalid_unicode():
    text = ("café " + chr(0x1F600)) * 30_000 + chr(0xD800)
    assert _text_hash(text) == hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()
    assert _text_hash("") == hashlib.md5(b"").hexdigest()


@pytest.mark.parametrize("value", ["line\nbreak", "café", "😀", 'one"two', "one\\two", "\ud800"])
def test_streamed_json_string_at_every_escape_boundary(value):
    from io import StringIO
    from search_engine.parser import _copy_content

    literal = json.dumps(value)[1:]  # opening quote has already been consumed
    suffix = ', "url": "https://example.test/"}'
    for offset in range(len(literal) + 1):
        dest = StringIO()
        length, markup, tail = _copy_content(StringIO(literal[offset:] + suffix),
                                             literal[:offset], dest)
        assert (dest.getvalue(), length, markup, tail) == (value, len(value), False, suffix)


def test_large_html_with_trailing_metadata(tmp_path):
    path = tmp_path / "page.json"
    body = "<script>" + "hidden " * 150_000 + '</script><a href="next">café</a>'
    path.write_text(json.dumps({"content": body, "url": "https://example.test/start#frag"}))
    doc = parse_document(path)
    assert doc == _parse_large_document("https://example.test/start", body)
    assert doc.links == [("https://example.test/next", "café")]


def test_invalid_large_json_is_rejected(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"content":"' + 'x' * 1_000_001 + r'\u12"}')
    with pytest.raises(ValueError):
        parse_document(path)


@pytest.mark.parametrize("fields", [
    '{"extra":{"content":"nested"},"content":"winning text"}',
    '{"content":"earlier text","content":"winning text"}',
])
def test_large_record_uses_top_level_last_content(tmp_path, fields):
    path = tmp_path / "fields.json"
    path.write_text(fields[:-1] + ', "padding":"' + 'x' * 1_000_000 + '"}')
    assert parse_document(path).text == "winning text"


def test_multiline_plaintext_matches_materialized_text(tmp_path):
    path = tmp_path / "fields.json"
    body = (" \n" * 500_000) + "\talpha &amp; &#98;eta\r\n\n  café\u2002\n"
    path.write_text(json.dumps({"content": body, "url": "https://example.test/list"}))
    materialized = parse_document(path).text
    indexed = process_document(path)
    assert indexed[4] == _text_hash(materialized)
    expected = list(iter_stems(materialized))
    assert indexed[2] == len(expected)
    for term in expected:
        assert list(indexed[3][term][3]) == [i for i, value in enumerate(expected) if value == term]


def test_large_plaintext_soft_404(tmp_path):
    path = tmp_path / "missing.json"
    path.write_text(json.dumps({"content": "\n" * 1_000_001 + "page not found"}))
    assert process_document(path)[-1]
