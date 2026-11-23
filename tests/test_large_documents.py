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
