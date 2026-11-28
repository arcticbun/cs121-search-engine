"""Check source alignment and the summary request without external calls."""
import json
from io import BytesIO

import pytest

from search_engine import summaries
from search_engine.indexer import build_index
from search_engine.storage import SOURCES_FILE


def test_summary_sources_follow_retained_document_ids(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, url, text in (
        ("a.json", "https://example.test/a", "alpha"),
        ("b.json", "https://example.test/duplicate", "alpha"),
        ("c.json", "https://example.test/c", "beta"),
    ):
        (corpus / name).write_text(json.dumps({"url": url, "content": text}), encoding="utf-8")
    index = tmp_path / "index"
    build_index(corpus, index, near_duplicate_bits=-1, with_sources=True)
    source_file = index / SOURCES_FILE
    assert [json.loads(line) for line in source_file.read_text().splitlines()] == ["a.json", "c.json"]
    build_index(corpus, index, near_duplicate_bits=-1)
    assert not source_file.exists()


def test_summary_uses_bounded_page_content(tmp_path, monkeypatch):
    path = tmp_path / "page.json"
    path.write_text(json.dumps({"content": "<p>" + "test text " * 2000 + "</p>"}))

    def fake_open(request, timeout):
        payload = json.loads(request.data)
        assert request.full_url == "https://api.openai.com/v1/responses"
        assert len(payload["input"]) <= summaries.EXCERPT_CHARS
        assert payload["input"].startswith("test text ") and "<p>" not in payload["input"]
        assert payload["store"] is False
        return BytesIO(json.dumps({"output": [{"type": "message", "content": [
            {"type": "output_text", "text": "Example summary."}]}]}).encode())

    monkeypatch.setattr(summaries, "urlopen", fake_open)
    assert summaries.summarize_page(tmp_path, "page.json", "test-key", "test-model") == "Example summary."
    with pytest.raises(ValueError, match="outside"):
        summaries.summarize_page(tmp_path, "../page.json", "test-key", "test-model")
