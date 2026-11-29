"""Check source alignment and the summary request without external calls."""
import json
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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


def test_local_summary_passes_visible_text_without_tracing(tmp_path, monkeypatch):
    langchain = pytest.importorskip("langchain_ollama")
    from langsmith import get_tracing_context

    (tmp_path / "page.json").write_text(json.dumps({"content": "<p>Local page text.</p>"}))
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    def fake_model(**settings):
        assert settings["model"] == "gemma3:4b"
        assert settings["base_url"] == "http://127.0.0.1:11434"

        def invoke(messages):
            assert messages[-1] == ("human", "Local page text.")
            assert get_tracing_context()["enabled"] is False
            return SimpleNamespace(content=" Local summary. ")

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(langchain, "ChatOllama", fake_model)
    summarize = summaries.local_summarizer("gemma3:4b")
    assert summarize(tmp_path, "page.json") == "Local summary."
