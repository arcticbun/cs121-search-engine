"""Check source alignment and the summary request without external calls."""
import json
import sys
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


def test_excerpt_is_bounded_and_stays_inside_the_corpus(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    page = json.dumps({"content": "<p>" + "test text " * 2000 + "</p>"})
    (corpus / "page.json").write_text(page)
    (tmp_path / "outside.json").write_text(page)
    excerpt = summaries._page_excerpt(corpus, "page.json")
    assert excerpt.startswith("test text ") and "<p>" not in excerpt
    assert len(excerpt) <= summaries.EXCERPT_CHARS
    with pytest.raises(ValueError, match="outside"):
        summaries._page_excerpt(corpus, "../outside.json")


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


def test_local_summary_input_fits_context(tmp_path, monkeypatch):
    """Dense pages used to overflow the local model's context and fail."""
    langchain = pytest.importorskip("langchain_ollama")
    text = "".join(str(i % 10) for i in range(15_000))
    (tmp_path / "page.json").write_text(json.dumps({"content": f"<p>{text}</p>"}))
    calls = []

    def fake_model(**settings):
        def invoke(messages):
            calls.append((settings, dict(messages)))
            return SimpleNamespace(content="Local summary.")

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(langchain, "ChatOllama", fake_model)
    summaries.local_summarizer("gemma3:4b")(tmp_path, "page.json")
    [(settings, messages)] = calls
    assert messages["human"] == text[:6_000]
    assert settings["num_ctx"] == 8_192
    # Even at one token per character, the prompt and the reply must fit.
    assert len(messages["system"]) + len(messages["human"]) + settings["num_predict"] < settings["num_ctx"]
    assert "Output only the summary" in messages["system"]
