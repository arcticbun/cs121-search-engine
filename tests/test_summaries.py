"""Check source alignment and the summary request without external calls."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode
from urllib.request import Request, urlopen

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


def test_blank_results_have_no_summary_button(tmp_path):
    """A blank page can match through link text, but has nothing to summarize."""
    corpus, index, stubs = (tmp_path / name for name in ("corpus", "index", "stubs"))
    for folder in (corpus, stubs):
        folder.mkdir()
    blank, hub = "https://a.test/blank", "https://a.test/hub"
    for name, url, content in (("a.json", blank, ""),
                               ("b.json", hub, "staff <a href='/blank'>lopes</a>")):
        (corpus / name).write_text(json.dumps({"url": url, "content": content}))
    build_index(corpus, index, near_duplicate_bits=-1, with_sources=True)

    # Stand-ins for the optional packages, so this runs without them or Ollama.
    for module, code in {
        "httpx": "class HTTPError(Exception): pass",
        "ollama": "class ResponseError(Exception): pass",
        "langsmith": "from contextlib import nullcontext\n"
                     "def tracing_context(**settings): return nullcontext()",
        "langchain_ollama": "from types import SimpleNamespace\n"
                            "class ChatOllama:\n"
                            "    def __init__(self, **settings): pass\n"
                            "    def invoke(self, messages): return SimpleNamespace(content='Fake summary.')",
    }.items():
        (stubs / f"{module}.py").write_text(code)

    script = Path(__file__).resolve().parents[1] / "scripts/search_web.py"
    server = subprocess.Popen(
        [sys.executable, str(script), "--index-dir", str(index), "--data-dir", str(corpus),
         "--local-model", "fake", "--port", "0"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        env={**os.environ, "PYTHONPATH": str(stubs)})
    try:
        address = next(line.split()[1] for line in server.stdout if line.startswith("Search:"))

        def summarize(url):
            body = urlencode({"q": "lopes", "url": url}).encode()
            request = Request(f"{address}/summarize", data=body, headers={"Origin": address})
            return urlopen(request, timeout=5).read().decode()

        page = urlopen(f"{address}/?q=lopes", timeout=5).read().decode()
        assert f"{blank}</p>" in page and f"{hub}</p>" in page      # both are results
        assert f'name="url" value="{hub}"' in page
        assert f'name="url" value="{blank}"' not in page
        assert "Fake summary." in summarize(hub)
        # Asking for it directly, without a button, must not reach the model.
        refused = summarize(blank)
        assert "Summary unavailable for this result." in refused and "Fake summary." not in refused
    finally:
        server.kill()
        server.communicate()
