"""Serve the existing search index in a browser on the local machine."""
import argparse
import json
import os
import sys
from functools import partial
from html import escape
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from threading import Lock
from time import perf_counter
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.config import DATA_DIR, INDEX_DIR
from search_engine.search import SearchEngine
from search_engine.storage import SOURCES_FILE
from search_engine.summaries import local_summarizer, summarize_page


class SearchServer(ThreadingHTTPServer):
    """One thread per connection, so an idle or slow one can't block the rest."""
    request_queue_size = 64     # the default of 5 resets connections under a burst


class SearchPage(BaseHTTPRequestHandler):
    # Drop connections that go quiet, such as a browser's unused preconnect.
    timeout = 10

    def origin(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if host in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return f"http://{host}"
        return None

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path != "/":
            self.send_error(404)
            return
        params = parse_qs(request.query, keep_blank_values=True)
        self.send_page(params)

    def do_POST(self):
        if self.path != "/summarize":
            self.send_error(404)
            return
        origin = self.origin()
        if not origin or self.headers.get("Origin") != origin:
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 32_768:
                raise ValueError("Invalid request size")
            params = parse_qs(self.rfile.read(size).decode("utf-8"), keep_blank_values=True)
        except ValueError:
            self.send_error(400)
            return
        self.send_page(params, params.get("url", [""])[0])

    def send_page(self, params, summary_url=None):
        query = params.get("q", [""])[0].strip()
        partial = params.get("partial") == ["1"]
        phrase = params.get("phrase") == ["1"]
        status = ""
        results_html = []
        if query:
            start = perf_counter()
            try:
                # Searches share open index files, so only one may seek and read
                # at a time. Summaries run outside the lock and don't block them.
                with self.server.search_lock:
                    response = self.server.engine.search_response(
                        query, allow_partial=partial, exact_phrase=phrase)
            except ValueError as exc:
                status = str(exc)
            else:
                elapsed = (perf_counter() - start) * 1000
                if response.partial:
                    status = "No page has every term. Showing partial matches. "
                count = len(response.results)
                if count:
                    status += f"{count} {'result' if count == 1 else 'results'} in {elapsed:.1f} ms"
                else:
                    status += "No results."
                for result in response.results:
                    summary = self.get_summary(result.url) if summary_url == result.url else ""
                    results_html.append(self.result_html(result, query, partial, phrase, summary))
        body = self.server.template.substitute(
            query=escape(query), partial="checked" if partial else "",
            phrase="checked" if phrase else "",
            status=escape(status), results="".join(results_html),
        ).encode("utf-8", errors="replace")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; "
                         "form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def get_summary(self, url):
        source = self.server.sources.get(url)
        if source is None:
            return "Summary unavailable for this result."
        try:
            return self.server.summarize(self.server.data_dir, source)
        except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
            # Say why in the server's terminal. Only the HTTP status is printed,
            # because an API error body can echo part of the key.
            reason = f"HTTP {exc.code} from OpenAI" if isinstance(exc, HTTPError) else str(exc)
            if "Bearer" in reason:      # a malformed key is quoted in this error
                reason = "OPENAI_API_KEY contains invalid characters"
            print(f"Summary failed: {reason}", file=sys.stderr)
            return "Summary unavailable. Check the server terminal for details."

    def result_html(self, result, query, partial, phrase, summary):
        url = escape(result.url)
        title = escape(result.title or result.url)
        if result.url.startswith(("http://", "https://")):
            title = f'<a href="{url}" rel="noreferrer">{title}</a>'
        summary_html = ""
        if summary:
            summary_html = f'<p class="summary" role="status">{escape(summary)}</p>'
        elif result.url in self.server.sources:
            partial_field = '<input type="hidden" name="partial" value="1">' if partial else ""
            phrase_field = '<input type="hidden" name="phrase" value="1">' if phrase else ""
            summary_html = (
                '<form class="summary" method="post" action="/summarize">'
                f'<input type="hidden" name="q" value="{escape(query)}">'
                f'<input type="hidden" name="url" value="{url}">{partial_field}{phrase_field}'
                '<button type="submit">Summarize page excerpt</button></form>'
            )
        return f'<li><h2>{title}</h2><p class="url">{url}</p>{summary_html}</li>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--hits", action="store_true", help="use HITS scores in ranking")
    parser.add_argument("--local-model", metavar="MODEL", help="use a local Ollama model for summaries")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    template = Template(Path(__file__).with_suffix(".html").read_text(encoding="utf-8"))
    try:
        with SearchEngine(args.index_dir, use_hits=args.hits, use_ngrams=True) as engine, \
             SearchServer(("127.0.0.1", args.port), SearchPage) as server:
            server.engine = engine
            server.search_lock = Lock()
            server.template = template
            server.data_dir = args.data_dir
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()
            model = args.local_model or os.environ.get("OPENAI_SUMMARY_MODEL") or "gpt-4.1-mini"
            source_file = args.index_dir / SOURCES_FILE
            server.sources = {}
            if (args.local_model or api_key) and source_file.is_file():
                if args.local_model:
                    server.summarize = local_summarizer(model)
                else:
                    server.summarize = partial(summarize_page, api_key=api_key, model=model)
                with source_file.open(encoding="utf-8") as sources:
                    server.sources = {
                        doc["url"]: json.loads(line)
                        for doc, line in zip(engine.docs, sources, strict=True)
                    }
                backend = "Ollama" if args.local_model else "OpenAI"
                print(f"Summaries: on ({backend}, {model})")
            elif not args.local_model and not api_key:
                print("Summaries: off (use --local-model or set OPENAI_API_KEY)")
            else:
                print("Summaries: off (rebuild the index with --summaries)")
            print(f"Search: http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
