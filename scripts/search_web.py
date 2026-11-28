"""Serve the existing search index in a browser on the local machine."""
import argparse
import sys
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from string import Template
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from search_engine.config import INDEX_DIR
from search_engine.search import SearchEngine


class SearchPage(BaseHTTPRequestHandler):
    def do_GET(self):
        request = urlsplit(self.path)
        if request.path != "/":
            self.send_error(404)
            return
        params = parse_qs(request.query, keep_blank_values=True)
        query = params.get("q", [""])[0].strip()
        partial = params.get("partial") == ["1"]
        self.send_page(query, partial)

    def send_page(self, query, partial):
        status = ""
        results_html = []
        if query:
            start = perf_counter()
            response = self.server.engine.search_response(query, allow_partial=partial)
            elapsed = (perf_counter() - start) * 1000
            if response.partial:
                status = "No page has every term. Showing partial matches. "
            count = len(response.results)
            if count:
                status += f"{count} {'result' if count == 1 else 'results'} in {elapsed:.1f} ms"
            else:
                status += "No results."
            for result in response.results:
                results_html.append(self.result_html(result))
        body = self.server.template.substitute(
            query=escape(query), partial="checked" if partial else "",
            status=escape(status), results="".join(results_html),
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; "
                         "form-action 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def result_html(self, result):
        url = escape(result.url)
        title = escape(result.title or result.url)
        if result.url.startswith(("http://", "https://")):
            title = f'<a href="{url}" rel="noreferrer">{title}</a>'
        return f'<li><h2>{title}</h2><p class="url">{url}</p></li>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    template = Template(Path(__file__).with_suffix(".html").read_text(encoding="utf-8"))
    try:
        with SearchEngine(args.index_dir) as engine, HTTPServer(("127.0.0.1", args.port), SearchPage) as server:
            server.engine = engine
            server.template = template
            print(f"Search: http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
