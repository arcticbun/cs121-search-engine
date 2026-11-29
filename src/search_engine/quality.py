"""URL rules shared by duplicate removal (indexing) and ranking (search)."""
from urllib.parse import parse_qs, urlsplit


def is_revision_url(url: str) -> bool:
    """True for archived wiki revisions and edit/history views of a page."""
    parsed = urlsplit(url)
    params = parse_qs(parsed.query)
    wiki_revision = "/wiki/" in parsed.path and bool(params.get("version"))
    actions = params.get("do", []) + params.get("action", [])
    return bool(params.get("rev")) or wiki_revision or any(
        action in {"edit", "revisions", "diff", "history"} for action in actions)
