import functools

import psycopg
from mcp.server.mcpserver import MCPServer

from . import db
from .search import DEFAULT_K, search as run_search

MAX_PAGE_CHARS = 60_000

mcp = MCPServer(
    "pgp-search",
    instructions=(
        "Local search over documentation sites and markdown notes indexed with pgp-search. "
        "Call list_sources to see what is indexed, search to find passages, and read_page "
        "with a result's location to get the full markdown page."
    ),
)


def _errors_as_text(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs) -> str:
        try:
            return fn(*args, **kwargs)
        except (db.PgpError, psycopg.Error) as e:
            return f"Error: {e}"

    return wrapper


@mcp.tool()
@_errors_as_text
def search(query: str, source: str | None = None, k: int = DEFAULT_K, mode: str = "hybrid", rerank: bool = False) -> str:
    """Search indexed docs and notes. Hybrid mode combines keyword and semantic matching, so exact
    names (functions, error codes, flags) and natural-language questions both work.

    Args:
        query: What to look for, in plain language or exact terms.
        source: Optional source name from list_sources to search only that site or folder.
        k: Number of passages to return.
        mode: "hybrid" (default), "vector" (semantic only) or "text" (keywords only).
        rerank: Re-order the top 40 with Pinecone's reranker for higher precision.
    """
    out = run_search(db.shared(), query, k=k, mode=mode, source=source, rerank=rerank)
    if not out["results"]:
        return f"No results for {query!r}."
    return "\n\n---\n\n".join(
        f"## {i}. {h.heading}\nsource: {h.source} | location: {h.location}\n\n{h.body}"
        for i, h in enumerate(out["results"], 1)
    )


@mcp.tool()
@_errors_as_text
def read_page(location: str) -> str:
    """Return the full markdown of an indexed page, given the location from a search result
    (a URL for docs sites, a file path for folders)."""
    row = db.shared().execute("SELECT title, content FROM pages WHERE location = %s LIMIT 1", (location,)).fetchone()
    if not row:
        return f"No indexed page at {location}. Use a location exactly as search returned it."
    title, content = row
    if len(content) > MAX_PAGE_CHARS:
        content = content[:MAX_PAGE_CHARS] + f"\n\n[truncated at {MAX_PAGE_CHARS} characters]"
    return content if content.lstrip().startswith("#") else f"# {title}\n\n{content}"


@mcp.tool()
@_errors_as_text
def list_sources() -> str:
    """List the indexed docs sites and folders, with page counts and last sync time."""
    rows = db.list_sources(db.shared())
    if not rows:
        return "Nothing indexed yet. Run `pgp-search add <docs-url-or-folder>` in a terminal."
    return "\n".join(
        f"- {name} ({kind}, {pages} pages, synced {synced or 'never'}): {uri}"
        for name, kind, uri, pages, synced in rows
    )


def serve() -> None:
    mcp.run()
