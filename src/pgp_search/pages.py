import psycopg

from . import db, embed, ingest, sources
from .db import PgpError
from .term import log

WINDOW = 60_000


def read(conn: psycopg.Connection, location: str, start: int = 0) -> str:
    row = indexed(conn, location)
    if row:
        title, content = row
    else:
        if not sources.is_site(location):
            raise PgpError(f"No indexed page at {location}. Pass a location from search, or an http(s) URL.")
        page = sources.fetch_page(location)
        if not page:
            raise PgpError(f"{location} is not available as markdown (also tried its .md variant).")
        title, content = page.title, page.content
        _index_fetched(conn, page)
    text = content if content.lstrip().startswith("#") else f"# {title}\n\n{content}"
    return window(text, location, start)


def indexed(conn: psycopg.Connection, location: str) -> tuple[str, str] | None:
    roots = [] if sources.is_site(location) else [r[0] for r in conn.execute("SELECT uri FROM sources WHERE kind = 'folder'")]
    variants = sources.location_variants(location, roots)
    return conn.execute(
        "SELECT title, content FROM pages WHERE location = ANY(%s::text[]) "
        "ORDER BY array_position(%s::text[], location), id LIMIT 1",
        (variants, variants),
    ).fetchone()


def _index_fetched(conn: psycopg.Connection, page: sources.Page) -> None:
    try:
        kind = db.choose_embedder(conn, None, embed.DIMS)
        db.store_api_key(conn, required=kind == "pinecone")
        source_id = ingest.pages_source(conn)
        ingest.index_pages(conn, source_id, [page])
        name = conn.execute("SELECT name FROM sources WHERE id = %s", (source_id,)).fetchone()[0]
    except (PgpError, psycopg.Error) as e:
        log(f"Fetched {page.location}; not indexed: {e}", style="yellow")
        return
    log(f"Fetched {page.location} and indexed it into source '{name}'.", style="dim")


def window(text: str, location: str, start: int = 0, size: int = WINDOW) -> str:
    if start < 0 or (start and start >= len(text)):
        raise PgpError(f"start must be between 0 and {len(text) - 1}; the page is {len(text)} characters.")
    end = start + size
    if end >= len(text):
        return text[start:]
    newline = text.rfind("\n", start + size // 2, end)
    end = newline + 1 if newline != -1 else end
    return (
        text[start:end]
        + f"\n\n[Characters {start}-{end} of {len(text)}. For the rest: pgp-search read {location!r} --start {end}]"
    )
