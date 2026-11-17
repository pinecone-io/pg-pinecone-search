import hashlib
import re
import time
from pathlib import Path

import psycopg

from . import embed
from .db import INDEX, PgpError, embedder, engine
from .sources import Page, default_name, fetch, fetch_pages, is_site
from .term import bar, log, spinner

MAX_CHARS = 2400
MIN_CHARS = 400
BATCH = {"pinecone": 96, "local": 256, "granite": 64, "gemma": 16}
PAGES_URI = "pgp-search:fetched"
HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")



def chunk(title: str, markdown: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    path: list[str] = []
    lines: list[str] = []
    fenced = False

    def flush() -> None:
        body = "\n".join(lines).strip()
        if body:
            crumbs = [title] + [p for p in path if p != title]
            sections.append((" > ".join(crumbs), body))
        lines.clear()

    for line in markdown.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        m = None if fenced else HEADING.match(line)
        if m:
            flush()
            path[:] = path[: len(m.group(1)) - 1] + [m.group(2)]
        else:
            lines.append(line)
    flush()
    if not sections and markdown.strip():
        sections.append((title, markdown.strip()))

    merged: list[tuple[str, str]] = []
    for heading, body in sections:
        if merged and len(merged[-1][1]) < MIN_CHARS and len(merged[-1][1]) + len(body) < MAX_CHARS:
            prev_heading, prev_body = merged[-1]
            merged[-1] = (prev_heading, f"{prev_body}\n\n{heading.rsplit(' > ', 1)[-1]}\n{body}")
        else:
            merged.append((heading, body))
    return [(heading, part) for heading, body in merged for part in _split(body)]


def _split(body: str) -> list[str]:
    if len(body) <= MAX_CHARS:
        return [body]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        while len(para) > MAX_CHARS:
            if current:
                parts.append(current)
                current = ""
            cut = max(para.rfind(c, 0, MAX_CHARS + 1) for c in " \t\n")
            if cut <= 0:
                cut = MAX_CHARS
            head = para[:cut].rstrip()
            if head:
                parts.append(head)
            para = para[cut:].lstrip()
        if current and len(current) + len(para) + 2 > MAX_CHARS:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def page_hash(page: Page) -> str:
    return page.digest or hashlib.sha256(f"{page.title}\n{page.content}".encode()).hexdigest()


def add_source(conn: psycopg.Connection, target: str, name: str | None, max_pages: int | None) -> str:
    kind = "site" if is_site(target) else "folder"
    uri = target if kind == "site" else str(Path(target).expanduser().resolve())
    name = name or default_name(target)
    previous = conn.execute("SELECT name, max_pages FROM sources WHERE uri = %s", (uri,)).fetchone()
    try:
        source_id = conn.execute(
            "INSERT INTO sources (kind, uri, name, max_pages) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (uri) DO UPDATE SET name = EXCLUDED.name, max_pages = EXCLUDED.max_pages RETURNING id",
            (kind, uri, name, max_pages),
        ).fetchone()[0]
    except psycopg.errors.UniqueViolation:
        raise PgpError(f"A source named '{name}' already exists; pick another name.") from None
    try:
        return sync_source(conn, source_id)
    except BaseException:
        if previous:
            conn.execute("UPDATE sources SET name = %s, max_pages = %s WHERE id = %s", (*previous, source_id))
        conn.execute(
            "DELETE FROM sources s WHERE id = %s AND NOT EXISTS (SELECT 1 FROM pages WHERE source_id = s.id)",
            (source_id,),
        )
        raise


def sync_source(conn: psycopg.Connection, source_id: int) -> str:
    kind, uri, name, max_pages = conn.execute(
        "SELECT kind, uri, name, max_pages FROM sources WHERE id = %s", (source_id,)
    ).fetchone()
    embedder_kind = embedder(conn)
    log(f"\nSyncing {name}  {uri}", style="bold")
    started = time.time()
    existing = dict(conn.execute("SELECT location, hash FROM pages WHERE source_id = %s", (source_id,)).fetchall())
    fetched = fetch_pages(list(existing)) if kind == "pages" else fetch(kind, uri, max_pages, images=embed.supports_images(embedder_kind))
    if not fetched.pages and kind == "pages" and existing:
        raise PgpError(f"Could not re-fetch any of the {len(existing)} pages in {name}; kept the indexed copies.")
    if not fetched.pages and kind != "pages":
        raise PgpError(
            f"No markdown pages found at {uri}. pgp-search needs a site whose llms.txt links to "
            ".md pages, or a folder with .md files."
        )

    changed = [p for p in fetched.pages if existing.get(p.location) != page_hash(p)]
    present = {p.location for p in fetched.pages} | fetched.failed
    removed = [] if max_pages else [loc for loc in existing if loc not in present]
    if removed:
        conn.execute("DELETE FROM pages WHERE source_id = %s AND location = ANY(%s)", (source_id, removed))

    work = [
        (page, [(page.title, f"Image: {Path(page.location).name}")] if page.image else chunk(page.title, page.content))
        for page in changed
    ]
    total_chunks = sum(len(chunks) for _, chunks in work)
    if work:
        embed.preload(embedder_kind)
        log(f"Embedding with {embed.DESCRIPTIONS[embedder_kind]}", style="dim")
        with bar("Embedding", total_chunks, "chunks") as advance:
            batch: list[tuple[Page, list[tuple[str, str]]]] = []
            for i, item in enumerate(work, 1):
                batch.append(item)
                if sum(len(c) for _, c in batch) >= BATCH[embedder_kind] or i == len(work):
                    advance(_write(conn, embedder_kind, source_id, batch))
                    batch = []

    conn.execute("UPDATE sources SET synced_at = now() WHERE id = %s", (source_id,))
    _maintain_index(conn)
    summary = (
        f"{len(changed)} pages embedded ({total_chunks} chunks), "
        f"{len(fetched.pages) - len(changed)} unchanged, {len(removed)} removed"
        + (f", {len(fetched.failed)} failed" if fetched.failed else "")
    )
    log(f"✓ {name} done in {time.time() - started:.0f}s: {summary}", style="bold green")
    return f"{name}: {summary}"


def pages_source(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT id FROM sources WHERE kind = 'pages' ORDER BY id LIMIT 1").fetchone()
    if row:
        return row[0]
    taken = conn.execute("SELECT 1 FROM sources WHERE name = 'fetched'").fetchone()
    return conn.execute(
        "INSERT INTO sources (kind, uri, name) VALUES ('pages', %s, %s) "
        "ON CONFLICT (uri) DO UPDATE SET kind = 'pages' RETURNING id",
        (PAGES_URI, "fetched-pages" if taken else "fetched"),
    ).fetchone()[0]


def index_pages(conn: psycopg.Connection, source_id: int, pages: list[Page]) -> int:
    count = _write(conn, embedder(conn), source_id, [(page, chunk(page.title, page.content)) for page in pages])
    conn.execute("UPDATE sources SET synced_at = now() WHERE id = %s", (source_id,))
    _maintain_index(conn)
    return count


def _write(conn: psycopg.Connection, kind: str, source_id: int, batch: list[tuple[Page, list[tuple[str, str]]]]) -> int:
    for attempt in range(6):
        try:
            with conn.transaction():
                rows = []
                for page, chunks in batch:
                    page_id = conn.execute(
                        "INSERT INTO pages (source_id, location, title, content, hash) VALUES (%s, %s, %s, %s, %s) "
                        "ON CONFLICT (source_id, location) DO UPDATE "
                        "SET title = EXCLUDED.title, content = EXCLUDED.content, hash = EXCLUDED.hash RETURNING id",
                        (source_id, page.location, page.title, page.content, page_hash(page)),
                    ).fetchone()[0]
                    conn.execute("DELETE FROM chunks WHERE page_id = %s", (page_id,))
                    image = page.location if page.image else None
                    rows += [(page_id, heading, body, image) for heading, body in chunks]
                for start in range(0, len(rows), BATCH[kind]):
                    embed.insert_chunks(conn, kind, source_id, rows[start : start + BATCH[kind]])
                return len(rows)
        except psycopg.Error as e:
            if "429" not in str(e):
                raise
            if attempt == 5:
                raise PgpError(
                    "Pinecone rate or monthly limit reached (see usage at app.pinecone.io). "
                    "Re-run the same command later; pages already embedded are skipped."
                ) from None
            wait = 15 * (attempt + 1)
            log(f"  Pinecone rate limit, waiting {wait}s", style="yellow")
            time.sleep(wait)


def _maintain_index(conn: psycopg.Connection) -> None:
    if not conn.execute("SELECT 1 FROM pg_indexes WHERE indexname = %s", (INDEX,)).fetchone():
        with spinner("Building the pg_pinecone vector index"):
            conn.execute("SELECT pinecone.create_index('chunks', 'embedding', filter_column => 'source_id')")
        log("✓ Built the pg_pinecone vector index", style="green")
    elif (
        engine(conn) == "local"
        and conn.execute("SELECT drift_fraction > 0.2 FROM pinecone.index_drift(%s)", (INDEX,)).fetchone()[0]
    ):
        with spinner("Rebuilding the vector index (it drifted after many inserts)"):
            conn.execute(f"REINDEX INDEX {INDEX}")
        log("✓ Rebuilt the vector index", style="green")
    conn.execute("ANALYZE chunks")
