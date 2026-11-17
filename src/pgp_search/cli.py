import json
import sys
import time
from dataclasses import asdict
from enum import Enum
from importlib.resources import files
from pathlib import Path
from typing import Annotated

import psycopg
import typer
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from . import db, embed
from .search import DEFAULT_K, MAX_K
from .term import console as err

out = Console(highlight=False)
app = typer.Typer(
    help="Search any docs site or markdown folder from Postgres with pg_pinecone.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


class Embedder(str, Enum):
    pinecone = "pinecone"
    local = "local"
    granite = "granite"
    gemma = "gemma"


class Mode(str, Enum):
    hybrid = "hybrid"
    vector = "vector"
    text = "text"


class Switch(str, Enum):
    on = "on"
    off = "off"


def main() -> None:
    try:
        app()
    except db.PgpError as e:
        _fail(str(e))
    except psycopg.Error as e:
        _fail(f"Error: {e.diag.message_primary or e}")


def _fail(msg: str) -> None:
    err.print(Text(msg, style="red"))
    sys.exit(1)


@app.command(help="Index a docs site (found through its llms.txt) or a folder of markdown.")
def add(
    target: Annotated[str, typer.Argument(help="https://docs.example.com, a llms.txt URL, or a folder path.")],
    name: Annotated[str | None, typer.Option(help="Short name for this source. Default: from the URL or folder.")] = None,
    max_pages: Annotated[
        int | None, typer.Option(min=0, help="Only index the first N pages, for a quick try. 0 means no limit.")
    ] = None,
    embedder: Annotated[
        Embedder | None,
        typer.Option(
            help="First add only. pinecone (default with an API key): llama-text-embed-v2. "
            "local (default without a key): potion-retrieval-32M on this machine. "
            "granite: Granite Embedding Small R2, better ranking, fast on a GPU. "
            "gemma: EmbeddingGemma 2, also indexes folder images. granite and gemma need the \\[local] extra."
        ),
    ] = None,
) -> None:
    from .ingest import add_source

    conn = db.connect()
    kind = db.choose_embedder(conn, embedder.value if embedder else None, embed.DIMS)
    db.store_api_key(conn, required=kind == "pinecone")
    add_source(conn, target, name, max_pages)
    err.print('\nTry it:\n  [bold]pgp-search search[/] "your question"\n  [bold]pgp-search ui[/]')


@app.command(help="Re-fetch sources. Only pages whose content changed are re-embedded.")
def sync(
    name: Annotated[str | None, typer.Argument(help="One source. Default: all of them.")] = None,
    watch: Annotated[int | None, typer.Option(metavar="SECONDS", help="Keep syncing every N seconds.")] = None,
) -> None:
    from .ingest import sync_source

    conn = db.connect()
    db.store_api_key(conn, required=db.embedder(conn) == "pinecone")
    while True:
        if name:
            ids = [db.source_id(conn, name)]
        else:
            ids = [row[0] for row in conn.execute("SELECT id FROM sources ORDER BY id")]
        if not ids:
            raise db.PgpError("Nothing to sync. Add a source first: pgp-search add <url-or-folder>")
        for sid in ids:
            sync_source(conn, sid)
        if not watch:
            return
        time.sleep(watch)


@app.command(help="Search from the terminal.")
def search(
    query: Annotated[list[str], typer.Argument(help="What to look for.")],
    k: Annotated[int, typer.Option("-k", min=1, max=MAX_K, help="Number of results.")] = DEFAULT_K,
    mode: Annotated[Mode, typer.Option(help="hybrid fuses vector and keyword ranks.")] = Mode.hybrid,
    source: Annotated[str | None, typer.Option(help="Only search this source.")] = None,
    rerank: Annotated[bool, typer.Option("--rerank", help="Rerank the top 40 with Pinecone.")] = False,
    sql: Annotated[bool, typer.Option("--sql", help="Print the SQL that ran.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON with full passages, for scripts and agents.")] = False,
) -> None:
    from .search import search as run_search

    result = run_search(db.connect(), " ".join(query), k=k, mode=mode.value, source=source, rerank=rerank)
    if as_json:
        hits = [{k: v for k, v in asdict(h).items() if k != "snippet"} for h in result["results"]]
        print(json.dumps({"results": hits, "notice": result["notice"]}, ensure_ascii=False, indent=1))
        return
    if sql:
        out.print(Syntax(result["sql"], "sql", background_color="default", word_wrap=True), "")
    if result["notice"]:
        err.print(result["notice"], style="yellow")
    grid = Table.grid(padding=(0, 1))
    grid.add_column(style="dim", justify="right")
    grid.add_column()
    for i, h in enumerate(result["results"], 1):
        grid.add_row(
            f"{i}.",
            Text.assemble(
                (h.heading, "bold"), "  ", (h.source, "cyan"), "  ", (f"{h.score:.4f}", "dim"), "\n",
                (h.location, "blue"), "\n",
                h.snippet, "\n",
            ),
        )
    out.print(grid if result["results"] else "No results.")
    err.print("  ".join(f"{step.removesuffix('_ms')} {ms} ms" for step, ms in result["timings"].items()), style="dim")


@app.command(help="List indexed sources.")
def sources() -> None:
    rows = db.list_sources(db.connect())
    if not rows:
        out.print("Nothing indexed yet. Run: pgp-search add <docs-url-or-folder>")
        return
    table = Table("name", "kind", "pages", "synced", box=None, header_style="bold")
    table.add_column("location", overflow="fold")
    for name, kind, uri, pages, synced in rows:
        table.add_row(name, kind, str(pages), synced or "never", uri)
    out.print(table)


@app.command(help="Remove a source and its pages.")
def remove(name: str) -> None:
    conn = db.connect()
    conn.execute("DELETE FROM sources WHERE id = %s", (db.source_id(conn, name),))
    out.print(f"Removed {name}.")


@app.command(help="Move the vector index to Pinecone serverless (on), or back to this machine (off). Queries don't change.")
def remote(state: Annotated[Switch, typer.Argument(help="on or off.")]) -> None:
    from . import remote as engines

    conn = db.connect()
    if state is Switch.on:
        engines.turn_on(conn)
    else:
        engines.turn_off(conn)


@app.command(help="Open the search page in your browser.")
def ui(
    port: int = 8787,
    browser: Annotated[bool, typer.Option(help="Open a browser tab.")] = True,
) -> None:
    from .ui import serve

    serve(port, browser)


@app.command(help="Print a page's complete markdown. Takes a location from search, or a docs URL (fetched and indexed if new).")
def read(
    location: Annotated[str, typer.Argument(help="URL or file path, as search prints it.")],
    start: Annotated[int, typer.Option(min=0, help="Character offset. Long pages end with the next offset.")] = 0,
) -> None:
    from .pages import read as read_page

    print(read_page(db.connect(), location, start))


@app.command(help="Print the Claude Code skill for pgp-search, or install it.")
def skill(
    install: Annotated[bool, typer.Option("--install", help="Write it to ~/.claude/skills/pgp-search/SKILL.md.")] = False,
) -> None:
    text = files("pgp_search").joinpath("SKILL.md").read_text()
    if not install:
        print(text, end="")
        return
    path = Path.home() / ".claude" / "skills" / "pgp-search" / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    err.print(f"Installed {path}")


@app.command(help="Show the database, index and API key state.")
def status() -> None:
    conn = db.connect()
    version = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'pg_pinecone'").fetchone()[0]
    grid = Table.grid(padding=(0, 3))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("database", f"{db.database_url().split('@')[-1]}  (pg_pinecone {version})")
    kind = db.embedder(conn)
    if not kind:
        grid.add_row("indexed", "nothing yet; run: pgp-search add <docs-url-or-folder>")
        out.print(grid)
        return
    pages, chunks = conn.execute("SELECT (SELECT count(*) FROM pages), (SELECT count(*) FROM chunks)").fetchone()
    indexed = conn.execute("SELECT 1 FROM pg_indexes WHERE indexname = %s", (db.INDEX,)).fetchone()
    grid.add_row("indexed", f"{pages} pages, {chunks} chunks; vector index {'built' if indexed else 'not built yet'}")
    grid.add_row("embedding", embed.DESCRIPTIONS[kind])
    if indexed:
        row = db.engine_status(conn)
        if not row:
            grid.add_row("engine", "native, on this machine (pgp-search remote on moves it to Pinecone)")
        else:
            mode, index_name, backlog, queue, error = row
            detail = f"queue {queue}, backlog {backlog}" + (f", last error: {error}" if error else "")
            grid.add_row("engine", f"{mode}, Pinecone index {index_name} ({detail})")
    grid.add_row("API key", "stored" if db.has_api_key(conn) else "none (fine for the local embedder; rerank needs one)")
    out.print(grid)


@app.command(help="Stop the local Postgres container.")
def down(
    delete_data: Annotated[bool, typer.Option("--delete-data", help="Also delete the indexed data.")] = False,
) -> None:
    db.stop(delete_data)
    out.print("Stopped." + (" Data deleted." if delete_data else " Data kept; the next command starts it again."))
