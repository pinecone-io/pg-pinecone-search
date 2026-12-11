import getpass
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psycopg
from psycopg import sql

from .term import log, spinner

IMAGE = "pineconeteam/pg_pinecone:0.14.0-pg17"
CONTAINER = "pgp-search"
VOLUME = "pgp-search-data"
PORT = 54329
LOCAL_URL = f"postgresql://postgres:pgps@127.0.0.1:{PORT}/postgres"

INDEX = "chunks_embedding_pinecone_idx"

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_pinecone;
CREATE TABLE IF NOT EXISTS settings (key text PRIMARY KEY, value text NOT NULL);
CREATE TABLE IF NOT EXISTS sources (
    id serial PRIMARY KEY,
    kind text NOT NULL,
    uri text NOT NULL UNIQUE,
    name text NOT NULL UNIQUE,
    max_pages int,
    synced_at timestamptz
);
CREATE TABLE IF NOT EXISTS pages (
    id bigserial PRIMARY KEY,
    source_id int NOT NULL REFERENCES sources ON DELETE CASCADE,
    location text NOT NULL,
    title text NOT NULL,
    content text NOT NULL,
    hash text NOT NULL,
    UNIQUE (source_id, location)
);
CREATE INDEX IF NOT EXISTS pages_location_idx ON pages (location);
"""

CHUNKS_SCHEMA = """
CREATE TABLE chunks (
    id bigserial PRIMARY KEY,
    page_id bigint NOT NULL REFERENCES pages ON DELETE CASCADE,
    source_id int NOT NULL,
    heading text NOT NULL,
    body text NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', heading || ' ' || body)) STORED,
    embedding vector({dim}) NOT NULL
);
CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);
"""


class PgpError(Exception):
    pass


def database_url() -> str:
    return os.environ.get("PGP_SEARCH_DATABASE_URL", LOCAL_URL)


def _docker(*args: str) -> str:
    result = subprocess.run(["docker", *args], capture_output=True, text=True)
    if result.returncode:
        raise PgpError(f"docker {args[0]} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def ensure_running() -> None:
    if "PGP_SEARCH_DATABASE_URL" in os.environ or _can_connect():
        return
    if not shutil.which("docker"):
        raise PgpError("pgp-search needs Docker (or PGP_SEARCH_DATABASE_URL pointing at a Postgres with pg_pinecone).")
    _docker("info")
    try:
        running = _docker("inspect", "-f", "{{.State.Running}}", CONTAINER) == "true"
    except PgpError:
        running = None
        _pull(IMAGE)
    with spinner(f"Starting Postgres + pg_pinecone on 127.0.0.1:{PORT}"):
        if running is None:
            _docker(
                "run", "-d", "--name", CONTAINER,
                "-e", "POSTGRES_PASSWORD=pgps",
                "-p", f"127.0.0.1:{PORT}:5432",
                "-v", f"{VOLUME}:/var/lib/postgresql/data",
                IMAGE,
                "-c", "shared_preload_libraries=pg_pinecone",
            )
        elif not running:
            _docker("start", CONTAINER)
        # TCP only answers once initdb's temporary socket-only server is gone.
        for _ in range(120):
            if _can_connect():
                log(f"✓ Postgres is up on 127.0.0.1:{PORT}", style="green")
                return
            time.sleep(0.5)
    raise PgpError(f"Postgres did not come up; see `docker logs {CONTAINER}`.")


def _pull(image: str) -> None:
    if not subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode:
        return
    log(f"Downloading {image} (about 170 MB, first run only)", style="bold")
    if subprocess.run(["docker", "pull", image], stdout=sys.stderr).returncode:
        raise PgpError(f"docker pull {image} failed; see the output above.")


def stop(delete_data: bool) -> None:
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    if delete_data:
        subprocess.run(["docker", "volume", "rm", VOLUME], capture_output=True)


def _can_connect() -> bool:
    try:
        psycopg.connect(database_url(), connect_timeout=2).close()
        return True
    except psycopg.OperationalError:
        return False


def connect() -> psycopg.Connection:
    ensure_running()
    conn = psycopg.connect(database_url(), autocommit=True)
    conn.execute(SCHEMA)
    _refresh_collation(conn)
    if _update_extension(conn):
        conn.close()
        _restart()
        conn = psycopg.connect(database_url(), autocommit=True)
    return conn


def _refresh_collation(conn: psycopg.Connection) -> None:
    name, stale = conn.execute(
        "SELECT datname, datcollversion IS DISTINCT FROM pg_database_collation_actual_version(oid) "
        "FROM pg_database WHERE datname = current_database()"
    ).fetchone()
    if not stale:
        return
    if "PGP_SEARCH_DATABASE_URL" in os.environ:
        log(
            f"Database {name} was created with another glibc collation version. Run REINDEX TABLE sources, "
            f"REINDEX TABLE pages and ALTER DATABASE {name} REFRESH COLLATION VERSION.",
            style="bold",
        )
        return
    with spinner("Rebuilding text indexes for the new image's collation"):
        conn.execute("REINDEX TABLE sources")
        conn.execute("REINDEX TABLE pages")
        conn.execute(sql.SQL("ALTER DATABASE {} REFRESH COLLATION VERSION").format(sql.Identifier(name)))
    log("✓ Rebuilt text indexes for the new image's collation", style="green")


def _update_extension(conn: psycopg.Connection) -> bool:
    installed, available = conn.execute(
        "SELECT e.extversion, a.default_version FROM pg_extension e "
        "JOIN pg_available_extensions a ON a.name = e.extname WHERE e.extname = 'pg_pinecone'"
    ).fetchone()
    if installed == available:
        return False
    try:
        conn.execute("ALTER EXTENSION pg_pinecone UPDATE")
    except psycopg.Error as e:
        log(f"pg_pinecone is {installed} in the database and {available} on the server; could not update it: {e}", style="bold")
        return False
    log(f"✓ Updated pg_pinecone {installed} → {available}", style="green")
    return True


def _restart() -> None:
    if "PGP_SEARCH_DATABASE_URL" in os.environ:
        log("Restart Postgres so pg_pinecone's background worker loads the new version; `remote on` needs it.", style="bold")
        return
    with spinner("Restarting Postgres to load the new pg_pinecone worker"):
        _docker("restart", CONTAINER)
        for _ in range(120):
            if _can_connect():
                return
            time.sleep(0.5)
    raise PgpError(f"Postgres did not come back after the restart; see `docker logs {CONTAINER}`.")


_shared: psycopg.Connection | None = None


def shared() -> psycopg.Connection:
    global _shared
    if _shared is None or _shared.closed or _shared.broken:
        _shared = connect()
    return _shared


def embedder(conn: psycopg.Connection) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = 'embedder'").fetchone()
    legacy = {("local", 768): "gemma", ("local", 384): "granite", ("local-large", 768): "gemma"}
    if row and (row[0], _embedding_dims(conn)) in legacy:
        kind = legacy[(row[0], _embedding_dims(conn))]
        conn.execute("UPDATE settings SET value = %s WHERE key = 'embedder'", (kind,))
        return kind
    if row:
        return row[0]
    if conn.execute("SELECT to_regclass('chunks') IS NOT NULL").fetchone()[0]:
        conn.execute("INSERT INTO settings VALUES ('embedder', 'pinecone')")
        return "pinecone"
    return None


def _embedding_dims(conn: psycopg.Connection) -> int | None:
    row = conn.execute(
        "SELECT atttypmod FROM pg_attribute WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'"
    ).fetchone()
    return row[0] if row else None


def choose_embedder(conn: psycopg.Connection, requested: str | None, dims: dict[str, int]) -> str:
    from . import embed

    current = embedder(conn)
    if current and (not requested or requested == current):
        return current
    if current and not _unused(conn):
        raise PgpError(
            f"This database uses the {current} embedder. To switch, run "
            "`pgp-search down --delete-data` and add your sources again."
        )
    choice = requested or ("pinecone" if key_available(conn) else "local")
    if not embed.local_ready(choice):
        raise PgpError(
            f"The {choice} embedder needs the [local] extra:\n  {embed.INSTALL_HINT}"
            + ("" if requested else "\nOr use Pinecone: add PINECONE_API_KEY=... to .env here, or export it.")
        )
    if not requested and choice == "local":
        log(
            f"No Pinecone API key found, so using the local embedder ({embed.LOCAL_MODEL}). To use Pinecone "
            "instead, add PINECONE_API_KEY=... to .env and pass --embedder pinecone.",
            style="yellow",
        )
    with conn.transaction():
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(CHUNKS_SCHEMA.format(dim=dims[choice]))
        conn.execute(
            "INSERT INTO settings VALUES ('embedder', %s) ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (choice,),
        )
    return choice


def _unused(conn: psycopg.Connection) -> bool:
    return not conn.execute(
        "SELECT EXISTS (SELECT 1 FROM pages) OR EXISTS (SELECT 1 FROM pg_indexes WHERE indexname = %s)", (INDEX,)
    ).fetchone()[0]


def key_available(conn: psycopg.Connection) -> bool:
    return bool(_key_from_dotenv() or os.environ.get("PINECONE_API_KEY") or has_api_key(conn))


def store_api_key(conn: psycopg.Connection, required: bool = True) -> None:
    key, origin = _key_from_dotenv(), "./.env"
    if not key and has_api_key(conn):
        return
    if not key:
        key, origin = os.environ.get("PINECONE_API_KEY"), "the PINECONE_API_KEY environment variable"
    if not key and required and sys.stdin.isatty():
        key, origin = getpass.getpass("Pinecone API key (https://app.pinecone.io): ").strip(), "your input"
    if not key:
        if required:
            raise PgpError(
                "Need a Pinecone API key: add PINECONE_API_KEY=... to .env here, or export it.\n"
                "No key? Use the local embedder instead: --embedder local"
            )
        return
    conn.execute("SELECT pinecone.set_api_key(%s)", (key,))
    log(f"Using the Pinecone API key from {origin} (stored in the local database).")


def has_api_key(conn: psycopg.Connection) -> bool:
    return conn.execute("SELECT EXISTS (SELECT 1 FROM pinecone.secret)").fetchone()[0]


def engine_status(conn: psycopg.Connection) -> tuple | None:
    return conn.execute(
        "SELECT mode, index_name, backlog, queue_state, last_error FROM pinecone.status() "
        "WHERE table_name = 'public.chunks'"
    ).fetchone()


def engine(conn: psycopg.Connection) -> str:
    row = engine_status(conn)
    return row[0] if row else "local"


def has_worker(conn: psycopg.Connection) -> bool:
    return "pg_pinecone" in conn.execute("SHOW shared_preload_libraries").fetchone()[0]


def restart_with_worker() -> None:
    if "PGP_SEARCH_DATABASE_URL" in os.environ:
        raise PgpError(
            "The remote engine needs pg_pinecone's background worker: add "
            "shared_preload_libraries = 'pg_pinecone' to postgresql.conf and restart Postgres."
        )
    with spinner("Restarting Postgres with the pg_pinecone background worker (your data is kept)"):
        _docker("rm", "-f", CONTAINER)
    ensure_running()


def _key_from_dotenv() -> str | None:
    env = Path.cwd() / ".env"
    if not env.is_file():
        return None
    for line in env.read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip().removeprefix("export ").strip() == "PINECONE_API_KEY":
            return value.strip().strip("'\"") or None
    return None


def source_id(conn: psycopg.Connection, name: str) -> int:
    row = conn.execute("SELECT id FROM sources WHERE name = %s OR uri = %s", (name, name)).fetchone()
    if not row:
        names = [r[0] for r in conn.execute("SELECT name FROM sources ORDER BY name")]
        raise PgpError(f"No source named '{name}'. Indexed sources: {', '.join(names) or 'none'}")
    return row[0]


def list_sources(conn: psycopg.Connection) -> list[tuple]:
    return conn.execute(
        "SELECT s.name, s.kind, s.uri, count(p.id), to_char(s.synced_at, 'YYYY-MM-DD HH24:MI') "
        "FROM sources s LEFT JOIN pages p ON p.source_id = s.id GROUP BY s.id ORDER BY s.name"
    ).fetchall()
