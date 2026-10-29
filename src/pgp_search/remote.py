import time
from collections.abc import Callable

import psycopg

from . import db
from .db import PgpError
from .term import log, spinner


def turn_on(conn: psycopg.Connection) -> None:
    conn = _with_worker(conn)
    if db.engine(conn) == "remote":
        log("Vector search already runs on Pinecone.")
        return
    db.store_api_key(conn)
    log("Ctrl-C is safe: the background worker carries on.", style="dim")
    with spinner("Creating the Pinecone serverless index"):
        conn.execute("SELECT pinecone.set_engine('chunks', 'remote')")
    _wait(conn, "Copying vectors to Pinecone", lambda row: row is not None and row[0] == "remote")
    log(f"✓ Vector search now runs on the Pinecone index {db.engine_status(conn)[1]}", style="green")


def turn_off(conn: psycopg.Connection) -> None:
    conn = _with_worker(conn)
    if db.engine(conn) == "local":
        log("Vector search already runs on this machine.")
        return
    log("Ctrl-C is safe: the background worker carries on.", style="dim")
    conn.execute("SELECT pinecone.set_engine('chunks', 'native')")
    _wait(conn, "Rebuilding the index on this machine", lambda row: row is None)
    log("✓ Vector search runs on this machine again; pg_pinecone deletes the Pinecone index.", style="green")


def _with_worker(conn: psycopg.Connection) -> psycopg.Connection:
    if not conn.execute("SELECT 1 FROM pg_indexes WHERE indexname = %s", (db.INDEX,)).fetchone():
        raise PgpError("Nothing indexed yet. Run: pgp-search add <docs-url-or-folder>")
    if db.has_worker(conn):
        return conn
    conn.close()
    db.restart_with_worker()
    return db.connect()


def _wait(conn: psycopg.Connection, description: str, done: Callable[[tuple | None], bool]) -> None:
    started = time.time()
    with spinner(description) as status:
        while not done(row := db.engine_status(conn)):
            if row and row[3] in ("parked", "NO WORKER"):
                raise PgpError(f"pg_pinecone's worker stopped ({row[3]}): {row[4] or 'no error recorded'}")
            detail = f"queue {row[3]}" if row and row[3] else "waiting for the worker"
            if row and row[4]:
                detail += f", last error: {row[4]}"
            status.update(f"{description} ({detail}, {time.time() - started:.0f}s)")
            time.sleep(1)
