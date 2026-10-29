import re
import time
from dataclasses import dataclass, replace

import psycopg

from . import embed
from .db import PgpError, embedder, has_api_key, source_id

MODES = ("hybrid", "vector", "text")
DEFAULT_K = 8
RERANK_MODEL = "bge-reranker-v2-m3"
POOL = 40

VECTOR_CTE = """vec AS (
  SELECT id, d, row_number() OVER (ORDER BY d) AS rank
  FROM (SELECT id, embedding <=> %(embedding)s::vector AS d
        FROM chunks{where}
        ORDER BY d LIMIT %(pool)s) v)"""

TEXT_CTE = """lex AS (
  SELECT id, r, row_number() OVER (ORDER BY r DESC) AS rank
  FROM (SELECT id, ts_rank_cd(tsv, q) AS r
        FROM chunks, websearch_to_tsquery('english', %(query)s) q
        WHERE tsv @@ q{and_where}
        ORDER BY r DESC LIMIT %(pool)s) l)"""

HITS = {
    "hybrid": """hits AS (
  SELECT coalesce(vec.id, lex.id) AS id,
         coalesce(1.0 / (60 + vec.rank), 0) + coalesce(1.0 / (60 + lex.rank), 0) AS score
  FROM vec FULL JOIN lex ON vec.id = lex.id)""",
    "vector": "hits AS (SELECT id, 1 - d AS score FROM vec)",
    "text": "hits AS (SELECT id, r AS score FROM lex)",
}

RESULTS = """
SELECT h.score, s.name, p.location, c.heading, c.body
FROM hits h
JOIN chunks c ON c.id = h.id
JOIN pages p ON p.id = c.page_id
JOIN sources s ON s.id = c.source_id
ORDER BY h.score DESC
LIMIT %(limit)s"""


@dataclass
class Hit:
    score: float
    source: str
    location: str
    heading: str
    body: str
    snippet: str


def build_sql(mode: str, filtered: bool) -> str:
    where = "\n        WHERE source_id = %(source_id)s" if filtered else ""
    and_where = " AND source_id = %(source_id)s" if filtered else ""
    ctes = []
    if mode in ("hybrid", "vector"):
        ctes.append(VECTOR_CTE.format(where=where))
    if mode in ("hybrid", "text"):
        ctes.append(TEXT_CTE.format(and_where=and_where))
    ctes.append(HITS[mode])
    return "WITH " + ",\n".join(ctes) + RESULTS


def search(
    conn: psycopg.Connection,
    query: str,
    k: int = DEFAULT_K,
    mode: str = "hybrid",
    source: str | None = None,
    rerank: bool = False,
) -> dict:
    query = query.strip()
    if not query:
        raise PgpError("Empty query.")
    if mode not in MODES:
        raise PgpError(f"mode must be one of {', '.join(MODES)}")
    params = {"query": query, "pool": POOL, "limit": POOL if rerank else k}
    if source:
        params["source_id"] = source_id(conn, source)
    timings = {}

    kind = embedder(conn)
    if not kind:
        raise PgpError("Nothing indexed yet. Run: pgp-search add <docs-url-or-folder>")
    if rerank and not has_api_key(conn):
        raise PgpError("Rerank calls Pinecone: put PINECONE_API_KEY in .env and run `pgp-search sync` once.")

    if mode != "text":
        t = time.perf_counter()
        params["embedding"] = embed.embed_query(conn, kind, query)
        timings["embed_ms"] = _ms(t)

    sql = build_sql(mode, bool(source))
    t = time.perf_counter()
    rows = conn.execute(sql, params).fetchall()
    timings["sql_ms"] = _ms(t)
    hits = [Hit(float(score), name, loc, heading, body, _snippet(body)) for score, name, loc, heading, body in rows]

    if rerank and hits:
        t = time.perf_counter()
        docs = [f"{h.heading}\n{h.body}"[:2000] for h in hits]
        ranked = conn.execute(
            "SELECT position, score FROM pinecone.rerank(%s, %s, %s, %s)", (query, docs, RERANK_MODEL, k)
        ).fetchall()
        hits = [replace(hits[pos - 1], score=float(score)) for pos, score in ranked]
        timings["rerank_ms"] = _ms(t)

    return {"results": hits[:k], "sql": re.sub(r"%\((\w+)\)s", r":\1", sql), "timings": timings}


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _snippet(body: str, n: int = 280) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", body)
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"
