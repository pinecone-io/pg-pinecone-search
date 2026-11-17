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
MAX_K = 100
SNIPPET_LEAD = 60
STOPWORDS = {"the", "and", "for", "how", "what", "with", "from", "this", "that", "are", "can", "does", "into"}
NO_KEYWORD_NOTICE = "No passage contains these words; showing the closest passages by meaning."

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
         coalesce(1.0 / (60 + vec.rank), 0) + coalesce(1.0 / (60 + lex.rank), 0) AS score,
         lex.id IS NOT NULL AS matched
  FROM vec FULL JOIN lex ON vec.id = lex.id)""",
    "vector": "hits AS (SELECT id, 1 - d AS score, false AS matched FROM vec)",
    "text": "hits AS (SELECT id, r AS score, true AS matched FROM lex)",
}

RESULTS = """
SELECT h.score, h.matched, s.name, p.location, c.heading, c.body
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
    if not 1 <= k <= MAX_K:
        raise PgpError(f"k must be between 1 and {MAX_K}.")
    pool = max(POOL, k)
    params = {"query": query, "pool": pool, "limit": pool if rerank else k}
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
    terms = _terms(query)
    hits = [
        Hit(float(score), name, loc, heading, body, _snippet(body, terms))
        for score, _, name, loc, heading, body in rows
    ]
    notice = NO_KEYWORD_NOTICE if mode == "hybrid" and rows and not any(row[1] for row in rows) else None

    if rerank and hits:
        t = time.perf_counter()
        docs = [f"{h.heading}\n{h.body}"[:2000] for h in hits]
        ranked = conn.execute(
            "SELECT position, score FROM pinecone.rerank(%s, %s, %s, %s)", (query, docs, RERANK_MODEL, k)
        ).fetchall()
        hits = [replace(hits[pos - 1], score=float(score)) for pos, score in ranked]
        timings["rerank_ms"] = _ms(t)

    return {
        "results": hits[:k],
        "notice": notice,
        "sql": re.sub(r"%\((\w+)\)s", r":\1", sql),
        "timings": timings,
    }


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def _terms(query: str) -> list[str]:
    words = re.findall(r"\w[\w.-]*\w|\w", query.lower())
    return [w for w in words if len(w) >= 3 and w not in STOPWORDS]


def _snippet(body: str, terms: list[str] = (), n: int = 280) -> str:
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", body)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= n:
        return text
    lower = text.lower()
    found = [i for i in (lower.find(t) for t in terms) if i != -1]
    start = 0
    if found and min(found) + 40 > n:
        start = text.rfind(" ", 0, max(min(found) - SNIPPET_LEAD, 0)) + 1
    window = text[start : start + n]
    if start + n < len(text):
        window = window.rsplit(" ", 1)[0] + " …"
    return ("… " if start else "") + window
