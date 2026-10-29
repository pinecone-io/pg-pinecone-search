import functools

import psycopg

from .db import PgpError, log

PINECONE_MODEL = "llama-text-embed-v2"
LOCAL_MODEL = "google/embeddinggemma-2"
DIMS = {"pinecone": 1024, "local": 768}
DESCRIPTIONS = {
    "pinecone": f"Pinecone {PINECONE_MODEL} (1024-d, called from SQL)",
    "local": f"{LOCAL_MODEL} on this machine (768-d, no API key)",
}

INSERT_PINECONE = """
INSERT INTO chunks (page_id, source_id, heading, body, embedding)
SELECT u.page_id, %(source_id)s, u.heading, u.body, e.embedding::vector
FROM pinecone.embed_batch(%(texts)s, %(model)s, 'passage') e
JOIN unnest(%(page_ids)s::bigint[], %(headings)s::text[], %(bodies)s::text[])
     WITH ORDINALITY AS u(page_id, heading, body, ord) ON u.ord = e.ordinal
"""

INSERT_LOCAL = """
INSERT INTO chunks (page_id, source_id, heading, body, embedding)
SELECT u.page_id, %(source_id)s, u.heading, u.body, u.embedding::vector
FROM unnest(%(page_ids)s::bigint[], %(headings)s::text[], %(bodies)s::text[], %(embeddings)s::text[])
     AS u(page_id, heading, body, embedding)
"""


def insert_chunks(
    conn: psycopg.Connection, embedder: str, source_id: int, rows: list[tuple[int, str, str, str | None]]
) -> None:
    params = {
        "source_id": source_id,
        "page_ids": [row[0] for row in rows],
        "headings": [row[1] for row in rows],
        "bodies": [row[2] for row in rows],
    }
    if embedder == "pinecone":
        params["model"] = PINECONE_MODEL
        params["texts"] = [f"{heading}\n\n{body}" for _, heading, body, _ in rows]
        conn.execute(INSERT_PINECONE, params)
    else:
        params["embeddings"] = [_literal(v) for v in _encode_documents(rows)]
        conn.execute(INSERT_LOCAL, params)


def _encode_documents(rows: list[tuple[int, str, str, str | None]]) -> list:
    from PIL import Image

    model = local_model()
    vectors: list = [None] * len(rows)
    texts = [(i, f"title: {heading} | text: {body}") for i, (_, heading, body, image) in enumerate(rows) if not image]
    images = [(i, image) for i, (_, _, _, image) in enumerate(rows) if image]
    if texts:
        encoded = model.encode([t for _, t in texts], batch_size=16, normalize_embeddings=True)
        for (i, _), v in zip(texts, encoded):
            vectors[i] = v
    for i, path in images:
        with Image.open(path) as img:
            vectors[i] = model.encode(img.convert("RGB"), normalize_embeddings=True)
    return vectors


def embed_query(conn: psycopg.Connection, embedder: str, query: str) -> str:
    if embedder == "pinecone":
        return conn.execute(
            "SELECT pinecone.embed(%s, %s, 'query')::vector::text", (query, PINECONE_MODEL)
        ).fetchone()[0]
    return _literal(local_model().encode(query, prompt_name="SearchQuery", normalize_embeddings=True))


def _literal(vector) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


@functools.cache
def local_model():
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise PgpError(
            "This database uses the local embedder, which needs the [local] extra:\n"
            "  uv tool install --force 'pgp-search[local] @ git+ssh://git@github.com/pinecone-io/pg-pinecone-search'"
        ) from None
    log(f"Loading {LOCAL_MODEL} (about 1.5 GB to download the first time) ...", style="dim")
    return SentenceTransformer(
        LOCAL_MODEL,
        config_kwargs={"audio_config": None},
        model_kwargs={"torch_dtype": torch.float32},
    )
