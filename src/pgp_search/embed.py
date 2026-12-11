import functools
import importlib.util
import os

import psycopg

from .db import PgpError, log

PINECONE_MODEL = "llama-text-embed-v2"
LOCAL_MODEL = "minishlab/potion-retrieval-32M"
MODELS = {
    "local": LOCAL_MODEL,
    "granite": "ibm-granite/granite-embedding-small-english-r2",
    "gemma": "google/embeddinggemma-2",
}
DOWNLOAD = {"local": "about 130 MB", "granite": "about 100 MB", "gemma": "about 1.5 GB"}
DIMS = {"pinecone": 1024, "local": 512, "granite": 384, "gemma": 768}
DESCRIPTIONS = {
    "pinecone": f"Pinecone {PINECONE_MODEL} (1024-d, called from SQL)",
    "local": f"{MODELS['local']} on this machine (512-d, no API key)",
    "granite": f"{MODELS['granite']} on this machine (384-d, no API key)",
    "gemma": f"{MODELS['gemma']} on this machine (768-d, text and images, no API key)",
}
EXTRA = {"granite", "gemma"}
IMAGES = {"gemma"}
INSTALL_HINT = "uv tool install --force 'pgp-search[local] @ git+https://github.com/pinecone-io/pg-pinecone-search'"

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


def supports_images(kind: str | None) -> bool:
    return kind in IMAGES


def local_ready(kind: str = "granite") -> bool:
    if kind not in EXTRA:
        return True
    return all(importlib.util.find_spec(name) for name in ("torch", "sentence_transformers"))


def preload(kind: str) -> None:
    if kind in MODELS:
        local_model(kind)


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
        params["embeddings"] = [_literal(v) for v in _encode_documents(embedder, rows)]
        conn.execute(INSERT_LOCAL, params)


def _encode_documents(kind: str, rows: list[tuple[int, str, str, str | None]]) -> list:
    model = local_model(kind)
    if kind == "local":
        return list(model.encode([f"{heading}\n\n{body}" for _, heading, body, _ in rows], normalize=True))
    if kind == "granite":
        texts = [f"{heading}\n\n{body}" for _, heading, body, _ in rows]
        return list(model.encode(texts, batch_size=_batch_size(32), normalize_embeddings=True))

    vectors: list = [None] * len(rows)
    texts = [(i, f"title: {heading} | text: {body}") for i, (_, heading, body, image) in enumerate(rows) if not image]
    images = [(i, image) for i, (_, _, _, image) in enumerate(rows) if image]
    if texts:
        encoded = model.encode([t for _, t in texts], batch_size=_batch_size(16), normalize_embeddings=True)
        for (i, _), v in zip(texts, encoded):
            vectors[i] = v
    if images:
        from PIL import Image
    for i, path in images:
        with Image.open(path) as img:
            vectors[i] = model.encode(img.convert("RGB"), normalize_embeddings=True)
    return vectors


def embed_query(conn: psycopg.Connection, embedder: str, query: str) -> str:
    if embedder == "pinecone":
        return conn.execute(
            "SELECT pinecone.embed(%s, %s, 'query')::vector::text", (query, PINECONE_MODEL)
        ).fetchone()[0]
    model = local_model(embedder)
    if embedder == "local":
        return _literal(model.encode([query], normalize=True)[0])
    if embedder == "gemma":
        return _literal(model.encode(query, prompt_name="SearchQuery", normalize_embeddings=True))
    return _literal(model.encode(query, normalize_embeddings=True))


def _literal(vector) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vector) + "]"


@functools.cache
def local_model(kind: str = "local"):
    name = MODELS[kind]
    if kind == "local":
        from model2vec import StaticModel

        log(f"Loading {name} ({DOWNLOAD[kind]} to download the first time) ...", style="dim")
        return _load(name, lambda: StaticModel.from_pretrained(name, force_download=False))
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise PgpError(f"This database uses the {kind} embedder, which needs the [local] extra:\n  {INSTALL_HINT}") from None
    log(f"Loading {name} ({DOWNLOAD[kind]} to download the first time) ...", style="dim")
    device = os.environ.get("PGP_SEARCH_DEVICE") or None
    if kind == "gemma":
        return _load(
            name,
            lambda: _sentence_transformer(
                SentenceTransformer,
                name,
                device=device,
                config_kwargs={"audio_config": None},
                model_kwargs={"torch_dtype": torch.float32},
            ),
        )
    return _load(name, lambda: _sentence_transformer(SentenceTransformer, name, device=device))


def _sentence_transformer(cls, name: str, **kwargs):
    try:
        return cls(name, local_files_only=True, **kwargs)
    except OSError:
        return cls(name, **kwargs)


def _batch_size(default: int) -> int:
    value = os.environ.get("PGP_SEARCH_BATCH_SIZE", "")
    if not value:
        return default
    if not value.isdigit() or int(value) < 1:
        raise PgpError(f"PGP_SEARCH_BATCH_SIZE must be a positive whole number, not {value!r}.")
    return int(value)


def _load(name: str, loader):
    try:
        return loader()
    except Exception as e:
        if _gated(e):
            raise PgpError(
                f"{name} is gated on Hugging Face. Accept its license at https://huggingface.co/{name}, "
                "then log in with `hf auth login` (or set HF_TOKEN) and run the command again."
            ) from None
        raise


def _gated(error: BaseException | None) -> bool:
    while error:
        if type(error).__name__ == "GatedRepoError" or "gated repo" in str(error).lower():
            return True
        error = error.__cause__ or error.__context__
    return False
