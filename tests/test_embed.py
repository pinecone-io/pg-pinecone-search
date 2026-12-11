import sys
import types
from contextlib import nullcontext

import pytest

from pgp_search import db, embed


class FakeResult:
    def __init__(self, row):
        self.row = row

    def fetchone(self):
        return self.row


class FakeConn:
    def __init__(self, embedder=None, dims=None, pages=False, key=False):
        self.settings = {"embedder": embedder} if embedder else {}
        self.dims = dims
        self.pages = pages
        self.key = key
        self.sql = []

    def transaction(self):
        return nullcontext()

    def execute(self, sql, params=()):
        self.sql.append((sql, params))
        if sql.startswith("SELECT value FROM settings"):
            return FakeResult((self.settings["embedder"],) if "embedder" in self.settings else None)
        if sql.startswith("UPDATE settings"):
            self.settings["embedder"] = params[0]
        elif sql.startswith("INSERT INTO settings"):
            self.settings["embedder"] = params[0]
        elif "CREATE TABLE chunks" in sql:
            self.dims = int(sql.split("embedding vector(")[1].split(")")[0])
        elif "to_regclass('chunks') IS NOT NULL" in sql:
            return FakeResult((self.dims is not None,))
        elif "atttypmod" in sql:
            return FakeResult((self.dims,) if self.dims else None)
        elif "pinecone.secret" in sql:
            return FakeResult((self.key,))
        elif "FROM pages" in sql:
            return FakeResult((self.pages,))
        return FakeResult(None)


@pytest.fixture
def no_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)


@pytest.fixture
def logs(monkeypatch):
    lines = []
    monkeypatch.setattr(db, "log", lambda msg, **kw: lines.append(msg))
    return lines


@pytest.mark.parametrize(
    "stored,dims,kind",
    [("local", 768, "gemma"), ("local", 384, "granite"), ("local-large", 768, "gemma")],
)
def test_legacy_settings_are_migrated(stored, dims, kind):
    conn = FakeConn(stored, dims=dims)
    assert db.embedder(conn) == kind
    assert conn.settings["embedder"] == kind
    assert db.embedder(conn) == kind


def test_current_kinds_stay_put():
    for kind in ("local", "granite", "gemma", "pinecone"):
        conn = FakeConn(kind, dims=embed.DIMS[kind])
        assert db.embedder(conn) == kind
        assert not any(sql.startswith("UPDATE") for sql, _ in conn.sql)


def test_legacy_gemma_database_accepts_gemma_flag():
    assert db.choose_embedder(FakeConn("local", dims=768, pages=True), "gemma", embed.DIMS) == "gemma"


def test_auto_choice_without_key_is_local(no_key, logs):
    conn = FakeConn()
    assert db.choose_embedder(conn, None, embed.DIMS) == "local"
    assert conn.dims == embed.DIMS["local"] == 512
    assert conn.settings["embedder"] == "local"
    assert len(logs) == 1 and "No Pinecone API key" in logs[0] and "--embedder pinecone" in logs[0]


def test_auto_choice_with_env_key_is_pinecone(no_key, logs, monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "test-key")
    conn = FakeConn()
    assert db.choose_embedder(conn, None, embed.DIMS) == "pinecone"
    assert conn.dims == 1024
    assert not logs


def test_auto_choice_with_dotenv_key_is_pinecone(no_key, tmp_path):
    (tmp_path / ".env").write_text("PINECONE_API_KEY=test-key\n")
    assert db.choose_embedder(FakeConn(), None, embed.DIMS) == "pinecone"


def test_auto_choice_with_stored_key_is_pinecone(no_key):
    assert db.choose_embedder(FakeConn(key=True), None, embed.DIMS) == "pinecone"


@pytest.mark.parametrize("kind", ["granite", "gemma"])
def test_extra_kinds_without_extra_name_install_command(no_key, monkeypatch, kind):
    monkeypatch.setattr(embed, "local_ready", lambda k: k not in embed.EXTRA)
    conn = FakeConn()
    with pytest.raises(db.PgpError) as e:
        db.choose_embedder(conn, kind, embed.DIMS)
    assert embed.INSTALL_HINT in str(e.value)
    assert conn.dims is None and not conn.settings


def test_local_needs_no_extra():
    assert embed.local_ready("local") and embed.local_ready("pinecone")


def test_existing_choice_is_kept_without_flag(no_key):
    assert db.choose_embedder(FakeConn("local", dims=512, pages=True), None, embed.DIMS) == "local"


def test_switch_refused_once_pages_exist(no_key):
    with pytest.raises(db.PgpError, match="down --delete-data"):
        db.choose_embedder(FakeConn("local", dims=512, pages=True), "pinecone", embed.DIMS)


def test_switch_allowed_while_nothing_indexed(no_key):
    conn = FakeConn("local", dims=512)
    assert db.choose_embedder(conn, "pinecone", embed.DIMS) == "pinecone"
    assert conn.dims == 1024 and conn.settings["embedder"] == "pinecone"


def test_install_hint_is_github_form():
    assert embed.INSTALL_HINT == (
        "uv tool install --force 'pgp-search[local] @ git+https://github.com/pinecone-io/pg-pinecone-search'"
    )


@pytest.mark.parametrize("kind,images", [("pinecone", False), ("local", False), ("granite", False), ("gemma", True)])
def test_image_support_per_kind(kind, images):
    assert embed.supports_images(kind) is images


def test_every_kind_has_distinct_dims_and_a_description():
    assert set(embed.DIMS) == set(embed.DESCRIPTIONS) == {"pinecone", "local", "granite", "gemma"}
    assert len(set(embed.DIMS.values())) == len(embed.DIMS)


class FakeModel:
    def __init__(self):
        self.calls = []

    def encode(self, inputs, **kw):
        self.calls.append((inputs, kw))
        if isinstance(inputs, list):
            return [[0.5, 0.5] for _ in inputs]
        return [0.25, 0.75]


@pytest.fixture
def fake_models(monkeypatch):
    models = {kind: FakeModel() for kind in embed.MODELS}
    monkeypatch.setattr(embed, "local_model", lambda kind="local": models[kind])
    return models


def test_local_documents_use_model2vec_normalize(fake_models):
    conn = FakeConn()
    embed.insert_chunks(conn, "local", 1, [(7, "Title > Section", "body text", None)])
    texts, kw = fake_models["local"].calls[0]
    assert texts == ["Title > Section\n\nbody text"]
    assert kw == {"normalize": True}
    assert conn.sql[-1][1]["embeddings"] == ["[0.500000,0.500000]"]


def test_granite_documents_have_no_prefix(fake_models):
    embed.insert_chunks(FakeConn(), "granite", 1, [(7, "Title", "body", None)])
    texts, kw = fake_models["granite"].calls[0]
    assert texts == ["Title\n\nbody"]
    assert kw.get("normalize_embeddings") and "prompt_name" not in kw


def test_gemma_documents_keep_gemma_format(fake_models):
    embed.insert_chunks(FakeConn(), "gemma", 1, [(7, "Title", "body", None)])
    assert fake_models["gemma"].calls[0][0] == ["title: Title | text: body"]


def test_query_encoding_per_kind(fake_models):
    assert embed.embed_query(None, "local", "q") == "[0.500000,0.500000]"
    assert fake_models["local"].calls[0] == (["q"], {"normalize": True})
    assert embed.embed_query(None, "granite", "q") == "[0.250000,0.750000]"
    assert "prompt_name" not in fake_models["granite"].calls[0][1]
    embed.embed_query(None, "gemma", "q")
    assert fake_models["gemma"].calls[0][1]["prompt_name"] == "SearchQuery"


def test_preload_skips_pinecone(monkeypatch):
    loaded = []
    monkeypatch.setattr(embed, "local_model", loaded.append)
    for kind in ("pinecone", "local", "granite", "gemma"):
        embed.preload(kind)
    assert loaded == ["local", "granite", "gemma"]


def test_local_model_loads_potion_with_model2vec(monkeypatch):
    loaded = []
    fake = types.SimpleNamespace(
        StaticModel=types.SimpleNamespace(from_pretrained=lambda name, **kw: loaded.append((name, kw)) or "m")
    )
    monkeypatch.setitem(sys.modules, "model2vec", fake)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(embed, "log", lambda *a, **k: None)
    embed.local_model.cache_clear()
    try:
        assert embed.local_model("local") == "m"
    finally:
        embed.local_model.cache_clear()
    assert loaded == [("minishlab/potion-retrieval-32M", {"force_download": False})]


class GatedRepoError(Exception):
    pass


def test_gated_model_error_says_what_to_do(monkeypatch):
    def refuse(*args, **kwargs):
        try:
            raise GatedRepoError("401 Client Error")
        except GatedRepoError as e:
            raise OSError("You are trying to access a gated repo.") from e

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float32="float32"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=refuse))
    monkeypatch.setattr(embed, "log", lambda *a, **k: None)
    embed.local_model.cache_clear()
    try:
        with pytest.raises(db.PgpError) as e:
            embed.local_model("gemma")
    finally:
        embed.local_model.cache_clear()
    msg = str(e.value)
    assert "https://huggingface.co/google/embeddinggemma-2" in msg and "hf auth login" in msg and "HF_TOKEN" in msg


def test_missing_extra_names_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    embed.local_model.cache_clear()
    try:
        with pytest.raises(db.PgpError, match="git\\+https://github.com/pinecone-io/pg-pinecone-search"):
            embed.local_model("granite")
    finally:
        embed.local_model.cache_clear()


def test_batch_size_from_environment(monkeypatch):
    assert embed._batch_size(16) == 16
    monkeypatch.setenv("PGP_SEARCH_BATCH_SIZE", "4")
    assert embed._batch_size(16) == 4
    monkeypatch.setenv("PGP_SEARCH_BATCH_SIZE", "0")
    with pytest.raises(db.PgpError):
        embed._batch_size(16)


def test_sentence_transformer_tries_the_cache_first():
    calls = []

    def model(name, **kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise OSError("not cached")
        return "m"

    assert embed._sentence_transformer(model, "x", device="cpu") == "m"
    assert calls == [{"local_files_only": True, "device": "cpu"}, {"device": "cpu"}]
