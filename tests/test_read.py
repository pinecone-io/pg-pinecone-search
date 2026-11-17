import json
import urllib.request

import pytest
from typer.testing import CliRunner

from pgp_search import cli, db, ingest, pages, sources
from pgp_search.search import Hit


class Cursor:
    def __init__(self, rows):
        self.rows = rows

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows

    def __iter__(self):
        return iter(self.rows)


class FakeConn:
    def __init__(self, stored=None, folders=(), source=None, existing=None):
        self.stored = stored or {}
        self.folders = list(folders)
        self.source = source
        self.existing = existing or {}
        self.sql = []

    def execute(self, sql, params=()):
        self.sql.append((sql, params))
        if "FROM sources WHERE kind = 'folder'" in sql:
            return Cursor([(f,) for f in self.folders])
        if "FROM pages WHERE location = ANY" in sql:
            for location in params[0]:
                if location in self.stored:
                    return Cursor([self.stored[location]])
            return Cursor([])
        if sql.startswith("SELECT kind, uri, name, max_pages FROM sources"):
            return Cursor([self.source])
        if sql.startswith("SELECT location, hash FROM pages"):
            return Cursor(list(self.existing.items()))
        if sql.startswith("SELECT name FROM sources WHERE id"):
            return Cursor([("fetched",)])
        if sql.startswith(("UPDATE", "DELETE")):
            return Cursor([])
        raise AssertionError(f"unexpected SQL: {sql}")


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("test tried to reach the database or network")

    monkeypatch.setattr(db, "connect", refuse)
    monkeypatch.setattr(db, "choose_embedder", refuse)
    monkeypatch.setattr(db, "store_api_key", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


class Web(dict):
    def __init__(self):
        super().__init__()
        self.calls = []

    def get_url(self, url):
        self.calls.append(url)
        return self.get(url)


@pytest.fixture
def web(monkeypatch):
    fake = Web()
    monkeypatch.setattr(sources, "_get", fake.get_url)
    return fake


@pytest.mark.parametrize(
    "asked",
    [
        "https://docs.example.com/guides/setup.md",
        "https://docs.example.com/guides/setup",
        "https://docs.example.com/guides/setup/",
        "https://docs.example.com/guides/setup#install",
        "https://docs.example.com/guides/setup?tab=python",
        "https://docs.example.com/guides/setup.mdx",
        "http://DOCS.example.com/guides/setup/#x",
    ],
)
def test_read_matches_url_loosely(asked):
    conn = FakeConn(stored={"https://docs.example.com/guides/setup.md": ("Setup", "# Setup\n\nInstall it.")})
    assert pages.read(conn, asked) == "# Setup\n\nInstall it."


def test_read_matches_folder_paths_loosely(monkeypatch, tmp_path):
    root = tmp_path / "notes"
    stored = str(root / "sub" / "plan.md")
    conn = FakeConn(stored={stored: ("Plan", "body")}, folders=[str(root)])
    monkeypatch.setenv("HOME", str(tmp_path))
    for asked in [stored, stored[:-3], "sub/plan.md", "sub/plan", "~/notes/sub/plan.md", f"{stored}#todo"]:
        assert pages.read(conn, asked) == "# Plan\n\nbody", asked


def test_read_prefers_exact_location():
    conn = FakeConn(stored={"https://d.example.com/a.mdx": ("X", "mdx"), "https://d.example.com/a.md": ("A", "md")})
    assert pages.read(conn, "https://d.example.com/a.mdx").endswith("mdx")
    assert conn.sql[-1][1][0][0] == "https://d.example.com/a.mdx"


def test_read_unknown_path_is_an_error():
    with pytest.raises(db.PgpError, match="No indexed page"):
        pages.read(FakeConn(), "/nowhere/missing.md")


def test_window_pages_through_long_content():
    text = "# Long\n\n" + "".join(f"line {i:03d} of the page\n" for i in range(30))
    parts, start = [], 0
    while True:
        out = pages.window(text, "https://d.example.com/long.md", start, size=100)
        body, sep, footer = out.partition("\n\n[Characters ")
        parts.append(body)
        if not sep:
            break
        assert f"of {len(text)}" in footer and "pgp-search read 'https://d.example.com/long.md' --start" in footer
        start = int(footer.rsplit("--start ", 1)[1].rstrip("]"))
        assert body.endswith("\n")
    assert "".join(parts) == text
    assert len(parts) > 3


@pytest.mark.parametrize("start", [-1, 10_000])
def test_read_rejects_bad_start(start):
    conn = FakeConn(stored={"https://d.example.com/a.md": ("A", "# A\n\nshort")})
    with pytest.raises(db.PgpError, match="start must be"):
        pages.read(conn, "https://d.example.com/a.md", start=start)


def fetching(monkeypatch, fail=None):
    indexed = []
    monkeypatch.setattr(db, "choose_embedder", lambda c, requested, dims: "local")
    monkeypatch.setattr(db, "store_api_key", lambda c, required=True: None)
    monkeypatch.setattr(ingest, "pages_source", lambda c: 7)

    def index_pages(c, source_id, fetched):
        if fail:
            raise db.PgpError(fail)
        indexed.append((source_id, fetched))
        return 1

    monkeypatch.setattr(ingest, "index_pages", index_pages)
    return indexed


def test_read_fetches_md_variant_and_indexes_it(monkeypatch, web, capsys):
    indexed = fetching(monkeypatch)
    web["https://docs.example.com/guide"] = ("<!doctype html><html></html>", "text/html; charset=utf-8")
    web["https://docs.example.com/guide.md"] = ("# Guide\n\nAll of it.", "text/markdown; charset=utf-8")
    assert pages.read(FakeConn(), "https://docs.example.com/guide#part") == "# Guide\n\nAll of it."
    assert "indexed it into source 'fetched'" in capsys.readouterr().err
    [(source_id, [page])] = indexed
    assert (source_id, page.location, page.title) == (7, "https://docs.example.com/guide.md", "Guide")


def test_read_returns_fetched_page_even_if_indexing_fails(monkeypatch, web, capsys):
    fetching(monkeypatch, fail="Need a Pinecone API key")
    web["https://docs.example.com/a.md"] = ("# A\n\ntext", "text/plain")
    assert pages.read(FakeConn(), "https://docs.example.com/a.md") == "# A\n\ntext"
    assert "not indexed: Need a Pinecone API key" in capsys.readouterr().err


@pytest.mark.parametrize("ctype", ["text/html", "application/json", "application/pdf"])
def test_read_without_markdown_is_an_error(monkeypatch, web, ctype):
    fetching(monkeypatch)
    web["https://docs.example.com/x"] = ("{}", ctype)
    web["https://docs.example.com/x.md"] = ("{}", ctype)
    with pytest.raises(db.PgpError, match="not available as markdown"):
        pages.read(FakeConn(), "https://docs.example.com/x")


def test_markdown_url():
    assert sources.markdown_url("https://d.example.com/a/b/?x=1#y") == "https://d.example.com/a/b.md"
    assert sources.markdown_url("https://d.example.com/") == "https://d.example.com/index.md"
    assert sources.markdown_url("https://d.example.com/a.md") is None


def test_sync_pages_source_refetches_stored_locations(monkeypatch, web):
    a, b, gone = "https://docs.example.com/a.md", "https://docs.example.com/b.md", "https://other.example.org/c.md"
    conn = FakeConn(
        source=("pages", ingest.PAGES_URI, "fetched", None),
        existing={a: ingest.page_hash(sources._page(a, "# A\n\nsame")), b: "old", gone: "old"},
    )
    web[a] = ("# A\n\nsame", "text/markdown")
    web[b] = ("# B\n\nnew text", "text/markdown")
    written = []
    monkeypatch.setattr(ingest, "embedder", lambda c: "pinecone")
    monkeypatch.setattr(ingest, "_maintain_index", lambda c: None)
    monkeypatch.setattr(ingest, "_write", lambda c, kind, sid, batch: written.extend(p.location for p, _ in batch) or 1)
    monkeypatch.setattr(ingest, "fetch", lambda *args, **kwargs: pytest.fail("pages sources must not crawl"))
    summary = ingest.sync_source(conn, 3)
    assert written == [b]
    assert summary == "fetched: 1 pages embedded (1 chunks), 1 unchanged, 0 removed, 1 failed"
    assert not [sql for sql, _ in conn.sql if sql.startswith("DELETE")]
    assert set(web.calls) == {a, b, gone}


def test_sync_pages_source_all_failed_keeps_pages(monkeypatch, web):
    conn = FakeConn(source=("pages", ingest.PAGES_URI, "fetched", None), existing={"https://docs.example.com/a.md": "h"})
    monkeypatch.setattr(ingest, "embedder", lambda c: "pinecone")
    with pytest.raises(db.PgpError, match="kept the indexed copies"):
        ingest.sync_source(conn, 3)
    assert not [sql for sql, _ in conn.sql if sql.startswith("DELETE")]


runner = CliRunner()


def test_cli_read_prints_the_page(monkeypatch):
    conn = FakeConn(stored={"https://d.example.com/a.md": ("A", "# A\n\nbody")})
    monkeypatch.setattr(db, "connect", lambda: conn)
    result = runner.invoke(cli.app, ["read", "https://d.example.com/a/"])
    assert result.exit_code == 0
    assert result.stdout == "# A\n\nbody\n"


def test_cli_search_json_has_full_passages(monkeypatch):
    monkeypatch.setattr(db, "connect", lambda: None)
    hit = Hit(0.5, "docs", "https://d.example.com/a.md", "A > Setup", "full body text", "snippet")
    monkeypatch.setattr(
        "pgp_search.search.search", lambda *a, **k: {"results": [hit], "notice": None, "sql": "", "timings": {}}
    )
    result = runner.invoke(cli.app, ["search", "setup", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "results": [
            {"score": 0.5, "source": "docs", "location": "https://d.example.com/a.md", "heading": "A > Setup", "body": "full body text"}
        ],
        "notice": None,
    }


def test_cli_skill_install_writes_skill(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    result = runner.invoke(cli.app, ["skill", "--install"])
    assert result.exit_code == 0
    text = (tmp_path / ".claude" / "skills" / "pgp-search" / "SKILL.md").read_text()
    assert text.startswith("---\nname: pgp-search\n") and "pgp-search read" in text


def test_no_mcp_command():
    assert runner.invoke(cli.app, ["mcp"]).exit_code != 0
