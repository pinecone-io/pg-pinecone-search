import json
import os
import shutil
from pathlib import Path

import psycopg
import pytest
from typer.testing import CliRunner

from pgp_search import cli, db

URL = os.environ.get("PGP_SEARCH_E2E_URL")
DOCS = Path(__file__).parent / "e2e_docs"

pytestmark = pytest.mark.skipif(not URL, reason="set PGP_SEARCH_E2E_URL to a scratch Postgres with pg_pinecone")

runner = CliRunner()


@pytest.fixture(scope="module")
def notes(tmp_path_factory):
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS chunks, pages, sources, settings CASCADE")
        conn.execute("DROP EXTENSION IF EXISTS pg_pinecone CASCADE")
    folder = tmp_path_factory.mktemp("notes")
    for page in DOCS.glob("*.md"):
        shutil.copy(page, folder)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PGP_SEARCH_DATABASE_URL", URL)
        mp.delenv("PINECONE_API_KEY", raising=False)
        mp.chdir(tmp_path_factory.mktemp("cwd"))
        yield folder


def run(*args):
    result = runner.invoke(cli.app, list(args))
    assert result.exit_code == 0, result.output + repr(result.exception)
    return result


def search(query, *args):
    hits = json.loads(run("search", query, "--json", *args).stdout)
    return hits, [Path(h["location"]).name for h in hits["results"]]


def test_add_folder_without_key_uses_local_embedder(notes):
    run("add", str(notes), "--name", "notes")
    with psycopg.connect(URL) as conn:
        assert db.embedder(conn) == "local"
        assert conn.execute("SELECT count(*) FROM pages").fetchone()[0] == 4
        assert conn.execute("SELECT count(DISTINCT page_id) FROM chunks").fetchone()[0] == 4
        assert conn.execute("SELECT 1 FROM pg_indexes WHERE indexname = %s", (db.INDEX,)).fetchone()
        assert not db.has_api_key(conn)


@pytest.mark.parametrize(
    "query, mode, page",
    [
        ("how often should I oil my chain", "hybrid", "bike-chain.md"),
        ("feeding ratio for a starter", "hybrid", "sourdough.md"),
        ("degreaser", "text", "bike-chain.md"),
        ("baking bread at home", "vector", "sourdough.md"),
        ("soil is too wet and roots rot", "vector", "houseplants.md"),
    ],
)
def test_search_ranks_the_right_page_first(notes, query, mode, page):
    _, names = search(query, "--mode", mode)
    assert names[0] == page


def test_hybrid_falls_back_to_meaning_when_no_word_matches(notes):
    hits, names = search("protecting marine animals at the beach")
    assert hits["notice"]
    assert names[0] == "tide-pools.md"
    _, text_names = search("protecting marine animals at the beach", "--mode", "text")
    assert text_names == []


def test_search_json_returns_full_passages(notes):
    hits, _ = search("hooch on top of the jar", "-k", "1")
    assert "pour it off and feed" in hits["results"][0]["body"]


def test_source_filter(notes, tmp_path):
    (tmp_path / "kitchen.md").write_text("# Kitchen notes\n\nThe sourdough starter lives on the top shelf of the fridge.\n")
    run("add", str(tmp_path), "--name", "kitchen")
    _, names = search("sourdough starter")
    assert {"kitchen.md", "sourdough.md"} <= set(names)
    _, names = search("sourdough starter", "--source", "kitchen")
    assert names == ["kitchen.md"]
    result = runner.invoke(cli.app, ["search", "starter", "--source", "missing"])
    assert isinstance(result.exception, db.PgpError)
    run("remove", "kitchen")


def test_read_prints_the_whole_page(notes):
    page = notes / "tide-pools.md"
    assert run("read", str(page)).stdout.strip() == page.read_text().strip()
    assert run("read", str(page.with_suffix(""))).stdout.strip() == page.read_text().strip()


def test_sync_reembeds_only_changed_pages(notes):
    assert "0 pages embedded (0 chunks), 4 unchanged, 0 removed" in run("sync").output
    page = notes / "houseplants.md"
    page.write_text(page.read_text() + "\n## Repotting\n\nMove to a pot 2 centimetres wider every spring.\n")
    (notes / "bike-chain.md").unlink()
    output = run("sync").output
    assert "1 pages embedded" in output and "2 unchanged, 1 removed" in output
    _, names = search("repotting every spring")
    assert names[0] == "houseplants.md"
    _, names = search("degreaser", "--mode", "text")
    assert names == []


def test_remove_source_deletes_its_pages(notes):
    run("remove", "notes")
    with psycopg.connect(URL) as conn:
        assert conn.execute("SELECT count(*) FROM pages").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 0
