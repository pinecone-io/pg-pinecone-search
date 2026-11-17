import pytest

from pgp_search.db import PgpError
from pgp_search.search import MAX_K, MODES, _snippet, _terms, build_sql, search


@pytest.mark.parametrize("k", [0, -1, MAX_K + 1])
def test_k_out_of_range_rejected_before_db(no_db, k):
    with pytest.raises(PgpError, match="k must be between"):
        search(no_db, "pinecone", k=k, source="docs")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("filtered", [False, True])
def test_build_sql_selects_matched(mode, filtered):
    sql = build_sql(mode, filtered)
    assert "h.matched" in sql
    assert ("%(source_id)s" in sql) == filtered


def test_snippet_centers_on_late_term():
    body = "filler words here " * 40 + "the pinecone index lives here " + "tail text " * 40
    snip = _snippet(body, ["pinecone"])
    assert "pinecone" in snip
    assert snip.startswith("… ")
    assert snip.endswith(" …")


def test_snippet_leaves_short_body_alone():
    assert _snippet("A short body about pinecone.", ["pinecone"]) == "A short body about pinecone."


def test_snippet_keeps_start_without_match():
    body = "Opening line " + "filler words here " * 40
    snip = _snippet(body, ["absent"])
    assert snip.startswith("Opening line")
    assert snip.endswith(" …")


def test_terms_drop_stopwords_and_short_words():
    assert _terms("How does the pg_pinecone index work with BM25 in a DB?") == ["pg_pinecone", "index", "work", "bm25"]
