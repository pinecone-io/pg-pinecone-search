from pgp_search.ingest import MAX_CHARS, _split, chunk


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def test_no_chunk_exceeds_max_chars():
    md = f"# Intro\n\n{words(2000)}\n\n## Next\n\n{words(50)}\n\n{'x' * 5000}\n"
    chunks = chunk("Doc", md)
    assert len(chunks) > 2
    assert all(len(body) <= MAX_CHARS for _, body in chunks)


def test_long_paragraph_splits_at_whitespace():
    body = words(2000)
    parts = _split(body)
    assert len(parts) > 1
    assert all(len(p) <= MAX_CHARS for p in parts)
    assert " ".join(parts).split() == body.split()


def test_unbroken_text_is_hard_cut():
    body = "x" * (MAX_CHARS * 2 + 10)
    parts = _split(body)
    assert all(len(p) <= MAX_CHARS for p in parts)
    assert "".join(parts) == body


def test_headings_only_file_is_one_chunk():
    assert len(chunk("Doc", "# A\n## B\n### C\n")) == 1


def test_normal_sections_unchanged():
    a, b = "alpha " * 80, "beta " * 80
    md = f"# A\n\n{a}\n\n## B\n\n{b}\n"
    assert chunk("T", md) == [("T > A", a.strip()), ("T > A > B", b.strip())]


def test_fenced_code_does_not_start_section():
    for fence in ("```", "~~~"):
        md = f"# Setup\n\nRun this:\n\n{fence}bash\n# not a heading\necho hi\n{fence}\n"
        chunks = chunk("Doc", md)
        assert len(chunks) == 1
        assert chunks[0][0] == "Doc > Setup"
        assert "# not a heading" in chunks[0][1]
