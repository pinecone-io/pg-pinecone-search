import pytest

from pgp_search import sources


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/a.md", "data:text/plain,hi", "/etc/passwd"])
def test_get_refuses_non_http(no_network, url):
    assert sources._get(url) is None


def test_discover_keeps_only_web_markdown(monkeypatch):
    index = "\n".join([
        "- [A](https://docs.example.com/a.md)",
        "- [B](https://other.example.org/b.md)",
        "- [C](./c.md)",
        "- [Local](file:///etc/passwd.md)",
        "- [FTP](ftp://docs.example.com/d.md)",
        "- [Mail](mailto:team@example.com)",
    ])
    monkeypatch.setattr(sources, "_get", lambda url: (index, "text/plain"))
    assert sources.discover("https://docs.example.com/llms.txt") == [
        "https://docs.example.com/a.md",
        "https://other.example.org/b.md",
        "https://docs.example.com/c.md",
    ]


@pytest.fixture
def folder(tmp_path):
    for name in ("a.md", "b.md", "c.md"):
        (tmp_path / name).write_text(f"# {name}\n\nbody\n")
    return tmp_path


@pytest.mark.parametrize("max_pages, expected", [(None, 3), (0, 3), (1, 1)])
def test_fetch_folder_max_pages(folder, max_pages, expected):
    assert len(sources.fetch("folder", str(folder), max_pages).pages) == expected


def test_split_frontmatter_title():
    assert sources.split_frontmatter("---\ntitle: 'Setup Guide'\n---\n# Other\nbody", "f") == ("Setup Guide", "# Other\nbody")
    assert sources.split_frontmatter("intro\n# Heading One\nbody", "f") == ("Heading One", "intro\n# Heading One\nbody")
    assert sources.split_frontmatter("no heading here", "fallback") == ("fallback", "no heading here")


def test_folder_walk_skips_hidden_and_node_modules(tmp_path):
    for rel in ("top.md", "docs/ok.md", ".git/x.md", ".hidden/y.md", "node_modules/pkg/z.md"):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# T\n\nbody\n")
    found = {p.location for p in sources.folder_pages(str(tmp_path)).pages}
    assert found == {str(tmp_path.resolve() / "top.md"), str(tmp_path.resolve() / "docs/ok.md")}
