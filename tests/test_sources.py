from pathlib import Path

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


VAULT = Path(__file__).parent.parent / "examples" / "obsidian" / "vault"


def test_obsidian_vault_reads_every_note_and_skips_settings():
    pages = {Path(p.location).relative_to(VAULT.resolve()).as_posix(): p for p in sources.folder_pages(str(VAULT)).pages}
    expected = {p.relative_to(VAULT).as_posix() for p in VAULT.rglob("*.md") if ".obsidian" not in p.parts}
    assert set(pages) == expected and len(expected) == 10
    assert not any(".obsidian" in name for name in pages)
    assert not [name for name, p in pages.items() if "[[" in p.content]


@pytest.mark.parametrize(
    "note, link_text",
    [
        ("Mission home.md", "- Who's going: Crew"),
        ("Mission home.md", "- What I'm bringing: my packing list"),
        ("Mission home.md", "landing site decision"),
        ("Mission timeline.md", "For when we leave, see Return."),
        ("Messages home.md", "The weight rule is Packing list."),
        ("Crew.md", "against her personal kit limit."),
        ("Training/Training log.md", "the way we will in the Habitat."),
        ("Packing list.md", "\n\nHabitat"),
        ("Decisions/Landing site.md", "\n\ncrater-rim-sketch.png"),
    ],
)
def test_obsidian_wikilinks_become_plain_text(note, link_text):
    page = next(p for p in sources.folder_pages(str(VAULT)).pages if p.location.endswith(note))
    assert link_text in page.content


def test_split_frontmatter_keeps_description():
    page = "---\ntitle: Setup\ndescription: 'How to install the CLI on a laptop.'\ntags: [a]\n---\n# Setup\nbody"
    assert sources.split_frontmatter(page, "f") == ("Setup", "How to install the CLI on a laptop.\n\n# Setup\nbody")
    assert sources.split_frontmatter("---\nsummary: Short one\n---\nbody", "f") == ("f", "Short one\n\nbody")
    assert sources.split_frontmatter("---\ndescription: >\n  folded\n---\nbody", "f") == ("f", "body")
