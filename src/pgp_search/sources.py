import hashlib
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

from .db import PgpError
from .term import bar, log, spinner

USER_AGENT = "pgp-search/0.1 (+https://github.com/pinecone-io/pg_pinecone)"
LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
MD_SUFFIXES = (".md", ".mdx", ".markdown")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif")
SKIP_DIRS = {"node_modules", "__pycache__", "venv", ".venv"}
INDEX_BANNER = re.compile(r"\A\s*(?:>[^\n]*\n)*>[^\n]*llms\.txt[^\n]*\n(?:>[^\n]*\n)*")


@dataclass
class Page:
    location: str
    title: str
    content: str
    image: bool = False
    digest: str = ""


def is_image(location: str) -> bool:
    return location.lower().endswith(IMAGE_SUFFIXES)


@dataclass
class Fetched:
    pages: list[Page]
    failed: set[str]


def is_site(target: str) -> bool:
    return target.startswith(("http://", "https://"))


def default_name(target: str) -> str:
    if is_site(target):
        u = urlparse(target)
        return (u.netloc + u.path.rstrip("/")).removesuffix("/llms.txt")
    return Path(target).expanduser().resolve().name


def fetch(kind: str, uri: str, max_pages: int | None = None, images: bool = False) -> Fetched:
    if kind == "site":
        return site_pages(uri, max_pages)
    fetched = folder_pages(uri, images)
    fetched.pages = fetched.pages[:max_pages]
    return fetched


def _get(url: str) -> tuple[str, str] | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/markdown, text/plain;q=0.9, */*;q=0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            ctype = resp.headers.get("Content-Type", "")
            return resp.read().decode("utf-8", errors="replace"), ctype
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return None


def _is_markdown(body: str, ctype: str) -> bool:
    return "html" not in ctype and not body.lstrip()[:15].lower().startswith(("<!doctype", "<html"))


def find_llms_txt(url: str) -> str | None:
    if urlparse(url).path.endswith(".txt"):
        return url
    u = urlparse(url)
    candidates = [url.rstrip("/") + "/llms.txt", f"{u.scheme}://{u.netloc}/llms.txt"]
    for candidate in dict.fromkeys(candidates):
        got = _get(candidate)
        if got and _is_markdown(*got) and LINK.search(got[0]):
            return candidate
    return None


def discover(llms_url: str) -> list[str]:
    host = urlparse(llms_url).netloc
    pages: dict[str, None] = {}
    queue, seen = [llms_url], {llms_url}
    while queue:
        index = queue.pop(0)
        got = _get(index)
        if not got:
            log(f"  could not read {index}")
            continue
        for link in LINK.findall(got[0]):
            url = urldefrag(urljoin(index, link))[0]
            path = urlparse(url).path
            if path.endswith(".txt"):
                if "llms" in url and not path.endswith("llms-full.txt") and url not in seen and len(seen) < 500:
                    seen.add(url)
                    queue.append(url)
            elif path.endswith(MD_SUFFIXES):
                pages[url] = None
            elif urlparse(url).netloc == host and "." not in path.rsplit("/", 1)[-1]:
                pages[url.rstrip("/") + ".md"] = None
    return list(pages)


def site_pages(url: str, max_pages: int | None = None) -> Fetched:
    with spinner(f"Reading llms.txt for {url}"):
        llms = find_llms_txt(url)
        if not llms:
            raise PgpError(f"No llms.txt found for {url}. Pass the llms.txt URL directly if the site has one elsewhere.")
        urls = discover(llms)
    if max_pages:
        urls = urls[:max_pages]
    log(f"✓ Found {len(urls)} markdown pages via {llms}", style="green")

    def one(page_url: str) -> Page | str:
        got = _get(page_url)
        if not got or not _is_markdown(*got) or not got[0].strip():
            return page_url
        text = INDEX_BANNER.sub("", got[0], count=1)
        title, content = split_frontmatter(text, fallback=page_url.rstrip("/").rsplit("/", 1)[-1].rsplit(".", 1)[0])
        return Page(page_url, title, content)

    pages, failed = [], set()
    with ThreadPoolExecutor(max_workers=16) as pool, bar("Downloading", len(urls), "pages") as advance:
        for result in pool.map(one, urls):
            if isinstance(result, Page):
                pages.append(result)
            else:
                failed.add(result)
            advance(1)
    if failed:
        log(f"  skipped {len(failed)} pages that did not return markdown", style="yellow")
    return Fetched(pages, failed)


WIKILINK = re.compile(r"!?\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")


def folder_pages(folder: str, images: bool = False) -> Fetched:
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise PgpError(f"Not a folder: {root}")
    pages = []
    suffixes = MD_SUFFIXES + (IMAGE_SUFFIXES if images else ())
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.suffix.lower() not in suffixes or not path.is_file():
            continue
        if any(part.startswith(".") or part in SKIP_DIRS for part in rel.parts[:-1]):
            continue
        if is_image(path.name):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            pages.append(Page(str(path), path.stem, f"![{rel}]({path})", image=True, digest=digest))
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        title, content = split_frontmatter(text, fallback=path.stem)
        content = WIKILINK.sub(lambda m: m.group(2) or m.group(1), content)
        pages.append(Page(str(path), title, content))
    n_images = sum(p.image for p in pages)
    log(
        f"✓ Found {len(pages) - n_images} markdown files" + (f" and {n_images} images" if images else "") + f" in {root}",
        style="green",
    )
    return Fetched(pages, set())


def split_frontmatter(text: str, fallback: str) -> tuple[str, str]:
    title = None
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            front, text = text[3:end], text[end + 4:].lstrip("-\n")
            m = re.search(r"^title:\s*['\"]?(.+?)['\"]?\s*$", front, re.M)
            title = m.group(1) if m else None
    if not title:
        m = re.search(r"^#\s+(.+)$", text, re.M)
        title = m.group(1).strip() if m else fallback
    return title, text.strip()
