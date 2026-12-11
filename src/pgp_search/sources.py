import hashlib
import http.client
import os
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
MARKDOWN_TYPES = ("", "text/markdown", "text/x-markdown", "text/plain")
MAX_BYTES = 20_000_000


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
    if max_pages:
        fetched.pages = fetched.pages[:max_pages]
    return fetched


def _is_web(url: str) -> bool:
    return urlparse(url).scheme in ("http", "https")


def _get(url: str) -> tuple[str, str] | None:
    if not _is_web(url):
        return None
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/markdown, text/plain;q=0.9, */*;q=0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            ctype = resp.headers.get("Content-Type", "")
            body = resp.read(MAX_BYTES + 1)
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, ValueError):
        return None
    if len(body) > MAX_BYTES:
        return None
    return body.decode("utf-8", errors="replace"), ctype


def _is_markdown(body: str, ctype: str) -> bool:
    return "html" not in ctype and not body.lstrip()[:15].lower().startswith(("<!doctype", "<html"))


def find_llms_txt(url: str) -> str | None:
    if not _is_web(url):
        return None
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
            if not _is_web(url):
                continue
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
        return _page(page_url, got[0])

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


def _page(url: str, text: str) -> Page:
    text = INDEX_BANNER.sub("", text, count=1)
    title, content = split_frontmatter(text, fallback=url.rstrip("/").rsplit("/", 1)[-1].rsplit(".", 1)[0])
    return Page(url, title, content)


def _markdown_page(url: str) -> Page | None:
    got = _get(url)
    if not got or not got[0].strip() or not _is_markdown(*got):
        return None
    if got[1].split(";", 1)[0].strip().lower() not in MARKDOWN_TYPES:
        return None
    return _page(url, got[0])


def markdown_url(url: str) -> str | None:
    u = urlparse(urldefrag(url)[0])
    path = u.path.rstrip("/") or "/index"
    if path.lower().endswith(MD_SUFFIXES):
        return None
    return u._replace(path=path + ".md", query="").geturl()


def fetch_page(url: str) -> Page | None:
    url = urldefrag(url)[0]
    for candidate in dict.fromkeys(filter(None, [url, markdown_url(url)])):
        page = _markdown_page(candidate)
        if page:
            return page
    return None


def fetch_pages(locations: list[str]) -> Fetched:
    pages, failed = [], set()
    with ThreadPoolExecutor(max_workers=16) as pool, bar("Downloading", len(locations), "pages") as advance:
        for location, page in zip(locations, pool.map(_markdown_page, locations)):
            if page:
                pages.append(page)
            else:
                failed.add(location)
            advance(1)
    if failed:
        log(f"  could not re-fetch {len(failed)} pages; kept the indexed copies", style="yellow")
    return Fetched(pages, failed)


def _strip_suffix(path: str) -> str:
    for suffix in MD_SUFFIXES:
        if path.lower().endswith(suffix):
            return path[: -len(suffix)]
    return path


def location_variants(location: str, roots: list[str]) -> list[str]:
    location = location.strip()
    variants = [location]
    if _is_web(location):
        u = urlparse(urldefrag(location)[0])
        stem = _strip_suffix(u.path.rstrip("/"))
        for scheme in dict.fromkeys([u.scheme.lower(), "https", "http"]):
            base = f"{scheme}://{u.netloc.lower()}{stem}"
            variants += [base, base + "/", base + "/index.md"] + [base + s for s in MD_SUFFIXES]
    else:
        raw = Path(location.split("#", 1)[0].split("?", 1)[0]).expanduser()
        bases = [raw] if raw.is_absolute() else [Path(root) / raw for root in roots] + [Path.cwd() / raw]
        for base in bases:
            for path in dict.fromkeys([os.path.normpath(base), str(base.resolve())]):
                stem = _strip_suffix(path.rstrip("/"))
                variants += [stem] + [stem + s for s in MD_SUFFIXES]
    return list(dict.fromkeys(variants))


WIKILINK = re.compile(r"!?\[\[([^\]|#]*)(?:#\^?([^\]|]*))?(?:\|([^\]]+))?\]\]")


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
        content = WIKILINK.sub(lambda m: m.group(3) or m.group(1).strip() or m.group(2) or "", content)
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
            m = re.search(r"^(?:description|summary):\s*['\"]?(.+?)['\"]?\s*$", front, re.M)
            if m and m.group(1) not in ("|", ">", "|-", ">-"):
                text = f"{m.group(1)}\n\n{text}"
    if not title:
        m = re.search(r"^#\s+(.+)$", text, re.M)
        title = m.group(1).strip() if m else fallback
    return title, text.strip()
