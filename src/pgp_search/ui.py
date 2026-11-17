import errno
import json
import mimetypes
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import psycopg

from . import db
from .search import search
from .sources import is_image

PAGE = files("pgp_search").joinpath("ui.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif url.path == "/api/sources":
                self._json(200, [row[0] for row in db.list_sources(db.shared())])
            elif url.path == "/api/image":
                location = q.get("location", "")
                known = db.shared().execute("SELECT 1 FROM pages WHERE location = %s", (location,)).fetchone()
                if not known or not is_image(location) or not Path(location).is_file():
                    return self._json(404, {"error": "not an indexed image"})
                ctype = mimetypes.guess_type(location)[0] or "application/octet-stream"
                self._send(200, Path(location).read_bytes(), ctype)
            elif url.path == "/api/search":
                out = search(
                    db.shared(), q.get("q", ""), mode=q.get("mode", "hybrid"),
                    source=q.get("source") or None, rerank=q.get("rerank") == "1",
                )
                out["results"] = [asdict(h) for h in out["results"]]
                self._json(200, out)
            else:
                self._json(404, {"error": "not found"})
        except (db.PgpError, psycopg.Error) as e:
            self._json(400, {"error": str(e)})

    def _json(self, status: int, body: object) -> None:
        self._send(status, json.dumps(body).encode(), "application/json")

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def serve(port: int, open_browser: bool) -> None:
    db.shared()
    try:
        server = HTTPServer(("127.0.0.1", port), Handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        raise db.PgpError(f"Port {port} is already in use. Pass --port to pick another.") from None
    url = f"http://127.0.0.1:{port}"
    db.log(f"pgp-search UI at {url} (Ctrl-C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
