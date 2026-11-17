import socket

import pytest

from pgp_search import db, ui


def test_busy_port_raises_one_line_error(monkeypatch):
    monkeypatch.setattr(db, "shared", lambda: None)
    monkeypatch.setattr(ui.HTTPServer, "serve_forever", lambda self: pytest.fail("server started on a busy port"))
    with socket.socket() as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen()
        port = blocker.getsockname()[1]
        with pytest.raises(db.PgpError, match="already in use") as e:
            ui.serve(port, open_browser=False)
    assert str(port) in str(e.value)
    assert "\n" not in str(e.value)
