import pytest


class UntouchableConn:
    def __getattr__(self, name):
        raise AssertionError(f"test touched the database via conn.{name}")


@pytest.fixture
def no_db():
    return UntouchableConn()


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("test tried to open a URL")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
