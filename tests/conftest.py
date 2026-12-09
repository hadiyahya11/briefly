"""Shared fixtures: a temporary SQLite database and an httpx client on a MockTransport."""
from pathlib import Path

import httpx
import pytest

from briefly import db

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def conn(tmp_path):
    """A fresh, initialized SQLite database in a temp dir (never the real data/)."""
    connection = db.connect(tmp_path / "test.sqlite")
    db.init_db(connection)
    yield connection
    connection.close()


@pytest.fixture
def make_mock_client():
    """Factory: build an httpx.Client whose requests are answered by ``handler(request)``."""
    clients = []

    def _make(handler) -> httpx.Client:
        client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
        clients.append(client)
        return client

    yield _make
    for client in clients:
        client.close()


@pytest.fixture
def article_html() -> bytes:
    return (FIXTURES / "article.html").read_bytes()


@pytest.fixture
def qdrant():
    """An in-memory Qdrant client (never data/qdrant_storage), closed after the test."""
    from briefly.index import store

    client = store.get_client(":memory:")
    yield client
    client.close()
