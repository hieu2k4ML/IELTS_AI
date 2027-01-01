import hashlib

import httpx
import pytest

from data_pipeline import fetch


@pytest.fixture
def server(monkeypatch):
    """Serves b"data" and counts the downloads."""
    requests = []

    def handle(request):
        requests.append(str(request.url))
        return httpx.Response(200, content=b"data")

    client = httpx.Client(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(fetch.httpx, "stream", client.stream)
    return requests


SHA = hashlib.sha256(b"data").hexdigest()


def test_downloads_once(tmp_path, server):
    path = tmp_path / "new" / "file.bin"
    for _ in range(2):
        fetch.fetch_all({path: ("https://example.org/file", SHA)})
    assert path.read_bytes() == b"data" and len(server) == 1


def test_replaces_a_damaged_file(tmp_path, server):
    path = tmp_path / "file.bin"
    path.write_bytes(b"dam")
    fetch.fetch(path, "https://example.org/file", SHA)
    assert path.read_bytes() == b"data"


def test_wrong_content_is_rejected(tmp_path, server):
    path = tmp_path / "file.bin"
    with pytest.raises(RuntimeError, match="Checksum"):
        fetch.fetch(path, "https://example.org/file", "0" * 64)
    assert list(tmp_path.iterdir()) == []
