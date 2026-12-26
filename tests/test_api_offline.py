"""The web API with a fake Gemini, so these run in CI without a key."""

import importlib

import pytest
from fastapi.testclient import TestClient
from test_reliability import FakeEmbedder


@pytest.fixture
def start(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_DOCS_DIR", str(tmp_path / "docs"))
    monkeypatch.setenv("RAG_STORE_DIR", str(tmp_path / "store"))
    monkeypatch.setattr("rag.pipeline.Gemini", lambda settings: FakeEmbedder())
    import rag.api

    return lambda: TestClient(importlib.reload(rag.api).app)


def upload(client, name, data):
    return client.post("/api/documents", files=[("files", (name, data))])


def test_a_broken_pdf_is_refused_and_not_saved(start, tmp_path):
    with start() as client:
        r = upload(client, "b.pdf", b"not a pdf")
        assert r.status_code == 400 and "b.pdf" in r.json()["detail"]
        assert not (tmp_path / "docs" / "b.pdf").exists()
        assert upload(client, "notes.txt", b"hello").json()["added"] == ["notes.txt"]


def test_the_app_starts_with_a_broken_file_in_the_folder(start, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "b.pdf").write_bytes(b"not a pdf")
    with start() as client:
        assert client.get("/api/health").status_code == 200
        assert client.put("/api/documents/a.md", json={"content": "x"}).json()["failed"].keys() == {"b.pdf"}


def test_password(start, monkeypatch):
    monkeypatch.setenv("RAG_PASSWORD", "påss:word")
    with start() as client:
        assert client.get("/api/health").status_code == 200
        for path in ("/", "/api/documents"):
            assert client.get(path).status_code == 401
        assert client.get("/api/documents", auth=("me", "wrong")).status_code == 401
        assert client.get("/api/documents", headers={"Authorization": "Basic %%%"}).status_code == 401
        assert client.get("/api/documents", auth=("me", "påss:word")).status_code == 200


def test_no_password_keeps_the_app_open(start):
    with start() as client:
        assert client.get("/api/documents").status_code == 200
